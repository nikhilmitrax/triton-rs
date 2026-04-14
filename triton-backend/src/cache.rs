//! Thread-safe, global compiler cache.
//!
//! Avoids re-invoking the Triton C++ compiler when the same (MLIR, warps,
//! stages) triple has already been compiled. The cache lives for the
//! lifetime of the process and is safe to access from any thread.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use crate::error::TritonCompileError;
use triton_sys::CompilationResult;

// ---------------------------------------------------------------------------
// Cache key
// ---------------------------------------------------------------------------

/// Composite key for the compiler cache.
///
/// Two compilations are considered identical when they share the same
/// MLIR source text **and** the same tuning parameters.
#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct CacheKey {
    mlir: String,
    num_warps: i32,
    num_stages: i32,
    compute_capability: i32,
}

impl CacheKey {
    /// Build a new cache key.
    pub fn new(
        mlir: impl Into<String>,
        num_warps: i32,
        num_stages: i32,
        compute_capability: i32,
    ) -> Self {
        Self {
            mlir: mlir.into(),
            num_warps,
            num_stages,
            compute_capability,
        }
    }
}

// ---------------------------------------------------------------------------
// Cached result (Clone-able mirror of the CXX shared struct)
// ---------------------------------------------------------------------------

/// A clone-able snapshot of a [`CompilationResult`].
///
/// CXX shared structs do not support `#[derive(Clone)]`, so we keep a
/// plain Rust copy that **can** be freely cloned and stored in the cache.
#[derive(Clone, Debug)]
pub struct CachedCompilationResult {
    /// Generated PTX assembly string.
    pub ptx: String,
    /// Required shared memory in bytes.
    pub shared_mem_bytes: u32,
    /// Name of the kernel entry-point function.
    pub kernel_name: String,
}

impl From<&CompilationResult> for CachedCompilationResult {
    fn from(r: &CompilationResult) -> Self {
        Self {
            ptx: r.ptx.clone(),
            shared_mem_bytes: r.shared_mem_bytes,
            kernel_name: r.kernel_name.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Global cache singleton
// ---------------------------------------------------------------------------

type CacheMap = HashMap<CacheKey, CachedCompilationResult>;

/// Returns a reference to the process-wide compilation cache.
///
/// The cache is lazily initialised on first access.
fn global_cache() -> &'static RwLock<CacheMap> {
    static CACHE: OnceLock<RwLock<CacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Compile a Triton kernel — or return a cached result if available.
///
/// This is the primary entry-point for production kernel launches.
/// It is safe to call from any thread.
///
/// # Caching behaviour
///
/// 1. **Read path** — acquire a shared read lock and check the cache.
///    On a hit, return a clone immediately (zero FFI cost).
/// 2. **Write path** — if the key was absent, drop the read lock,
///    acquire an exclusive write lock, **double-check** (another thread
///    may have inserted in the meantime), and only then invoke the
///    Triton compiler via [`crate::compile_triton_mlir`].
///
/// # Errors
///
/// Returns [`TritonCompileError`] if:
/// - The C++ compiler reports a failure (`CompilationFailed`).
/// - The FFI call panics (`FfiPanic`).
/// - The compiler returns an empty PTX string (`EmptyPtx`).
/// - An internal lock is poisoned (`LockPoisoned`).
pub fn compile_or_get(
    mlir: &str,
    num_warps: i32,
    num_stages: i32,
    compute_capability: i32,
) -> Result<CachedCompilationResult, TritonCompileError> {
    let key = CacheKey::new(mlir, num_warps, num_stages, compute_capability);

    // ── Fast path: read lock ──────────────────────────────────────────
    {
        let cache = global_cache()
            .read()
            .map_err(|e| TritonCompileError::LockPoisoned(e.to_string()))?;

        if let Some(cached) = cache.get(&key) {
            tracing::debug!("Compiler cache hit for kernel");
            return Ok(cached.clone());
        }
    } // read lock dropped here

    // ── Slow path: write lock + compile ───────────────────────────────
    let mut cache = global_cache()
        .write()
        .map_err(|e| TritonCompileError::LockPoisoned(e.to_string()))?;

    // Double-check: another thread may have inserted while we waited.
    if let Some(cached) = cache.get(&key) {
        tracing::debug!("Compiler cache hit (after write-lock promotion)");
        return Ok(cached.clone());
    }

    tracing::info!("Compiler cache miss — invoking Triton compiler");

    // Catch panics from the FFI boundary.
    let ffi_result = std::panic::catch_unwind(|| {
        crate::compile_triton_mlir(mlir, num_warps, num_stages, compute_capability)
    });

    let result = match ffi_result {
        Ok(Ok(compilation)) => compilation,
        Ok(Err(e)) => return Err(TritonCompileError::CompilationFailed(e.to_string())),
        Err(panic_payload) => {
            let msg = panic_payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic_payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            return Err(TritonCompileError::FfiPanic(msg));
        }
    };

    let cached = CachedCompilationResult::from(&result);

    if cached.ptx.is_empty() {
        return Err(TritonCompileError::EmptyPtx);
    }

    cache.insert(key, cached.clone());
    Ok(cached)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_key_equality() {
        let a = CacheKey::new("module {}", 4, 3, 75);
        let b = CacheKey::new("module {}", 4, 3, 75);
        assert_eq!(a, b);
    }

    #[test]
    fn cache_key_inequality_mlir() {
        let a = CacheKey::new("module { A }", 4, 3, 75);
        let b = CacheKey::new("module { B }", 4, 3, 75);
        assert_ne!(a, b);
    }

    #[test]
    fn cache_key_inequality_warps() {
        let a = CacheKey::new("module {}", 4, 3, 75);
        let b = CacheKey::new("module {}", 8, 3, 75);
        assert_ne!(a, b);
    }

    #[test]
    fn cached_result_clone() {
        let r = CachedCompilationResult {
            ptx: ".version 7.0".into(),
            shared_mem_bytes: 1024,
            kernel_name: "my_kernel".into(),
        };
        let r2 = r.clone();
        assert_eq!(r.ptx, r2.ptx);
        assert_eq!(r.shared_mem_bytes, r2.shared_mem_bytes);
        assert_eq!(r.kernel_name, r2.kernel_name);
    }
}
