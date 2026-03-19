//! # triton-backend
//!
//! High-level Rust API for the Triton compiler pipeline.
//! Wraps `triton-sys` to provide a safe, ergonomic interface for
//! compiling Triton-dialect MLIR to PTX assembly.

mod cache;
mod error;

// Re-export the shared struct from triton-sys.
pub use triton_sys::CompilationResult;

// Re-export the compiler-cache public API.
pub use cache::{compile_or_get, CacheKey, CachedCompilationResult};
pub use error::TritonCompileError;

/// Errors that can occur during Triton compilation.
#[derive(Debug, thiserror::Error)]
pub enum TritonError {
    #[error("Triton compilation failed: {0}")]
    CompilationFailed(String),
}

// ── Compute capability detection ─────────────────────────────────────

/// Detect the GPU's compute capability at runtime.
///
/// **Priority order:**
/// 1. `TRITON_COMPUTE_CAPABILITY` environment variable (e.g. `"80"`)
/// 2. Runtime query via cudarc on device 0
///
/// # Panics
///
/// Panics if no CUDA device is found **and** the env var is not set.
/// Also panics if the env var is set but cannot be parsed as an integer.
pub fn detect_compute_capability() -> i32 {
    // 1. Check env var override first
    if let Ok(val) = std::env::var("TRITON_COMPUTE_CAPABILITY") {
        let cc = val.parse::<i32>().unwrap_or_else(|_| {
            panic!(
                "TRITON_COMPUTE_CAPABILITY must be an integer (e.g. 80), got: {:?}",
                val
            )
        });
        tracing::info!("Using TRITON_COMPUTE_CAPABILITY={} from env var", cc);
        return cc;
    }

    // 2. Runtime detection via cudarc
    let ctx = cudarc::driver::CudaContext::new(0).unwrap_or_else(|e| {
        panic!(
            "No CUDA device found ({}). Set TRITON_COMPUTE_CAPABILITY env var for cross-compilation.",
            e
        )
    });

    let major = ctx
        .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .unwrap_or(7);
    let minor = ctx
        .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .unwrap_or(5);

    let cc = major * 10 + minor;
    tracing::info!("Detected GPU compute capability: sm_{}", cc);
    cc
}

/// Compile Triton-dialect MLIR text IR to PTX assembly.
///
/// Runs the full Triton compiler pipeline:
/// 1. Parse MLIR with Triton dialects registered
/// 2. Triton → TritonGPU conversion (assign tensor layouts)
/// 3. TritonGPU → LLVM dialect lowering
/// 4. LLVM IR → PTX via NVPTX backend
///
/// # Parameters
/// - `mlir`:                  MLIR module text containing Triton dialect ops.
/// - `num_warps`:             Number of warps per block (typically 4).
/// - `num_stages`:            Number of software-pipelining stages (typically 3).
/// - `compute_capability`:    GPU compute capability (e.g. 75, 80, 90).
///
/// # Returns
/// A [`CompilationResult`] containing the PTX string, shared memory
/// requirements, and the kernel function name.
pub fn compile_triton_mlir(
    mlir: &str,
    num_warps: i32,
    num_stages: i32,
    compute_capability: i32,
) -> Result<CompilationResult, TritonError> {
    tracing::info!(
        "Compiling MLIR to PTX ({} bytes of MLIR, warps={}, stages={}, cc=sm_{})",
        mlir.len(),
        num_warps,
        num_stages,
        compute_capability,
    );

    let result = triton_sys::compile_triton_mlir(mlir, num_warps, num_stages, compute_capability)
        .map_err(|e| TritonError::CompilationFailed(e.to_string()))?;

    tracing::info!(
        "PTX compilation successful ({} bytes, shared_mem={} bytes, kernel='{}')",
        result.ptx.len(),
        result.shared_mem_bytes,
        result.kernel_name,
    );
    Ok(result)
}
