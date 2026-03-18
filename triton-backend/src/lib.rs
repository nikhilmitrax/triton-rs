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

/// Compile Triton-dialect MLIR text IR to PTX assembly.
///
/// Runs the full Triton compiler pipeline:
/// 1. Parse MLIR with Triton dialects registered
/// 2. Triton → TritonGPU conversion (assign tensor layouts)
/// 3. TritonGPU → LLVM dialect lowering
/// 4. LLVM IR → PTX via NVPTX backend
///
/// # Parameters
/// - `mlir`:       MLIR module text containing Triton dialect ops.
/// - `num_warps`:  Number of warps per block (typically 4).
/// - `num_stages`: Number of software-pipelining stages (typically 3).
///
/// # Returns
/// A [`CompilationResult`] containing the PTX string, shared memory
/// requirements, and the kernel function name.
///
/// # Example
/// ```ignore
/// let result = triton_backend::compile_triton_mlir(mlir_text, 4, 3)?;
/// println!("Kernel '{}' needs {} bytes of shared memory",
///     result.kernel_name, result.shared_mem_bytes);
/// ```
pub fn compile_triton_mlir(
    mlir: &str,
    num_warps: i32,
    num_stages: i32,
) -> Result<CompilationResult, TritonError> {
    tracing::info!(
        "Compiling MLIR to PTX ({} bytes of MLIR, warps={}, stages={})",
        mlir.len(),
        num_warps,
        num_stages,
    );

    let result = triton_sys::compile_triton_mlir(mlir, num_warps, num_stages)
        .map_err(|e| TritonError::CompilationFailed(e.to_string()))?;

    tracing::info!(
        "PTX compilation successful ({} bytes, shared_mem={} bytes, kernel='{}')",
        result.ptx.len(),
        result.shared_mem_bytes,
        result.kernel_name,
    );
    Ok(result)
}
