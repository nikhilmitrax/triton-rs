//! # triton-backend
//!
//! High-level Rust API for the Triton compiler pipeline.
//! Wraps `triton-sys` to provide a safe, ergonomic interface for
//! compiling Triton-dialect MLIR to PTX assembly.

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
/// # Example
/// ```ignore
/// let ptx = triton_backend::compile_mlir_to_ptx(mlir_text)?;
/// println!("Generated {} bytes of PTX", ptx.len());
/// ```
pub fn compile_mlir_to_ptx(mlir: &str) -> Result<String, TritonError> {
    tracing::info!("Compiling MLIR to PTX ({} bytes of MLIR)", mlir.len());

    let ptx = triton_sys::compile_mlir_to_ptx(mlir)
        .map_err(|e| TritonError::CompilationFailed(e.to_string()))?;

    tracing::info!("PTX compilation successful ({} bytes)", ptx.len());
    Ok(ptx)
}
