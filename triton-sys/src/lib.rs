//! # triton-sys
//!
//! Low-level FFI bindings to the Triton compiler via the `cxx` crate.
//! Provides `compile_triton_mlir()` which takes Triton-dialect MLIR text
//! and returns a [`CompilationResult`] containing PTX assembly, shared
//! memory requirements, and the kernel name.

#[cxx::bridge]
mod ffi {
    /// Result of compiling Triton-dialect MLIR to PTX assembly.
    ///
    /// Returned by `compile_triton_mlir` after the full Triton lowering
    /// pipeline completes successfully.
    struct CompilationResult {
        /// Generated PTX assembly string.
        ptx: String,
        /// Required shared memory in bytes (from the `ttg.shared` module attribute).
        shared_mem_bytes: u32,
        /// Name of the kernel entry-point function.
        kernel_name: String,
    }

    unsafe extern "C++" {
        include!("triton-sys/include/triton_bridge.h");

        /// Compile Triton-dialect MLIR text IR to PTX assembly.
        ///
        /// Runs the full Triton compiler pipeline:
        /// 1. Parse MLIR (with Triton dialect registered)
        /// 2. Triton → TritonGPU conversion
        /// 3. TritonGPU → LLVM dialect conversion
        /// 4. LLVM dialect → LLVM IR translation
        /// 5. LLVM NVPTX backend → PTX assembly
        ///
        /// Returns a CompilationResult on success, or an error via cxx::Exception.
        fn compile_triton_mlir(
            mlir_text: &str,
            num_warps: i32,
            num_stages: i32,
            compute_capability: i32,
        ) -> Result<CompilationResult>;
    }
}

// Re-export the shared struct so downstream crates can use it.
pub use ffi::CompilationResult;

/// Compile Triton-dialect MLIR to PTX assembly.
///
/// This is the main entry point for the Triton compilation pipeline.
/// Accepts MLIR text containing Triton dialect ops (tt.func, tt.load,
/// tt.store, etc.) and produces a [`CompilationResult`] with the PTX
/// assembly, shared memory requirements, and kernel name.
pub fn compile_triton_mlir(
    mlir: &str,
    num_warps: i32,
    num_stages: i32,
    compute_capability: i32,
) -> Result<CompilationResult, cxx::Exception> {
    ffi::compile_triton_mlir(mlir, num_warps, num_stages, compute_capability)
}
