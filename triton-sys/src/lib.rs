//! # triton-sys
//!
//! Low-level FFI bindings to the Triton compiler via the `cxx` crate.
//! Provides `compile_mlir_to_ptx()` which takes Triton-dialect MLIR text
//! and returns compiled PTX assembly by running the full Triton lowering
//! pipeline (Triton → TritonGPU → LLVM → PTX).

#[cxx::bridge]
mod ffi {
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
        /// Returns the PTX string on success, or an error via cxx::Exception.
        fn compile_mlir_to_ptx(mlir_text: &str) -> Result<String>;
    }
}

/// Compile Triton-dialect MLIR to PTX assembly.
///
/// This is the main entry point for the Triton compilation pipeline.
/// Accepts MLIR text containing Triton dialect ops (tt.func, tt.load,
/// tt.store, etc.) and produces PTX assembly for NVIDIA GPUs.
pub fn compile_mlir_to_ptx(mlir: &str) -> Result<String, cxx::Exception> {
    ffi::compile_mlir_to_ptx(mlir)
}
