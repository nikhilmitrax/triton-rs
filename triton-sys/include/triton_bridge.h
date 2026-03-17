#ifndef TRITON_BRIDGE_H
#define TRITON_BRIDGE_H

// cxx-compatible C++ bridge header for Triton MLIR → PTX compilation.
// This header is included by the cxx-generated code.

#include "rust/cxx.h"

/// Compile Triton-dialect MLIR text to PTX assembly.
///
/// Runs the full Triton compiler pipeline:
///   Triton IR → TritonGPU IR → LLVM dialect → LLVM IR → PTX
///
/// @param mlir_text  MLIR module text containing Triton dialect ops.
/// @return           PTX assembly string.
/// @throws           std::runtime_error on compilation failure.
rust::String compile_mlir_to_ptx(rust::Str mlir_text);

#endif // TRITON_BRIDGE_H
