#ifndef TRITON_BRIDGE_H
#define TRITON_BRIDGE_H

// cxx-compatible C++ bridge header for Triton MLIR → PTX compilation.
//
// NOTE: The CompilationResult struct is defined by the cxx code generator
// (from the Rust #[cxx::bridge] in triton-sys/src/lib.rs).
// We only forward-declare it here so the function signature compiles.

#include "rust/cxx.h"
#include <cstdint>

struct CompilationResult;

/// Compile Triton-dialect MLIR text to PTX assembly.
///
/// @param mlir_text            MLIR module text containing Triton dialect ops.
/// @param num_warps            Number of warps per block.
/// @param num_stages           Number of software-pipelining stages.
/// @param compute_capability   GPU compute capability (e.g. 75, 80, 90).
/// @return                     CompilationResult with PTX, shared memory size, and kernel name.
/// @throws                     std::runtime_error on compilation failure.
CompilationResult compile_triton_mlir(rust::Str mlir_text, int32_t num_warps, int32_t num_stages, int32_t compute_capability);

/// Parse and verify Triton-dialect MLIR without lowering it to PTX.
///
/// @param mlir_text            MLIR module text containing Triton dialect ops.
/// @throws                     std::runtime_error on parser or verifier failure.
void validate_triton_mlir(rust::Str mlir_text);

#endif // TRITON_BRIDGE_H
