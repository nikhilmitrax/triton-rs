//! # Reshape / Tensor Shape Operation Tests
//!
//! Tests tensor reshaping, expand_dims, and round-trip identity operations.
//! These validate the tt.reshape and tt.expand_dims MLIR emission.
//!
//! Maps to upstream: `test_ravel`, `test_squeeze`, `test_unsqueeze` from
//! `test_standard.py`, and `test_reshape`, `test_expand_dims` from `test_core.py`.
//!
//! ## Gap Status
//! - `tt.reshape` → supported in IR compiler — should work
//! - `tt.expand_dims` → supported in IR compiler — should work
//! - Actual data movement correctness on GPU is unvalidated until these tests run

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_exact_i32, gpu_stream, sequential_i32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Load 1D tensor, reshape to 2D (16×16), flatten back to 1D, store.
/// This tests that reshape is a no-op on the data layout (just reinterpretation).
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_reshape_round_trip<const BLOCK_SIZE: i32>(src: &Tensor<i32>, dst: &mut Tensor<i32>) {
    let pid = triton::program_id(0);
    let offsets = triton::arange(0, BLOCK_SIZE);
    let vals = triton::load(src + offsets);
    // Reshape 256 → 16×16 → 256 (round-trip should be identity)
    let reshaped = vals.reshape_to_2d(16, 16);
    let flat = reshaped.reshape_to_1d(BLOCK_SIZE);
    triton::store(dst + offsets, flat);
}

/// Load a 1D tensor, expand_dims to create a 2D column vector [N,1],
/// then store it back by collapsing to 1D.
/// Tests that expand_dims + reshape compose correctly.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_expand_dims_round_trip<const BLOCK_SIZE: i32>(
    src: &Tensor<i32>,
    dst: &mut Tensor<i32>,
) {
    let pid = triton::program_id(0);
    let offsets = triton::arange(0, BLOCK_SIZE);
    let vals = triton::load(src + offsets);
    // expand_dims(axis=1): [256] → [256, 1]
    let expanded = vals.expand_dims(1);
    // reshape back: [256, 1] → [256]
    let flat = expanded.reshape_to_1d(BLOCK_SIZE);
    triton::store(dst + offsets, flat);
}

/// Test reshaping to a different 2D shape and back.
/// 256 → 32×8 → 256.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_reshape_32x8<const BLOCK_SIZE: i32>(src: &Tensor<i32>, dst: &mut Tensor<i32>) {
    let pid = triton::program_id(0);
    let offsets = triton::arange(0, BLOCK_SIZE);
    let vals = triton::load(src + offsets);
    let reshaped = vals.reshape_to_2d(32, 8);
    let flat = reshaped.reshape_to_1d(BLOCK_SIZE);
    triton::store(dst + offsets, flat);
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

const ARRAY_SIZE: usize = 256;

/// Reshape 256 → 16×16 → 256 should be identity.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_reshape_16x16_round_trip() {
    let stream = gpu_stream();

    let src_host = sequential_i32_vec(ARRAY_SIZE);

    let src_dev = stream.memcpy_stod(&src_host).unwrap();
    let mut dst_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_reshape_round_tripLauncher::<256>::launch(&stream, 1, 1, 1, &src_dev, &mut dst_dev)
        .unwrap();

    stream.synchronize().unwrap();
    let dst_host: Vec<i32> = stream.memcpy_dtov(&dst_dev).unwrap();
    assert_exact_i32(&dst_host, &src_host);
}

/// Reshape 256 → 32×8 → 256 should be identity.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_reshape_32x8_round_trip() {
    let stream = gpu_stream();

    let src_host = sequential_i32_vec(ARRAY_SIZE);

    let src_dev = stream.memcpy_stod(&src_host).unwrap();
    let mut dst_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_reshape_32x8Launcher::<256>::launch(&stream, 1, 1, 1, &src_dev, &mut dst_dev).unwrap();

    stream.synchronize().unwrap();
    let dst_host: Vec<i32> = stream.memcpy_dtov(&dst_dev).unwrap();
    assert_exact_i32(&dst_host, &src_host);
}

/// expand_dims(1) then reshape back should be identity.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_expand_dims_round_trip() {
    let stream = gpu_stream();

    let src_host = sequential_i32_vec(ARRAY_SIZE);

    let src_dev = stream.memcpy_stod(&src_host).unwrap();
    let mut dst_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_expand_dims_round_tripLauncher::<256>::launch(&stream, 1, 1, 1, &src_dev, &mut dst_dev)
        .unwrap();

    stream.synchronize().unwrap();
    let dst_host: Vec<i32> = stream.memcpy_dtov(&dst_dev).unwrap();
    assert_exact_i32(&dst_host, &src_host);
}
