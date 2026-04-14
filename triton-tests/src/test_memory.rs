//! # Memory Operation Tests
//!
//! Tests masked load/store correctness and sentinel-region integrity.
//!
//! Maps to upstream: `test_masked_load`, `test_store_constant` from `test_core.py`.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, assert_sentinel_intact, gpu_stream, sequential_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Copy elements from `src` to `dst` with mask — validates masked load + masked store.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_masked_copy<const BLOCK_SIZE: i32>(
    src: &Tensor<f32>,
    dst: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let val = triton::load_masked(src + offsets, mask);
    triton::store_masked(dst + offsets, val, mask);
}

/// Store a computed value (input * 2.0 + 1.0) — validates load → compute → store pipeline.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_compute_store<const BLOCK_SIZE: i32>(
    src: &Tensor<f32>,
    dst: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let val = triton::load_masked(src + offsets, mask);
    let result = val * 2.0 + 1.0;
    triton::store_masked(dst + offsets, result, mask);
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

const BS: usize = 256;

/// Test masked copy with N not a multiple of BLOCK_SIZE.
/// Verifies:
/// 1. Valid region elements are copied correctly
/// 2. Sentinel region beyond N is untouched
#[test]
#[ignore = "requires CUDA GPU"]
fn test_masked_load_store_unaligned() {
    let stream = gpu_stream();

    let n: usize = 1000; // Not a multiple of 256
    let grid_coverage = ((n + BS - 1) / BS) * BS; // 1024
    let grid = (grid_coverage / BS) as u32;

    let src_host = sequential_f32_vec(n);
    let sentinel = -999.0_f32;
    let dst_init: Vec<f32> = vec![sentinel; grid_coverage];

    let src_dev = stream.memcpy_stod(&src_host).unwrap();
    let mut dst_dev = stream.memcpy_stod(&dst_init).unwrap();

    kernel_masked_copyLauncher::<256>::launch(
        &stream,
        grid,
        1,
        1,
        &src_dev,
        &mut dst_dev,
        n as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();

    let dst_host: Vec<f32> = stream.memcpy_dtov(&dst_dev).unwrap();

    // Valid region: elements 0..n should match source
    assert_close(&dst_host[..n], &src_host, 0.0, 0.0);

    // Sentinel region: elements n..grid_coverage should be untouched
    assert_sentinel_intact(&dst_host[n..], sentinel);
}

/// Test masked copy with N exactly a multiple of BLOCK_SIZE.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_masked_load_store_aligned() {
    let stream = gpu_stream();

    let n: usize = 1024; // Exactly 4 blocks
    let grid = (n / BS) as u32;

    let src_host = sequential_f32_vec(n);

    let src_dev = stream.memcpy_stod(&src_host).unwrap();
    let mut dst_dev = stream.alloc_zeros::<f32>(n).unwrap();

    kernel_masked_copyLauncher::<256>::launch(
        &stream,
        grid,
        1,
        1,
        &src_dev,
        &mut dst_dev,
        n as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();

    let dst_host: Vec<f32> = stream.memcpy_dtov(&dst_dev).unwrap();
    assert_close(&dst_host, &src_host, 0.0, 0.0);
}

/// Test compute pipeline: load → multiply → add → store.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_compute_and_store() {
    let stream = gpu_stream();

    let n: usize = 1024;
    let grid = (n / BS) as u32;

    let src_host = sequential_f32_vec(n);
    let expected: Vec<f32> = src_host.iter().map(|&x| x * 2.0 + 1.0).collect();

    let src_dev = stream.memcpy_stod(&src_host).unwrap();
    let mut dst_dev = stream.alloc_zeros::<f32>(n).unwrap();

    kernel_compute_storeLauncher::<256>::launch(
        &stream,
        grid,
        1,
        1,
        &src_dev,
        &mut dst_dev,
        n as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();

    let dst_host: Vec<f32> = stream.memcpy_dtov(&dst_dev).unwrap();
    assert_close(&dst_host, &expected, 1e-5, 1e-5);
}
