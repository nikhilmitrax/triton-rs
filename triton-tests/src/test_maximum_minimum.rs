//! # Maximum / Minimum Tests
//!
//! Tests element-wise maximum and minimum operations.
//!
//! Maps to upstream: `test_maximum_minium` from `test_standard.py`.
//!
//! ## Gap Status
//! - `triton::maximum` → lowers to `arith.maximumf`
//! - `triton::minimum` → lowers to `arith.minimumf`

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, gpu_stream, random_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Element-wise maximum of two tensors.
/// Uses triton::maximum which maps to arith.maximumf.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_maximum_f32<const BLOCK_SIZE: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = triton::maximum(a_val, b_val);
    triton::store_masked(out + offsets, result, mask);
}

/// Element-wise minimum of two tensors.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_minimum_f32<const BLOCK_SIZE: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = triton::minimum(a_val, b_val);
    triton::store_masked(out + offsets, result, mask);
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

const ARRAY_SIZE: usize = 1024;
const BS: usize = 256;
const GRID: u32 = (ARRAY_SIZE as u32 + BS as u32 - 1) / BS as u32;

#[test]
#[ignore = "requires CUDA GPU"]
fn test_maximum_f32() {
    let stream = gpu_stream();

    let a_host = random_f32_vec(ARRAY_SIZE, 42);
    let b_host = random_f32_vec(ARRAY_SIZE, 137);
    let expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a.max(b))
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_maximum_f32Launcher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &a_dev,
        &b_dev,
        &mut out_dev,
        ARRAY_SIZE as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let out_host: Vec<f32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_close(&out_host, &expected, 1e-6, 0.0);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_maximum_f32_with_negatives() {
    let stream = gpu_stream();

    // Include extreme values: -1, 0, 1
    let a_host = random_f32_vec(ARRAY_SIZE, 999);
    let b_host: Vec<f32> = vec![0.0; ARRAY_SIZE];
    let expected: Vec<f32> = a_host.iter().map(|&a| a.max(0.0)).collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_maximum_f32Launcher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &a_dev,
        &b_dev,
        &mut out_dev,
        ARRAY_SIZE as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let out_host: Vec<f32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_close(&out_host, &expected, 1e-6, 0.0);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_minimum_f32() {
    let stream = gpu_stream();

    let a_host = random_f32_vec(ARRAY_SIZE, 42);
    let b_host = random_f32_vec(ARRAY_SIZE, 137);
    let expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a.min(b))
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_minimum_f32Launcher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &a_dev,
        &b_dev,
        &mut out_dev,
        ARRAY_SIZE as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let out_host: Vec<f32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_close(&out_host, &expected, 1e-6, 0.0);
}
