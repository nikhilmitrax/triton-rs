//! # Comparison Operation Tests
//!
//! Tests comparison operators that produce boolean mask tensors.
//! Validates mask correctness by using it to conditionally store values.
//!
//! Maps to upstream: `test_compare_op` from `test_core.py`.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, gpu_stream, random_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Compares a < b, selects a where true, b where false → min(a, b).
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_lt_select_f32<const BLOCK_SIZE: i32>(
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
    // Test the < comparison op (produces i1 mask), then conditional select
    let cmp = a_val < b_val;
    let result = triton::where_(cmp, a_val, b_val);
    triton::store_masked(out + offsets, result, mask);
}

/// Compares a > b, selects a where true, else b → max(a, b).
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_gt_select_f32<const BLOCK_SIZE: i32>(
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
    let cmp = a_val > b_val;
    let result = triton::where_(cmp, a_val, b_val);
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
fn test_lt_select() {
    let stream = gpu_stream();

    let a_host = random_f32_vec(ARRAY_SIZE, 42);
    let b_host = random_f32_vec(ARRAY_SIZE, 137);
    // where(a < b, a, b) = min(a, b)
    let expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| if a < b { a } else { b })
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_lt_select_f32Launcher::<256>::launch(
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
fn test_gt_select() {
    let stream = gpu_stream();

    let a_host = random_f32_vec(ARRAY_SIZE, 42);
    let b_host = random_f32_vec(ARRAY_SIZE, 137);
    // where(a > b, a, b) = max(a, b)
    let expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| if a > b { a } else { b })
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_gt_select_f32Launcher::<256>::launch(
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
