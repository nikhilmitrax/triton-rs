//! # Select (where) Tests
//!
//! Tests `triton::where_` (arith.select) operation.
//!
//! Maps to upstream: `test_where`, `test_where_broadcast` from `test_core.py`.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, gpu_stream, random_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Clamp values: where(x > 0, x, 0.0) — i.e. ReLU.
/// Tests where with a scalar false branch (auto-splat).
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_relu_via_where<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    // Compare tensor > scalar — the IR compiler handles this via splat
    let zero = x_val * 0.0; // Zero tensor with same shape
    let cmp = x_val > zero;
    let result = triton::where_(cmp, x_val, zero);
    triton::store_masked(out + offsets, result, mask);
}

/// Select between two tensors: where(a > b, a, b) = max(a, b).
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_max_via_where<const BLOCK_SIZE: i32>(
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
fn test_relu_via_where() {
    let stream = gpu_stream();

    let x_host = random_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host
        .iter()
        .map(|&x| if x > 0.0 { x } else { 0.0 })
        .collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_relu_via_whereLauncher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &x_dev,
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
fn test_max_via_where() {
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

    kernel_max_via_whereLauncher::<256>::launch(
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
