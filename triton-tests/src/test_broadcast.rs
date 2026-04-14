//! # Broadcast Tests
//!
//! Tests broadcasting semantics: scalar→tensor expansion.
//!
//! Maps to upstream: `test_broadcast` from `test_core.py`.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, gpu_stream, random_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Add a scalar constant to each element — tests scalar splat broadcast.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_add_scalar<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    scalar_val: f32,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = x_val + scalar_val;
    triton::store_masked(out + offsets, result, mask);
}

/// Multiply by a scalar — tests scalar * tensor broadcast.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_mul_scalar<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    scalar_val: f32,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = x_val * scalar_val;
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
fn test_add_scalar_broadcast() {
    let stream = gpu_stream();
    let scalar = 3.14_f32;

    let x_host = random_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host.iter().map(|&x| x + scalar).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_add_scalarLauncher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &x_dev,
        &mut out_dev,
        scalar,
        ARRAY_SIZE as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let out_host: Vec<f32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_close(&out_host, &expected, 1e-6, 0.0);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_mul_scalar_broadcast() {
    let stream = gpu_stream();
    let scalar = 2.5_f32;

    let x_host = random_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host.iter().map(|&x| x * scalar).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_mul_scalarLauncher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &x_dev,
        &mut out_dev,
        scalar,
        ARRAY_SIZE as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let out_host: Vec<f32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_close(&out_host, &expected, 1e-5, 1e-5);
}
