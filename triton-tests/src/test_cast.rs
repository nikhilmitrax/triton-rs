//! # Type Casting Tests
//!
//! Tests type conversion between i32 and f32 via `.cast()`.
//!
//! Maps to upstream: `test_cast` from `test_core.py` (i32↔f32 subset).

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, assert_exact_i32, gpu_stream};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Load i32 values, cast to f32, store as f32.
/// Tests arith.sitofp emission.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_cast_i32_to_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<i32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = x_val.cast::<f32>();
    triton::store_masked(out + offsets, result, mask);
}

/// Load f32 values, cast to i32, store as i32.
/// Tests arith.fptosi emission.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_cast_f32_to_i32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<i32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = x_val.cast::<i32>();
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
fn test_cast_i32_to_f32() {
    let stream = gpu_stream();

    let x_host: Vec<i32> = (0..ARRAY_SIZE as i32).collect();
    let expected: Vec<f32> = x_host.iter().map(|&x| x as f32).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_cast_i32_to_f32Launcher::<256>::launch(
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
    assert_close(&out_host, &expected, 0.0, 0.0);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_cast_f32_to_i32() {
    let stream = gpu_stream();

    let x_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| i as f32 + 0.7).collect();
    let expected: Vec<i32> = x_host.iter().map(|&x| x as i32).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_cast_f32_to_i32Launcher::<256>::launch(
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
    let out_host: Vec<i32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_exact_i32(&out_host, &expected);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_cast_i32_to_f32_negative() {
    let stream = gpu_stream();

    let x_host: Vec<i32> = (-512..512).collect();
    let expected: Vec<f32> = x_host.iter().map(|&x| x as f32).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_cast_i32_to_f32Launcher::<256>::launch(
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
    assert_close(&out_host, &expected, 0.0, 0.0);
}
