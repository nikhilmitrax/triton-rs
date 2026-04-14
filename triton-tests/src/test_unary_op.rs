//! # Unary Math Operation Tests
//!
//! Tests element-wise unary math operations on f32 tensors.
//!
//! Maps to upstream: `test_unary_op`, `test_math_op` from `test_core.py`.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, gpu_stream, random_f32_vec, random_positive_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_exp_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = triton::exp(x_val);
    triton::store_masked(out + offsets, result, mask);
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_log_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = triton::log(x_val);
    triton::store_masked(out + offsets, result, mask);
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_sqrt_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = triton::sqrt(x_val);
    triton::store_masked(out + offsets, result, mask);
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_sin_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = triton::sin(x_val);
    triton::store_masked(out + offsets, result, mask);
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_cos_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = triton::cos(x_val);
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
fn test_exp_f32() {
    let stream = gpu_stream();
    let x_host: Vec<f32> = random_f32_vec(ARRAY_SIZE, 42)
        .into_iter()
        .map(|x| x * 5.0)
        .collect();
    let expected: Vec<f32> = x_host.iter().map(|&x| x.exp()).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_exp_f32Launcher::<256>::launch(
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
    assert_close(&out_host, &expected, 1e-4, 1e-4);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_log_f32() {
    let stream = gpu_stream();
    let x_host = random_positive_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host.iter().map(|&x| x.ln()).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_log_f32Launcher::<256>::launch(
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
    assert_close(&out_host, &expected, 1e-4, 1e-4);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_sqrt_f32() {
    let stream = gpu_stream();
    let x_host = random_positive_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host.iter().map(|&x| x.sqrt()).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_sqrt_f32Launcher::<256>::launch(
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
    assert_close(&out_host, &expected, 1e-5, 1e-5);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_sin_f32() {
    let stream = gpu_stream();
    let x_host = random_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host.iter().map(|&x| x.sin()).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_sin_f32Launcher::<256>::launch(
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
    assert_close(&out_host, &expected, 1e-4, 1e-4);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_cos_f32() {
    let stream = gpu_stream();
    let x_host = random_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host.iter().map(|&x| x.cos()).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_cos_f32Launcher::<256>::launch(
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
    assert_close(&out_host, &expected, 1e-4, 1e-4);
}
