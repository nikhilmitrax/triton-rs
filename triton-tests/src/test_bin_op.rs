//! # Binary Operation Tests
//!
//! Tests element-wise binary arithmetic operations on f32 tensors.
//!
//! Maps to upstream: `test_bin_op` from `test_core.py` (f32×f32 subset).

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, gpu_stream, random_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions — one per operation
// ═══════════════════════════════════════════════════════════════════════

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_add_f32<const BLOCK_SIZE: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    c: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val + b_val;
    triton::store_masked(c + offsets, result, mask);
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_sub_f32<const BLOCK_SIZE: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    c: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val - b_val;
    triton::store_masked(c + offsets, result, mask);
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_mul_f32<const BLOCK_SIZE: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    c: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val * b_val;
    triton::store_masked(c + offsets, result, mask);
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_div_f32<const BLOCK_SIZE: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    c: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val / b_val;
    triton::store_masked(c + offsets, result, mask);
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

const ARRAY_SIZE: usize = 1024;
const BS: usize = 256;
const GRID: u32 = (ARRAY_SIZE as u32 + BS as u32 - 1) / BS as u32;

#[test]
#[ignore = "requires CUDA GPU"]
fn test_add_f32() {
    let stream = gpu_stream();

    let a_host = random_f32_vec(ARRAY_SIZE, 42);
    let b_host = random_f32_vec(ARRAY_SIZE, 137);
    let expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a + b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut c_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_add_f32Launcher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &a_dev,
        &b_dev,
        &mut c_dev,
        ARRAY_SIZE as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev).unwrap();
    assert_close(&c_host, &expected, 1e-6, 1e-4);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_sub_f32() {
    let stream = gpu_stream();

    let a_host = random_f32_vec(ARRAY_SIZE, 42);
    let b_host = random_f32_vec(ARRAY_SIZE, 137);
    let expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a - b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut c_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_sub_f32Launcher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &a_dev,
        &b_dev,
        &mut c_dev,
        ARRAY_SIZE as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev).unwrap();
    assert_close(&c_host, &expected, 1e-6, 1e-4);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_mul_f32() {
    let stream = gpu_stream();

    let a_host = random_f32_vec(ARRAY_SIZE, 42);
    let b_host = random_f32_vec(ARRAY_SIZE, 137);
    let expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a * b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut c_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_mul_f32Launcher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &a_dev,
        &b_dev,
        &mut c_dev,
        ARRAY_SIZE as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev).unwrap();
    assert_close(&c_host, &expected, 1e-6, 1e-4);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_div_f32() {
    let stream = gpu_stream();

    let a_host = random_f32_vec(ARRAY_SIZE, 42);
    let b_host: Vec<f32> = random_f32_vec(ARRAY_SIZE, 137)
        .into_iter()
        .map(|x| if x.abs() < 0.1 { 0.5 } else { x })
        .collect();
    let expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a / b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut c_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_div_f32Launcher::<256>::launch(
        &stream,
        GRID,
        1,
        1,
        &a_dev,
        &b_dev,
        &mut c_dev,
        ARRAY_SIZE as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev).unwrap();
    assert_close(&c_host, &expected, 1e-5, 1e-4);
}
