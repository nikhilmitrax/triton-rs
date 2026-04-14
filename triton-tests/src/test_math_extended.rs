//! # Extended Math Operation Tests
//!
//! Tests math functions beyond the basic unary ops (exp, log, sqrt, sin, cos).
//! These test functions that ARE wired up in the IR compiler but may or may not
//! survive through the full PTX pipeline.
//!
//! ## Gap Status
//! - `triton::tanh` → lowers through `exp`, `addf`, `divf`, and `subf`
//! - `triton::relu` → lowers to `arith.maximumf(x, 0)`
//! - `triton::sigmoid` → lowers to `1/(1+exp(-x))` without tensor `arith.negf`
//! - `triton::abs` → lowers to `max(x, -x)`
//!
//! Maps to upstream: `test_math_op`, `test_abs`, `test_clamp` from `test_core.py`.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, gpu_stream, random_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// tanh(x) lowered through a legal elementwise expansion.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_tanh_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = triton::tanh(x_val);
    triton::store_masked(out + offsets, result, mask);
}

/// relu(x) = max(x, 0) — emits arith.maximumf with a splatted zero.
/// This should work since arith.maximumf is proven via test_maximum.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_relu_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = triton::relu(x_val);
    triton::store_masked(out + offsets, result, mask);
}

/// sigmoid(x) = 1/(1+exp(-x)) — lowered through multiply-by-(-1),
/// exp, add, and divide.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_sigmoid_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = triton::sigmoid(x_val);
    triton::store_masked(out + offsets, result, mask);
}

/// abs(x) lowered via max(x, -x).
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_abs_f32<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let x_val = triton::load_masked(x + offsets, mask);
    let result = triton::abs(x_val);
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
fn test_tanh_f32() {
    let stream = gpu_stream();

    let x_host = random_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host.iter().map(|&x| x.tanh()).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_tanh_f32Launcher::<256>::launch(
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
    assert_close(&out_host, &expected, 1e-4, 1e-3);
}

/// relu — should pass since it uses arith.maximumf (proven to work).
#[test]
#[ignore = "requires CUDA GPU"]
fn test_relu_f32() {
    let stream = gpu_stream();

    let x_host = random_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host.iter().map(|&x| x.max(0.0)).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_relu_f32Launcher::<256>::launch(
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

/// relu with all-negative input — should produce all zeros.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_relu_f32_all_negative() {
    let stream = gpu_stream();

    let x_host: Vec<f32> = random_f32_vec(ARRAY_SIZE, 77)
        .into_iter()
        .map(|x| -(x.abs() + 0.01))
        .collect();
    let expected: Vec<f32> = vec![0.0; ARRAY_SIZE];

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_relu_f32Launcher::<256>::launch(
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

/// sigmoid — depends on math.exp working. Should pass since exp works.
/// Tests the inline expansion: 1/(1+exp(-x)).
#[test]
#[ignore = "requires CUDA GPU"]
fn test_sigmoid_f32() {
    let stream = gpu_stream();

    let x_host = random_f32_vec(ARRAY_SIZE, 42);
    let expected: Vec<f32> = x_host.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_sigmoid_f32Launcher::<256>::launch(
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
    assert_close(&out_host, &expected, 1e-4, 1e-3);
}

/// sigmoid boundary: x=0 should give exactly 0.5.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_sigmoid_f32_at_zero() {
    let stream = gpu_stream();

    let x_host: Vec<f32> = vec![0.0; ARRAY_SIZE];
    let expected: Vec<f32> = vec![0.5; ARRAY_SIZE];

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_sigmoid_f32Launcher::<256>::launch(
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
fn test_abs_f32() {
    let stream = gpu_stream();

    let x_host: Vec<f32> = random_f32_vec(ARRAY_SIZE, 42)
        .into_iter()
        .map(|x| x - 0.5)
        .collect();
    let expected: Vec<f32> = x_host.iter().map(|&x| x.abs()).collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE).unwrap();

    kernel_abs_f32Launcher::<256>::launch(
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
