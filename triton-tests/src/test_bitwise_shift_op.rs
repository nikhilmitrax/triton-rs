//! # Bitwise & Shift Operation Tests
//!
//! Tests bitwise AND, OR, XOR and shift left/right on i32 tensors.
//!
//! Maps to upstream: `test_bitwise_op`, `test_shift_op` from `test_core.py`.
//!
//! ## Gap Status
//! - `arith.andi` / `arith.ori` / `arith.xori` → should work (integer arith)
//! - `arith.shli` / `arith.shrsi` → should work
//! - These ops have never been tested end-to-end on GPU in triton-rs

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_exact_i32, gpu_stream, sequential_i32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Bitwise AND of two i32 tensors.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_bitwise_and<const BLOCK_SIZE: i32>(
    a: &Tensor<i32>,
    b: &Tensor<i32>,
    out: &mut Tensor<i32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val & b_val;
    triton::store_masked(out + offsets, result, mask);
}

/// Bitwise OR of two i32 tensors.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_bitwise_or<const BLOCK_SIZE: i32>(
    a: &Tensor<i32>,
    b: &Tensor<i32>,
    out: &mut Tensor<i32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val | b_val;
    triton::store_masked(out + offsets, result, mask);
}

/// Bitwise XOR of two i32 tensors.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_bitwise_xor<const BLOCK_SIZE: i32>(
    a: &Tensor<i32>,
    b: &Tensor<i32>,
    out: &mut Tensor<i32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val ^ b_val;
    triton::store_masked(out + offsets, result, mask);
}

/// Left shift: a << b (where b is small constant values).
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_shift_left<const BLOCK_SIZE: i32>(
    a: &Tensor<i32>,
    b: &Tensor<i32>,
    out: &mut Tensor<i32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val << b_val;
    triton::store_masked(out + offsets, result, mask);
}

/// Right shift: a >> b (arithmetic/signed shift right).
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_shift_right<const BLOCK_SIZE: i32>(
    a: &Tensor<i32>,
    b: &Tensor<i32>,
    out: &mut Tensor<i32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val >> b_val;
    triton::store_masked(out + offsets, result, mask);
}

/// Modulo (remainder): a % b on i32 tensors.
/// Tests arith.remsi emission.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_modulo<const BLOCK_SIZE: i32>(
    a: &Tensor<i32>,
    b: &Tensor<i32>,
    out: &mut Tensor<i32>,
    n_elements: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < n_elements;
    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);
    let result = a_val % b_val;
    triton::store_masked(out + offsets, result, mask);
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

const ARRAY_SIZE: usize = 1024;
const BS: usize = 256;
const GRID: u32 = (ARRAY_SIZE as u32 + BS as u32 - 1) / BS as u32;

/// Helper: generate i32 test data with specific bit patterns.
fn bitwise_test_data() -> (Vec<i32>, Vec<i32>) {
    let a: Vec<i32> = (0..ARRAY_SIZE as i32)
        .map(|i| (i * 7 + 3) & 0xFFFF)
        .collect();
    let b: Vec<i32> = (0..ARRAY_SIZE as i32)
        .map(|i| (i * 13 + 5) & 0xFFFF)
        .collect();
    (a, b)
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_bitwise_and_i32() {
    let stream = gpu_stream();
    let (a_host, b_host) = bitwise_test_data();
    let expected: Vec<i32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a & b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_bitwise_andLauncher::<256>::launch(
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
    let out_host: Vec<i32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_exact_i32(&out_host, &expected);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_bitwise_or_i32() {
    let stream = gpu_stream();
    let (a_host, b_host) = bitwise_test_data();
    let expected: Vec<i32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a | b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_bitwise_orLauncher::<256>::launch(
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
    let out_host: Vec<i32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_exact_i32(&out_host, &expected);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_bitwise_xor_i32() {
    let stream = gpu_stream();
    let (a_host, b_host) = bitwise_test_data();
    let expected: Vec<i32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a ^ b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_bitwise_xorLauncher::<256>::launch(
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
    let out_host: Vec<i32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_exact_i32(&out_host, &expected);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_shift_left_i32() {
    let stream = gpu_stream();

    let a_host: Vec<i32> = (0..ARRAY_SIZE as i32).collect();
    // Shift amounts: 0-3 (small to avoid overflow)
    let b_host: Vec<i32> = (0..ARRAY_SIZE as i32).map(|i| i % 4).collect();
    let expected: Vec<i32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a << b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_shift_leftLauncher::<256>::launch(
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
    let out_host: Vec<i32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_exact_i32(&out_host, &expected);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_shift_right_i32() {
    let stream = gpu_stream();

    let a_host: Vec<i32> = (0..ARRAY_SIZE as i32)
        .map(|i| i * 16) // Values large enough that shifting makes sense
        .collect();
    // Shift amounts: 0-3
    let b_host: Vec<i32> = (0..ARRAY_SIZE as i32).map(|i| i % 4).collect();
    let expected: Vec<i32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a >> b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_shift_rightLauncher::<256>::launch(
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
    let out_host: Vec<i32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_exact_i32(&out_host, &expected);
}

/// Modulo operation: a % b.
/// Tests arith.remsi — first time this op is tested end-to-end.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_modulo_i32() {
    let stream = gpu_stream();

    let a_host: Vec<i32> = (0..ARRAY_SIZE as i32).map(|i| i * 7 + 3).collect();
    // Non-zero divisors (1 to 16, repeating)
    let b_host: Vec<i32> = (0..ARRAY_SIZE as i32).map(|i| (i % 16) + 1).collect();
    let expected: Vec<i32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a % b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_moduloLauncher::<256>::launch(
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
    let out_host: Vec<i32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_exact_i32(&out_host, &expected);
}
