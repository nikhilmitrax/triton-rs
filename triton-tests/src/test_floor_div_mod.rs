//! # Floor Division and Modulo Tests
//!
//! Tests element-wise floor division and modulo operations.
//!
//! Maps to upstream: `test_floor_div` from `test_standard.py`.
//!
//! ## Gap Status
//! - `triton::floor_div` → lowers to `arith.floordivsi` for integer tensors

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_exact_i32, gpu_stream};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_floor_div_i32<const BLOCK_SIZE: i32>(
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
    let result = triton::floor_div(a_val, b_val);
    triton::store_masked(out + offsets, result, mask);
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

const ARRAY_SIZE: usize = 1024;
const BS: usize = 256;
const GRID: u32 = (ARRAY_SIZE as u32 + BS as u32 - 1) / BS as u32;

/// floor_div on i32 tensors.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_floor_div_i32() {
    let stream = gpu_stream();

    let a_host: Vec<i32> = (0..ARRAY_SIZE as i32).map(|i| i * 7 + 3).collect();
    let b_host: Vec<i32> = (0..ARRAY_SIZE as i32).map(|i| (i % 16) + 1).collect();
    let expected: Vec<i32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a / b)
        .collect();

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_floor_div_i32Launcher::<256>::launch(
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
