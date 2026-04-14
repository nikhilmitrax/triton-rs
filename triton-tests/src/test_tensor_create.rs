//! # Tensor Creation Tests
//!
//! Tests `triton::arange` and tensor creation intrinsics.
//!
//! Maps to upstream: `test_arange`, `test_full` from `test_core.py`.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_exact_i32, gpu_stream};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Store arange(0, BLOCK_SIZE) to output — validates arange produces [0, 1, 2, ...].
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_arange_store<const BLOCK_SIZE: i32>(out: &mut Tensor<i32>) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    triton::store(out + offsets, offsets);
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

/// Validates that arange(0, 256) produces [0, 1, 2, ..., 255].
#[test]
#[ignore = "requires CUDA GPU"]
fn test_arange_sequential() {
    let stream = gpu_stream();

    const ARRAY_SIZE: usize = 256;

    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_arange_storeLauncher::<256>::launch(&stream, 1, 1, 1, &mut out_dev).unwrap();

    stream.synchronize().unwrap();

    let out_host: Vec<i32> = stream.memcpy_dtov(&out_dev).unwrap();
    let expected: Vec<i32> = (0..ARRAY_SIZE as i32).collect();
    assert_exact_i32(&out_host, &expected);
}

/// Validates arange across multiple blocks — indices should be globally sequential.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_arange_multi_block() {
    let stream = gpu_stream();

    const ARRAY_SIZE: usize = 1024; // 4 blocks of 256

    let mut out_dev = stream.alloc_zeros::<i32>(ARRAY_SIZE).unwrap();

    kernel_arange_storeLauncher::<256>::launch(&stream, 4, 1, 1, &mut out_dev).unwrap();

    stream.synchronize().unwrap();

    let out_host: Vec<i32> = stream.memcpy_dtov(&out_dev).unwrap();
    let expected: Vec<i32> = (0..ARRAY_SIZE as i32).collect();
    assert_exact_i32(&out_host, &expected);
}
