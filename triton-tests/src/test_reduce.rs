//! # Reduction Tests
//!
//! Tests `triton::sum` and `triton::max` reduction operations.
//!
//! Maps to upstream: `test_reduce1d`, `test_reduce` from `test_core.py`.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, gpu_stream, random_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Compute row-wise sum of a 2D tile and store the result.
///
/// Each program loads a [BLOCK_M × BLOCK_N] tile, reduces along axis 1
/// (sum across columns), producing a [BLOCK_M] vector, and stores it.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_sum_reduce<const BLOCK_M: i32, const BLOCK_N: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    stride_m: i32,
) {
    let pid = triton::program_id(0);

    let offs_m = pid * BLOCK_M + triton::arange(0, BLOCK_M);
    let offs_n = triton::arange(0, BLOCK_N);

    let offs_m_col = offs_m.expand_dims(1); // [BLOCK_M, 1]
    let offs_n_row = offs_n.expand_dims(0); // [1, BLOCK_N]

    let ptrs = x + offs_m_col * stride_m + offs_n_row;
    let tile = triton::load(ptrs); // [BLOCK_M, BLOCK_N]

    let row_sums = triton::sum(&tile, 1); // [BLOCK_M]

    triton::store(out + offs_m, row_sums);
}

/// Compute row-wise max of a 2D tile and store the result.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_max_reduce<const BLOCK_M: i32, const BLOCK_N: i32>(
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    stride_m: i32,
) {
    let pid = triton::program_id(0);

    let offs_m = pid * BLOCK_M + triton::arange(0, BLOCK_M);
    let offs_n = triton::arange(0, BLOCK_N);

    let offs_m_col = offs_m.expand_dims(1); // [BLOCK_M, 1]
    let offs_n_row = offs_n.expand_dims(0); // [1, BLOCK_N]

    let ptrs = x + offs_m_col * stride_m + offs_n_row;
    let tile = triton::load(ptrs); // [BLOCK_M, BLOCK_N]

    let row_maxs = triton::max(&tile, 1); // [BLOCK_M]

    triton::store(out + offs_m, row_maxs);
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

const ROWS: usize = 64;
const COLS: usize = 32;

#[test]
#[ignore = "requires CUDA GPU"]
fn test_sum_axis1() {
    let stream = gpu_stream();

    let x_host = random_f32_vec(ROWS * COLS, 42);

    // CPU reference: sum each row
    let expected: Vec<f32> = (0..ROWS)
        .map(|m| x_host[m * COLS..(m + 1) * COLS].iter().sum())
        .collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ROWS).unwrap();

    kernel_sum_reduceLauncher::<64, 32>::launch(
        &stream,
        1,
        1,
        1,
        &x_dev,
        &mut out_dev,
        COLS as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let out_host: Vec<f32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_close(&out_host, &expected, 1e-3, 1e-3);
}

#[test]
#[ignore = "requires CUDA GPU"]
fn test_max_axis1() {
    let stream = gpu_stream();

    let x_host = random_f32_vec(ROWS * COLS, 42);

    // CPU reference: max of each row
    let expected: Vec<f32> = (0..ROWS)
        .map(|m| {
            x_host[m * COLS..(m + 1) * COLS]
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect();

    let x_dev = stream.memcpy_stod(&x_host).unwrap();
    let mut out_dev = stream.alloc_zeros::<f32>(ROWS).unwrap();

    kernel_max_reduceLauncher::<64, 32>::launch(
        &stream,
        1,
        1,
        1,
        &x_dev,
        &mut out_dev,
        COLS as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let out_host: Vec<f32> = stream.memcpy_dtov(&out_dev).unwrap();
    assert_close(&out_host, &expected, 1e-5, 0.0);
}
