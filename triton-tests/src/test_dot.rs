//! # Dot Product (Matrix Multiply) Tests
//!
//! Tests `triton::dot` which emits `tt.dot` for matrix multiplication.
//!
//! Maps to upstream: `test_dot` from `test_core.py`, `test_simple_matmul`
//! from `test_matmul.py`.
//!
//! ## Gap Status
//! - `tt.dot` MLIR emission is implemented in the IR compiler
//! - Minimum tile sizes required by CUDA hardware (K ≥ 16 for f32)
//! - This is the FIRST end-to-end tt.dot test — may reveal lowering issues

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_close, gpu_stream, random_f32_vec};

// ═══════════════════════════════════════════════════════════════════════
// Kernel definitions
// ═══════════════════════════════════════════════════════════════════════

/// Simple 2D matmul: C = A @ B + C
/// Single-tile: loads entire MxK and KxN tiles, computes dot.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_dot_single_tile<const BLOCK_M: i32, const BLOCK_N: i32, const BLOCK_K: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    c: &mut Tensor<f32>,
    stride_am: i32,
    stride_bk: i32,
    stride_cm: i32,
) {
    let pid = triton::program_id(0);

    // Compute tile offsets
    let offs_m = triton::arange(0, BLOCK_M);
    let offs_n = triton::arange(0, BLOCK_N);
    let offs_k = triton::arange(0, BLOCK_K);

    // Load A tile: [BLOCK_M, BLOCK_K]
    let a_ptrs = a + offs_m.expand_dims(1) * stride_am + offs_k.expand_dims(0);
    let a_tile = triton::load(a_ptrs);

    // Load B tile: [BLOCK_K, BLOCK_N]
    let b_ptrs = b + offs_k.expand_dims(1) * stride_bk + offs_n.expand_dims(0);
    let b_tile = triton::load(b_ptrs);

    // Accumulator: zeros [BLOCK_M, BLOCK_N]
    let acc = triton::zeros::<f32>(BLOCK_M, BLOCK_N);

    // Compute: C = A @ B + acc
    let result = triton::dot(a_tile, b_tile, acc);

    // Store C tile
    let c_ptrs = c + offs_m.expand_dims(1) * stride_cm + offs_n.expand_dims(0);
    triton::store(c_ptrs, result);
}

/// Compile-only dot variant that requests TF32 tensor-core input precision.
#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_dot_input_precision_tf32<
    const BLOCK_M: i32,
    const BLOCK_N: i32,
    const BLOCK_K: i32,
>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    stride_am: i32,
    stride_bk: i32,
) {
    let offs_m = triton::arange(0, BLOCK_M);
    let offs_n = triton::arange(0, BLOCK_N);
    let offs_k = triton::arange(0, BLOCK_K);

    let a_ptrs = a + offs_m.expand_dims(1) * stride_am + offs_k.expand_dims(0);
    let a_tile = triton::load(a_ptrs);
    let b_ptrs = b + offs_k.expand_dims(1) * stride_bk + offs_n.expand_dims(0);
    let b_tile = triton::load(b_ptrs);
    let acc = triton::zeros::<f32>(BLOCK_M, BLOCK_N);

    let result =
        triton::dot_with_input_precision(a_tile, b_tile, acc, triton::InputPrecision::Tf32);
}

// ═══════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════

/// CPU reference matmul for small matrices.
fn cpu_matmul(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
    c
}

#[test]
fn test_dot_with_input_precision_tf32_mlir() {
    let ast = kernel_dot_input_precision_tf32Launcher::<16, 16, 16>::compile();
    let mlir = triton_backend::ir_compiler::MlirCompiler::new().compile(&ast);

    assert!(
        mlir.contains("tt.dot"),
        "Expected tt.dot in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("inputPrecision = tf32"),
        "Expected explicit TF32 input precision in MLIR:\n{}",
        mlir
    );
}

/// 16×16 matmul with K=16 (minimum for f32 on most CUDA hardware).
/// This is the smallest possible tt.dot test.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_dot_16x16x16() {
    let stream = gpu_stream();

    let m = 16usize;
    let n = 16usize;
    let k = 16usize;

    let a_host = random_f32_vec(m * k, 42);
    let b_host = random_f32_vec(k * n, 137);
    let expected = cpu_matmul(&a_host, &b_host, m, n, k);

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut c_dev = stream.alloc_zeros::<f32>(m * n).unwrap();

    kernel_dot_single_tileLauncher::<16, 16, 16>::launch(
        &stream, 1, 1, 1, &a_dev, &b_dev, &mut c_dev, k as i32, // stride_am = K
        n as i32, // stride_bk = N
        n as i32, // stride_cm = N
    )
    .unwrap();

    stream.synchronize().unwrap();
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev).unwrap();
    // Matmul accumulates K products → allow more tolerance
    assert_close(&c_host, &expected, 1e-3, 1e-3);
}

/// 32×32 matmul with K=32.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_dot_32x32x32() {
    let stream = gpu_stream();

    let m = 32usize;
    let n = 32usize;
    let k = 32usize;

    let a_host = random_f32_vec(m * k, 42);
    let b_host = random_f32_vec(k * n, 137);
    let expected = cpu_matmul(&a_host, &b_host, m, n, k);

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut c_dev = stream.alloc_zeros::<f32>(m * n).unwrap();

    kernel_dot_single_tileLauncher::<32, 32, 32>::launch(
        &stream, 1, 1, 1, &a_dev, &b_dev, &mut c_dev, k as i32, n as i32, n as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev).unwrap();
    assert_close(&c_host, &expected, 1e-2, 1e-2);
}

/// Non-square: 16×32 @ 32×16 → 16×16.
#[test]
#[ignore = "requires CUDA GPU"]
fn test_dot_16x16x32_nonsquare() {
    let stream = gpu_stream();

    let m = 16usize;
    let n = 16usize;
    let k = 32usize;

    let a_host = random_f32_vec(m * k, 42);
    let b_host = random_f32_vec(k * n, 137);
    let expected = cpu_matmul(&a_host, &b_host, m, n, k);

    let a_dev = stream.memcpy_stod(&a_host).unwrap();
    let b_dev = stream.memcpy_stod(&b_host).unwrap();
    let mut c_dev = stream.alloc_zeros::<f32>(m * n).unwrap();

    kernel_dot_single_tileLauncher::<16, 16, 32>::launch(
        &stream, 1, 1, 1, &a_dev, &b_dev, &mut c_dev, k as i32, n as i32, n as i32,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev).unwrap();
    assert_close(&c_host, &expected, 1e-2, 1e-2);
}
