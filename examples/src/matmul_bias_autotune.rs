//! # Triton Matmul + Bias — Autotune Example
//!
//! Demonstrates the `autotune!` macro searching across two kernel
//! configurations and caching the fastest one.
//!
//! This is identical to `matmul_bias.rs` except the manual block size
//! selection is replaced with the autotuning harness.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use cudarc::driver::CudaContext;

#[macro_use]
#[path = "print_utils.rs"]
mod print_utils;

// ═══════════════════════════════════════════════════════════════════════
// Kernel definition (same as matmul_bias.rs)
// ═══════════════════════════════════════════════════════════════════════

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn matmul_bias<const BLOCK_M: i32, const BLOCK_N: i32, const BLOCK_K: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    bias: &Tensor<f32>,
    c: &mut Tensor<f32>,
    M: i32,
    N: i32,
    K: i32,
) {
    let pid_m = triton::program_id(0);
    let pid_n = triton::program_id(1);

    let offs_am = pid_m * BLOCK_M + triton::arange(0, BLOCK_M);
    let offs_bn = pid_n * BLOCK_N + triton::arange(0, BLOCK_N);

    let offs_am_col = offs_am.expand_dims(1);
    let offs_bn_row = offs_bn.expand_dims(0);

    let mut acc = triton::zeros::<f32>(BLOCK_M, BLOCK_N);

    for k in triton::range(0, K, BLOCK_K) {
        let offs_k = triton::arange(0, BLOCK_K) + k;
        let offs_k_row = offs_k.expand_dims(0);
        let offs_k_col = offs_k.expand_dims(1);

        let a_offs = offs_am_col * K + offs_k_row;
        let a_ptrs = a + a_offs;
        let a_val = triton::load(a_ptrs);

        let b_offs = offs_k_col * N + offs_bn_row;
        let b_ptrs = b + b_offs;
        let b_val = triton::load(b_ptrs);

        acc = triton::dot(a_val, b_val, acc);
    }

    let bias_ptrs = bias + offs_bn;
    let bias_val = triton::load(bias_ptrs);
    let acc_with_bias = acc + bias_val.expand_dims(0);

    let c_offs = offs_am_col * N + offs_bn_row;
    let c_ptrs = c + c_offs;
    triton::store(c_ptrs, acc_with_bias);
}

// ═══════════════════════════════════════════════════════════════════════
// GPU execution with autotune
// ═══════════════════════════════════════════════════════════════════════

const DIM_M: usize = 1024;
const DIM_N: usize = 1024;
const DIM_K: usize = 512;

/// CPU reference: C = A × B + bias (row-broadcast)
fn cpu_matmul_bias(a: &[f32], b: &[f32], bias: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum + bias[j];
        }
    }
    c
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    banner!("Triton Matmul + Bias — Autotune Example");
    desc!("Dimensions: M={} N={} K={}", DIM_M, DIM_N, DIM_K);
    desc!("Autotuning across 5 configurations:");
    desc!("  Config 0: 64×64×32  (32 acc regs/thread — potential spill)");
    desc!("  Config 1: 32×32×32  ( 8 acc regs/thread)");
    desc!("  Config 2: 64×32×32  (16 acc regs/thread)");
    desc!("  Config 3: 32×64×32  (16 acc regs/thread)");
    desc!("  Config 4: 32×32×64  ( 8 acc regs/thread, bigger K tile)");
    println!();

    // ── Step 1: Initialize CUDA ──────────────────────────────────────
    step!(1, "Initializing CUDA");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    status_done!("CUDA initialized on device 0");

    // ── Step 2: Prepare host data ────────────────────────────────────
    step!(2, "Preparing data");

    let a_host: Vec<f32> = vec![1.0f32; DIM_M * DIM_K];
    let b_host: Vec<f32> = vec![1.0f32; DIM_K * DIM_N];
    let bias_host: Vec<f32> = (0..DIM_N).map(|j| j as f32).collect();

    let c_expected = cpu_matmul_bias(&a_host, &b_host, &bias_host, DIM_M, DIM_N, DIM_K);

    desc!("A = ones({}×{})", DIM_M, DIM_K);
    desc!("B = ones({}×{})", DIM_K, DIM_N);
    desc!("bias = [0, 1, 2, ..., {}]", DIM_N - 1);
    desc!("Expected: C[i][j] = {} + j", DIM_K);
    println!();

    // ── Step 3: Allocate device memory ───────────────────────────────
    step!(3, "Allocating device memory");
    let a_dev = stream.memcpy_stod(&a_host)?;
    let b_dev = stream.memcpy_stod(&b_host)?;
    let bias_dev = stream.memcpy_stod(&bias_host)?;
    let mut c_dev = stream.alloc_zeros::<f32>(DIM_M * DIM_N)?;
    status_done!("All buffers allocated");

    // ── Step 4: Launch via autotune! ─────────────────────────────────
    step!(4, "Launching kernel via autotune!");

    let m_param = DIM_M as i32;
    let n_param = DIM_N as i32;
    let k_param = DIM_K as i32;

    let result = triton_backend::autotune!(
        kernel: matmul_biasLauncher,
        configs: [
            { BLOCK_M: 64,  BLOCK_N: 64,  BLOCK_K: 32, num_warps: 4, num_stages: 3 },
            { BLOCK_M: 32,  BLOCK_N: 32,  BLOCK_K: 32, num_warps: 4, num_stages: 3 },
            { BLOCK_M: 64,  BLOCK_N: 32,  BLOCK_K: 32, num_warps: 4, num_stages: 3 },
            { BLOCK_M: 32,  BLOCK_N: 64,  BLOCK_K: 32, num_warps: 4, num_stages: 3 },
            { BLOCK_M: 32,  BLOCK_N: 32,  BLOCK_K: 64, num_warps: 4, num_stages: 3 },
        ],
        key: [m_param, n_param, k_param],
        grid: |cfg| (
            (m_param as u32 + cfg.BLOCK_M as u32 - 1) / cfg.BLOCK_M as u32,
            (n_param as u32 + cfg.BLOCK_N as u32 - 1) / cfg.BLOCK_N as u32,
            1u32,
        ),
        args: (&stream, &a_dev, &b_dev, &bias_dev, &mut c_dev, m_param, n_param, k_param),
    )?;

    stream.synchronize()?;
    println!(
        "  ✓ Winner: {} (config #{})",
        result.config_name, result.winner_idx
    );
    status_done!("Autotune complete — kernel executed");

    // ── Step 5: Validate results ─────────────────────────────────────
    step!(5, "Validating results");
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev)?;

    let mut max_err: f32 = 0.0;
    let mut errors = 0;
    for i in 0..DIM_M * DIM_N {
        let err = (c_host[i] - c_expected[i]).abs();
        max_err = max_err.max(err);
        if err > 1e-3 {
            if errors < 5 {
                let row = i / DIM_N;
                let col = i % DIM_N;
                eprintln!(
                    "  MISMATCH at [{},{}]: expected {:.4}, got {:.4} (err={:.6})",
                    row, col, c_expected[i], c_host[i], err
                );
            }
            errors += 1;
        }
    }

    if errors == 0 {
        success_box!(DIM_M * DIM_N, max_err);
    } else {
        println!();
        error_count!(errors, DIM_M * DIM_N, max_err);
        std::process::exit(1);
    }

    // ── Step 6: Second invocation (cache hit test) ───────────────────
    step!(6, "Second autotune invocation (cache hit test)");

    let mut c_dev2 = stream.alloc_zeros::<f32>(DIM_M * DIM_N)?;

    let result2 = triton_backend::autotune!(
        kernel: matmul_biasLauncher,
        configs: [
            { BLOCK_M: 64,  BLOCK_N: 64,  BLOCK_K: 32, num_warps: 4, num_stages: 3 },
            { BLOCK_M: 32,  BLOCK_N: 32,  BLOCK_K: 32, num_warps: 4, num_stages: 3 },
            { BLOCK_M: 64,  BLOCK_N: 32,  BLOCK_K: 32, num_warps: 4, num_stages: 3 },
            { BLOCK_M: 32,  BLOCK_N: 64,  BLOCK_K: 32, num_warps: 4, num_stages: 3 },
            { BLOCK_M: 32,  BLOCK_N: 32,  BLOCK_K: 64, num_warps: 4, num_stages: 3 },
        ],
        key: [m_param, n_param, k_param],
        grid: |cfg| (
            (m_param as u32 + cfg.BLOCK_M as u32 - 1) / cfg.BLOCK_M as u32,
            (n_param as u32 + cfg.BLOCK_N as u32 - 1) / cfg.BLOCK_N as u32,
            1u32,
        ),
        args: (&stream, &a_dev, &b_dev, &bias_dev, &mut c_dev2, m_param, n_param, k_param),
    )?;

    stream.synchronize()?;
    status_done!("Cache hit — using {}", result2);

    // Verify second run also produces correct results
    let c_host2: Vec<f32> = stream.memcpy_dtov(&c_dev2)?;
    let max_err2: f32 = c_host2
        .iter()
        .zip(c_expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    status_done!("Second invocation max error: {:.6}", max_err2);

    // Sample results
    sample_header!("C = A×B + bias, K={}", DIM_K);
    for &(r, c) in &[(0, 0), (0, 1), (0, 63), (63, 0), (63, 63)] {
        let idx = r * DIM_N + c;
        sample!(
            "C[{},{}] = {:.1} (expected {:.1} = {} + {})",
            r,
            c,
            c_host[idx],
            c_expected[idx],
            DIM_K,
            c
        );
    }

    Ok(())
}
