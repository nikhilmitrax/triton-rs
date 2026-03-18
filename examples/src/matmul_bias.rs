//! # Triton Matmul + Bias — Broadcasting Stress Test
//!
//! This example stress-tests the DSL's:
//! - **scf.for loops** with iter_args for the accumulator
//! - **tt.dot** for matrix multiplication
//! - **expand_dims()** for rank expansion
//! - **Auto-broadcasting** (`[1, BLOCK_N]` + `[BLOCK_M, BLOCK_N]` → `tt.broadcast`)
//! - **Auto-launcher** — generated `MatmulBiasLauncher` struct
//!
//! ## Validation Strategy
//!
//! Initialize A and B with ones, bias with sequential numbers `[0, 1, 2, ...]`.
//! Expected result: every element `C[i][j] = K + bias[j]` (since A=1, B=1, dot=K).

use triton_core::{Tensor, triton};
use triton_dsl_macro::triton_module;

use cudarc::driver::CudaContext;

// ═══════════════════════════════════════════════════════════════════════
// Kernel definition
// ═══════════════════════════════════════════════════════════════════════

triton_module! {
    #[kernel(BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32)]
    #[allow(non_snake_case, unused_variables, dead_code)]
    fn matmul_bias(
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        bias: &Tensor<f32>,
        c: &mut Tensor<f32>,
        M: i32, N: i32, K: i32
    ) {
        let pid_m = triton::program_id(0);
        let pid_n = triton::program_id(1);

        let offs_am = pid_m * BLOCK_M + triton::arange(0, BLOCK_M);
        let offs_bn = pid_n * BLOCK_N + triton::arange(0, BLOCK_N);

        let offs_am_col = offs_am.expand_dims(1);   // tensor<64x1xi32>
        let offs_bn_row = offs_bn.expand_dims(0);   // tensor<1x64xi32>

        let mut acc = triton::zeros::<f32>(BLOCK_M, BLOCK_N);  // tensor<64x64xf32>

        for k in triton::range(0, K, BLOCK_K) {
            let offs_k = triton::arange(0, BLOCK_K) + k;
            let offs_k_row = offs_k.expand_dims(0);  // tensor<1x32xi32>
            let offs_k_col = offs_k.expand_dims(1);  // tensor<32x1xi32>

            let a_offs = offs_am_col * K + offs_k_row;
            let a_ptrs = a + a_offs;
            let a_val = triton::load(a_ptrs);

            let b_offs = offs_k_col * N + offs_bn_row;
            let b_ptrs = b + b_offs;
            let b_val = triton::load(b_ptrs);

            acc = triton::dot(a_val, b_val, acc);
        }

        // STRESS TEST: Load 1D bias [BLOCK_N], expand to [1, BLOCK_N],
        // and let the DSL auto-broadcast against [BLOCK_M, BLOCK_N] accumulator.
        let bias_ptrs = bias + offs_bn;
        let bias_val = triton::load(bias_ptrs);
        let acc_with_bias = acc + bias_val.expand_dims(0);

        let c_offs = offs_am_col * N + offs_bn_row;
        let c_ptrs = c + c_offs;
        triton::store(c_ptrs, acc_with_bias);
    }
}

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

const DIM_M: usize = 64;
const DIM_N: usize = 64;
const DIM_K: usize = 32;

/// CPU reference: C = A × B + bias (row-broadcast)
fn cpu_matmul_bias(
    a: &[f32], b: &[f32], bias: &[f32],
    m: usize, n: usize, k: usize,
) -> Vec<f32> {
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
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║  Triton Matmul + Bias — Broadcasting Stress Test    ║");
    println!("╚══════════════════════════════════════════════════════╝");
    println!();
    println!("  Dimensions: M={} N={} K={}", DIM_M, DIM_N, DIM_K);
    println!("  C[i][j] = dot(A[i,:], B[:,j]) + bias[j]");
    println!("  With A=1, B=1: C[i][j] = K + bias[j] = {} + j", DIM_K);
    println!();

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    println!("── Step 1: Launcher Inspection ──────────────────────────");
    println!("  Struct:        MatmulBiasLauncher");
    println!("  NUM_WARPS:     {}", MatmulBiasLauncher::NUM_WARPS);
    println!("  NUM_STAGES:    {}", MatmulBiasLauncher::NUM_STAGES);
    println!("  NUM_USER_ARGS: {}", MatmulBiasLauncher::NUM_USER_ARGS);
    println!();

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    println!("── Step 2: Generated MLIR ──────────────────────────────");
    println!("{}", MatmulBiasLauncher::MLIR);

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    println!("── Step 3: Initializing CUDA ────────────────────────────");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    println!("  ✓ CUDA initialized on device 0");
    println!();

    // ── Step 4: Prepare host data ────────────────────────────────────
    println!("── Step 4: Preparing data ─────────────────────────────────");

    // A = all ones [M × K]
    let a_host: Vec<f32> = vec![1.0f32; DIM_M * DIM_K];
    // B = all ones [K × N]
    let b_host: Vec<f32> = vec![1.0f32; DIM_K * DIM_N];
    // bias = [0, 1, 2, ..., N-1]
    let bias_host: Vec<f32> = (0..DIM_N).map(|j| j as f32).collect();

    let c_expected = cpu_matmul_bias(&a_host, &b_host, &bias_host, DIM_M, DIM_N, DIM_K);

    println!("  A = ones({}×{})", DIM_M, DIM_K);
    println!("  B = ones({}×{})", DIM_K, DIM_N);
    println!("  bias = [0, 1, 2, ..., {}]", DIM_N - 1);
    println!("  Expected: C[i][j] = {} + j", DIM_K);
    println!();

    // ── Step 5: Allocate device memory ───────────────────────────────
    println!("── Step 5: Allocating device memory ───────────────────────");
    let a_dev = stream.memcpy_stod(&a_host)?;
    let b_dev = stream.memcpy_stod(&b_host)?;
    let bias_dev = stream.memcpy_stod(&bias_host)?;
    let mut c_dev = stream.alloc_zeros::<f32>(DIM_M * DIM_N)?;
    println!("  ✓ All buffers allocated");
    println!();

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    let grid_m = (DIM_M as u32 + 63) / 64;
    let grid_n = (DIM_N as u32 + 63) / 64;

    println!("── Step 6: Launching kernel via MatmulBiasLauncher ──────");
    println!("  grid=({}, {}, 1)", grid_m, grid_n);

    let m_param = DIM_M as i32;
    let n_param = DIM_N as i32;
    let k_param = DIM_K as i32;

    MatmulBiasLauncher::launch(
        &stream,
        grid_m, grid_n, 1,
        &a_dev, &b_dev, &bias_dev, &mut c_dev,
        m_param, n_param, k_param,
    )?;

    stream.synchronize()?;
    println!("  ✓ Kernel executed");
    println!();

    // ── Step 7: Validate results ─────────────────────────────────────
    println!("── Step 7: Validating results ─────────────────────────────");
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

    println!();
    if errors == 0 {
        println!("╔══════════════════════════════════════════════════════╗");
        println!("║  ✅ ALL {} ELEMENTS CORRECT                    ║", DIM_M * DIM_N);
        println!("║     Max absolute error: {:.2e}                      ║", max_err);
        println!("╚══════════════════════════════════════════════════════╝");
    } else {
        println!("  ❌ {} / {} elements had mismatches (max err={:.6})",
            errors, DIM_M * DIM_N, max_err);
        std::process::exit(1);
    }

    // Sample results: show a few elements to verify bias pattern
    println!();
    println!("Sample results (C = A×B + bias, K={}):", DIM_K);
    for &(r, c) in &[(0, 0), (0, 1), (0, 63), (63, 0), (63, 63)] {
        let idx = r * DIM_N + c;
        println!("  C[{},{}] = {:.1} (expected {:.1} = {} + {})",
            r, c, c_host[idx], c_expected[idx], DIM_K, c);
    }

    Ok(())
}
