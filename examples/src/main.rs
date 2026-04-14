//! # Triton Matmul Example
//!
//! End-to-end demonstration:
//! 1. Write a matmul kernel in the Triton DSL via `#[kernel]`
//! 2. Compile the generated MLIR → PTX via the Triton compiler
//! 3. Launch the kernel on GPU via the auto-generated `MatmulLauncher`
//! 4. Validate results against a CPU reference implementation

use triton_core::{Tensor, triton};
use triton_dsl_macro::{device_fn, kernel};

use cudarc::driver::CudaContext;

#[macro_use]
#[path = "print_utils.rs"]
mod print_utils;

// ═══════════════════════════════════════════════════════════════════════
// Matmul kernel definition
// ═══════════════════════════════════════════════════════════════════════

#[allow(non_snake_case, unused_variables, unused_attributes)]
#[kernel]
pub fn matmul<const BLOCK_M: i32, const BLOCK_N: i32, const BLOCK_K: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    c: &mut Tensor<f32>,
    M: i32,
    N: i32,
    K: i32,
) {
    // ── Block tile indices ───────────────────────────────────────
    let pid_m = triton::program_id(0);
    let pid_n = triton::program_id(1);

    // ── Row/column offsets for this block ────────────────────────
    // offs_m = pid_m * 64 + arange(0, 64)    →  tensor<64xi32>
    // Auto-splat handles (i32 * i32) + tensor<64xi32>
    let offs_m = pid_m * BLOCK_M + triton::arange(0, BLOCK_M);
    let offs_n = pid_n * BLOCK_N + triton::arange(0, BLOCK_N);

    // ── Expand to 2D for broadcasting ────────────────────────────
    let offs_m_col = offs_m.expand_dims(1); // tensor<64x1xi32>
    let offs_n_row = offs_n.expand_dims(0); // tensor<1x64xi32>

    // ── Zero accumulator ─────────────────────────────────────────
    let mut acc = triton::zeros(BLOCK_M, BLOCK_N); // tensor<64x64xf32>

    // ── Main K-dimension reduction loop ──────────────────────────
    for k in triton::range(0, K, BLOCK_K) {
        // Current K-offsets: arange(0, BLOCK_K) + k
        let offs_k = triton::arange(0, BLOCK_K) + k;
        let offs_k_row = offs_k.expand_dims(0); // tensor<1x32xi32>
        let offs_k_col = offs_k.expand_dims(1); // tensor<32x1xi32>

        // ── A tile pointers [64×32] ──────────────────────────────
        // a_offs = offs_m_col * K + offs_k_row
        //   → broadcast: tensor<64x1> * splat(K) + tensor<1x32> → tensor<64x32>
        let a_offs = offs_m_col * K + offs_k_row;
        let a_ptrs = a + a_offs; // splat ptr → tensor<64x32x!tt.ptr<f32>>
        let a_tile = triton::load(a_ptrs); // → tensor<64x32xf32>

        // ── B tile pointers [32×64] ──────────────────────────────
        // b_offs = offs_k_col * N + offs_n_row
        let b_offs = offs_k_col * N + offs_n_row;
        let b_ptrs = b + b_offs;
        let b_tile = triton::load(b_ptrs); // → tensor<32x64xf32>

        // ── Dot product accumulate ───────────────────────────────
        acc = triton::dot(a_tile, b_tile, acc);
    }

    // ── Store result tile [64×64] ────────────────────────────────
    let c_offs = offs_m_col * N + offs_n_row;
    let c_ptrs = c + c_offs;
    triton::store(c_ptrs, acc);
}

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

const DIM_M: usize = 64;
const DIM_N: usize = 64;
const DIM_K: usize = 32;

/// CPU reference matmul: C = A × B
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

fn main() -> anyhow::Result<()> {
    banner!("Triton Matmul — GPU Kernel Execution Demo");

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    step!(1, "Launcher Inspection");
    launcher_info!(
        "matmulLauncher::<64, 64, 32>",
        matmulLauncher::<64, 64, 32>::NUM_WARPS,
        matmulLauncher::<64, 64, 32>::NUM_STAGES,
        matmulLauncher::<64, 64, 32>::NUM_USER_ARGS
    );

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    step!(2, "Generated PTX (Native JIT)");
    let output_ptx = matmulLauncher::<64, 64, 32>::compile_ptx()
        .expect("Failed to natively generate MLIR and compile PTX");
    status_done!("Dynamic PTX mapped string size: {} bytes", output_ptx.len());

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    step!(3, "Initializing CUDA");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    status_done!("CUDA initialized on device 0");

    // ── Step 4: Prepare host data ────────────────────────────────────
    step!(
        4,
        "Preparing data ({}×{} × {}×{})",
        DIM_M,
        DIM_K,
        DIM_K,
        DIM_N
    );
    let a_host: Vec<f32> = (0..DIM_M * DIM_K).map(|i| (i as f32) * 0.01).collect();
    let b_host: Vec<f32> = (0..DIM_K * DIM_N).map(|i| (i as f32) * 0.01).collect();
    let c_expected = cpu_matmul(&a_host, &b_host, DIM_M, DIM_N, DIM_K);
    status_done!("CPU reference computed");

    // ── Step 5: Allocate device memory ───────────────────────────────
    step!(5, "Allocating device memory");
    let a_dev = stream.memcpy_stod(&a_host)?;
    let b_dev = stream.memcpy_stod(&b_host)?;
    let mut c_dev = stream.alloc_zeros::<f32>(DIM_M * DIM_N)?;
    status_done!("All buffers allocated");

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    let grid_m = (DIM_M as u32 + 63) / 64;
    let grid_n = (DIM_N as u32 + 63) / 64;

    step!(6, "Launching kernel via MatmulLauncher");
    grid!(grid_m, grid_n, 1);

    let m_param = DIM_M as i32;
    let n_param = DIM_N as i32;
    let k_param = DIM_K as i32;

    matmulLauncher::<64, 64, 32>::launch(
        &stream, grid_m, grid_n, 1, &a_dev, &b_dev, &mut c_dev, m_param, n_param, k_param,
    )?;

    stream.synchronize()?;
    status_done!("Kernel executed");

    // ── Step 7: Validate results ─────────────────────────────────────
    step!(7, "Validating results");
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

    // Sample results
    sample_header!("C = A × B");
    for &(r, c) in &[
        (0, 0),
        (0, 1),
        (DIM_M / 2, DIM_N / 2),
        (DIM_M - 1, DIM_N - 1),
    ] {
        let idx = r * DIM_N + c;
        sample!(
            "C[{},{}] = {:.4} (expected {:.4})",
            r,
            c,
            c_host[idx],
            c_expected[idx]
        );
    }

    Ok(())
}
