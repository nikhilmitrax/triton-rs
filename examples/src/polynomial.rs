//! # Triton Polynomial — Auto-Splat Stress Test
//!
//! Computes y = ax² + bx + k, verifying that the DSL correctly:
//! - **Auto-splats** scalar function arguments (`a`, `b`, `k`) to match
//!   tensor operands via `tt.splat`
//! - **Handles mixed arithmetic** (tensor * scalar, tensor + scalar)
//! - **Preserves order of operations** across multiple terms
//! - **Auto-launcher** — generated `PolynomialLauncher` struct
//!
//! ## Validation Strategy
//!
//! Use fixed coefficients (a=2.0, b=3.0, k=1.0) and x = [0, 1, 2, ..., N-1].
//! Expected: y[i] = 2·i² + 3·i + 1.

use triton_core::{Tensor, triton};
use triton_dsl_macro::triton_module;

use cudarc::driver::CudaContext;

// ═══════════════════════════════════════════════════════════════════════
// Kernel definition
// ═══════════════════════════════════════════════════════════════════════

triton_module! {
    #[kernel(BLOCK_SIZE = 256)]
    #[allow(non_snake_case, unused_variables, dead_code)]
    fn polynomial(
        x: &Tensor<f32>,
        y: &mut Tensor<f32>,
        a: f32, b: f32, k: f32,
        N: i32
    ) {
        let pid = triton::program_id(0);
        let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
        let mask = offsets < N;

        let x_val = triton::load_masked(x + offsets, mask);

        // STRESS TEST: Scalar-to-tensor auto-splatting on multiple operations
        let x2 = x_val * x_val;
        let term1 = x2 * a;
        let term2 = x_val * b;
        let res = term1 + term2 + k;

        triton::store_masked(y + offsets, res, mask);
    }
}

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

const ARRAY_SIZE: usize = 1000;
const BLOCK_SIZE: usize = 256;
const NUM_BLOCKS: usize = (ARRAY_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;

/// Polynomial coefficients
const A_COEFF: f32 = 2.0;
const B_COEFF: f32 = 3.0;
const K_COEFF: f32 = 1.0;

fn main() -> anyhow::Result<()> {
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║  Triton Polynomial — Auto-Splat Stress Test         ║");
    println!("╚══════════════════════════════════════════════════════╝");
    println!();
    println!("  y = {}·x² + {}·x + {}", A_COEFF, B_COEFF, K_COEFF);
    println!("  N = {} (BLOCK_SIZE = {})", ARRAY_SIZE, BLOCK_SIZE);
    println!();

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    println!("── Step 1: Launcher Inspection ──────────────────────────");
    println!("  Struct:        PolynomialLauncher");
    println!("  NUM_WARPS:     {}", PolynomialLauncher::NUM_WARPS);
    println!("  NUM_STAGES:    {}", PolynomialLauncher::NUM_STAGES);
    println!("  NUM_USER_ARGS: {}", PolynomialLauncher::NUM_USER_ARGS);
    println!();

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    println!("── Step 2: Generated MLIR ──────────────────────────────");
    println!("{}", PolynomialLauncher::MLIR);

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    println!("── Step 3: Initializing CUDA ────────────────────────────");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    println!("  ✓ CUDA initialized on device 0");
    println!();

    // ── Step 4: Prepare host data ────────────────────────────────────
    println!("── Step 4: Preparing data (N = {}) ───────────────────────", ARRAY_SIZE);

    let x_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| i as f32).collect();
    let y_expected: Vec<f32> = x_host
        .iter()
        .map(|&x| A_COEFF * x * x + B_COEFF * x + K_COEFF)
        .collect();

    println!("  ✓ x[i] = i, y[i] = {:.0}·i² + {:.0}·i + {:.0}", A_COEFF, B_COEFF, K_COEFF);
    println!();

    // ── Step 5: Allocate device memory ───────────────────────────────
    println!("── Step 5: Allocating device memory ───────────────────────");
    let x_dev = stream.memcpy_stod(&x_host)?;
    let mut y_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE)?;
    println!("  ✓ All buffers allocated");
    println!();

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    println!("── Step 6: Launching kernel via PolynomialLauncher ──────");
    println!("  grid=({}, 1, 1)", NUM_BLOCKS);

    let n_param = ARRAY_SIZE as i32;

    PolynomialLauncher::launch(
        &stream,
        NUM_BLOCKS as u32, 1, 1,
        &x_dev, &mut y_dev, A_COEFF, B_COEFF, K_COEFF, n_param,
    )?;

    stream.synchronize()?;
    println!("  ✓ Kernel executed");
    println!();

    // ── Step 7: Validate results ─────────────────────────────────────
    println!("── Step 7: Validating results ─────────────────────────────");
    let y_host: Vec<f32> = stream.memcpy_dtov(&y_dev)?;

    let mut max_err: f32 = 0.0;
    let mut errors = 0;
    for i in 0..ARRAY_SIZE {
        let err = (y_host[i] - y_expected[i]).abs();
        // Use relative tolerance for larger values
        let tol = 1e-3 * y_expected[i].abs().max(1.0);
        max_err = max_err.max(err);
        if err > tol {
            if errors < 5 {
                eprintln!(
                    "  MISMATCH at [{}]: expected {:.4}, got {:.4} (err={:.6})",
                    i, y_expected[i], y_host[i], err
                );
            }
            errors += 1;
        }
    }

    println!();
    if errors == 0 {
        println!("╔══════════════════════════════════════════════════════╗");
        println!("║  ✅ ALL {} ELEMENTS CORRECT                      ║", ARRAY_SIZE);
        println!("║     Max absolute error: {:.2e}                      ║", max_err);
        println!("╚══════════════════════════════════════════════════════╝");
    } else {
        println!("  ❌ {} / {} elements had mismatches (max err={:.6})",
            errors, ARRAY_SIZE, max_err);
        std::process::exit(1);
    }

    // Sample results
    println!();
    println!("Sample results (y = {}·x² + {}·x + {}):", A_COEFF, B_COEFF, K_COEFF);
    for &idx in &[0, 1, 10, 100, 999] {
        println!("  y[{}] = {:.1} (expected {:.1})", idx, y_host[idx], y_expected[idx]);
    }

    Ok(())
}
