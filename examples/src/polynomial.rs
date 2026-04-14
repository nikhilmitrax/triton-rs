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
use triton_dsl_macro::{device_fn, kernel};

use cudarc::driver::CudaContext;

#[macro_use]
#[path = "print_utils.rs"]
mod print_utils;

// ═══════════════════════════════════════════════════════════════════════
// Kernel definition
// ═══════════════════════════════════════════════════════════════════════

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn polynomial<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    y: &mut Tensor<f32>,
    a: f32,
    b: f32,
    k: f32,
    N: i32,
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

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

const ARRAY_SIZE: usize = 1000;
const NUM_BLOCKS: usize = (ARRAY_SIZE + 255) / 256;

/// Polynomial coefficients
const A_COEFF: f32 = 2.0;
const B_COEFF: f32 = 3.0;
const K_COEFF: f32 = 1.0;

fn main() -> anyhow::Result<()> {
    banner!("Triton Polynomial — Auto-Splat Stress Test");
    desc!("y = {}·x² + {}·x + {}", A_COEFF, B_COEFF, K_COEFF);
    desc!("N = {} (BLOCK_SIZE = {})", ARRAY_SIZE, 256);
    println!();

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    step!(1, "Launcher Inspection");
    launcher_info!(
        "polynomialLauncher::<256>",
        polynomialLauncher::<256>::NUM_WARPS,
        polynomialLauncher::<256>::NUM_STAGES,
        polynomialLauncher::<256>::NUM_USER_ARGS
    );

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    step!(2, "Generated MLIR");

    // Verify MLIR contains the expected operations
    let mlir_compiler = triton_backend::ir_compiler::MlirCompiler::new();
    let mlir = mlir_compiler.compile(&polynomialLauncher::<256>::compile());
    assert!(mlir.contains("arith.mulf"), "MLIR should contain mulf");
    assert!(mlir.contains("arith.addf"), "MLIR should contain addf");
    // MLIR natively compiles into f32 operations.
    status_done!("MLIR natively compiled contains mulf, addf");

    step!(3, "Initializing CUDA");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    status_done!("CUDA initialized on device 0");

    // ── Step 4: Prepare host data ────────────────────────────────────
    step!(4, "Preparing data (N = {})", ARRAY_SIZE);

    let x_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| i as f32).collect();
    let y_expected: Vec<f32> = x_host
        .iter()
        .map(|&x| A_COEFF * x * x + B_COEFF * x + K_COEFF)
        .collect();

    status_done!(
        "x[i] = i, y[i] = {:.0}·i² + {:.0}·i + {:.0}",
        A_COEFF,
        B_COEFF,
        K_COEFF
    );

    // ── Step 5: Allocate device memory ───────────────────────────────
    step!(5, "Allocating device memory");
    let x_dev = stream.memcpy_stod(&x_host)?;
    let mut y_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE)?;
    status_done!("All buffers allocated");

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    step!(6, "Launching kernel via PolynomialLauncher");
    grid!(NUM_BLOCKS as u32, 1, 1);

    let n_param = ARRAY_SIZE as i32;

    polynomialLauncher::<256>::launch(
        &stream,
        NUM_BLOCKS as u32,
        1,
        1,
        &x_dev,
        &mut y_dev,
        A_COEFF,
        B_COEFF,
        K_COEFF,
        n_param,
    )?;

    stream.synchronize()?;
    status_done!("Kernel executed");

    // ── Step 7: Validate results ─────────────────────────────────────
    step!(7, "Validating results");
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

    if errors == 0 {
        success_box!(ARRAY_SIZE, max_err);
    } else {
        println!();
        error_count!(errors, ARRAY_SIZE, max_err);
        std::process::exit(1);
    }

    // Sample results
    sample_header!("y = {}·x² + {}·x + {}", A_COEFF, B_COEFF, K_COEFF);
    for &idx in &[0, 1, 10, 100, 999] {
        sample!(
            "y[{}] = {:.1} (expected {:.1})",
            idx,
            y_host[idx],
            y_expected[idx]
        );
    }

    Ok(())
}
