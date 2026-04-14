//! # Triton Softmax — Row-wise Fused Softmax Kernel
//!
//! Computes `softmax(x)` row-wise on a 2D matrix, verifying that the DSL
//! correctly emits:
//! - `math.exp` for `triton::exp`
//! - `tt.reduce` (max + sum) for `triton::max` / `triton::sum`
//! - `arith.select` for `triton::where_`
//! - Masked load/store for partial blocks
//!
//! ## Algorithm
//!
//! For each row:
//! 1. Load the row with masking (pad with -10000.0)
//! 2. Find `row_max` for numerical stability
//! 3. Compute `exp(x - row_max)`
//! 4. Sum the exponentials
//! 5. Divide to get softmax probabilities
//!
//! ## Validation Strategy
//!
//! Generates a random-ish matrix, computes softmax on CPU, then
//! compares GPU results element-wise with a relative tolerance.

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
pub fn softmax<const BLOCK_SIZE: i32>(
    input: &Tensor<f32>,
    output: &mut Tensor<f32>,
    row_stride: i32,
    n_cols: i32,
) {
    // 1 block = 1 row of the matrix
    let row_idx = triton::program_id(0);

    // Setup pointers for this specific row
    let row_start_ptr = input + (row_idx * row_stride);
    let col_offsets = triton::arange(0, BLOCK_SIZE);
    let mask = col_offsets < n_cols;

    // Load the row (padded with -infinity so they don't affect the max)
    let row_ptrs = row_start_ptr + col_offsets;
    let raw_vals = triton::load_masked(row_ptrs, mask);
    let safe_vals = triton::where_(mask, raw_vals, -10000.0);

    // 1. Reduce: Find the max for numerical stability
    let row_max = triton::max(&safe_vals, 0);

    // 2. Element-wise: Subtract max and exponentiate
    // (row_max is automatically splatted by our DSL!)
    let shifted = safe_vals - row_max;

    // exp(-10000.0) is effectively 0, so padded values won't affect the sum
    let numerator = triton::exp(shifted);

    // 3. Reduce: Sum the exponentials
    let denominator = triton::sum(&numerator, 0);

    // 4. Element-wise: Divide and store
    // (denominator is automatically splatted!)
    let softmax_res = numerator / denominator;

    let out_row_start = output + (row_idx * row_stride);
    triton::store_masked(out_row_start + col_offsets, softmax_res, mask);
}

// ═══════════════════════════════════════════════════════════════════════
// CPU reference softmax
// ═══════════════════════════════════════════════════════════════════════

fn cpu_softmax(matrix: &[f32], n_rows: usize, n_cols: usize) -> Vec<f32> {
    let mut result = vec![0.0f32; n_rows * n_cols];
    for r in 0..n_rows {
        let row = &matrix[r * n_cols..(r + 1) * n_cols];
        let row_max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&v| (v - row_max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for c in 0..n_cols {
            result[r * n_cols + c] = exps[c] / sum;
        }
    }
    result
}

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

/// Number of rows in the matrix.
const N_ROWS: usize = 128;

/// Number of columns — intentionally not a multiple of BLOCK_SIZE.
const NUM_COLS: usize = 200;

/// Row stride (columns per row in memory, padded to BLOCK_SIZE for alignment).
const ROW_STRIDE: usize = NUM_COLS;

fn main() -> anyhow::Result<()> {
    banner!("Triton Softmax — Row-wise Fused Softmax");
    desc!("Matrix:     {} × {}", N_ROWS, NUM_COLS);
    desc!("BLOCK_SIZE: {}", 256);
    desc!("Grid:       ({}, 1, 1) — one block per row", N_ROWS);
    println!();

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    step!(1, "Launcher Inspection");
    launcher_info!(
        "softmaxLauncher::<256>",
        softmaxLauncher::<256>::NUM_WARPS,
        softmaxLauncher::<256>::NUM_STAGES,
        softmaxLauncher::<256>::NUM_USER_ARGS
    );

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    step!(2, "Generated MLIR");

    // Verify MLIR contains the expected ops
    let mlir_compiler = triton_backend::ir_compiler::MlirCompiler::new();
    let mlir = mlir_compiler.compile(&softmaxLauncher::<256>::compile());
    assert!(mlir.contains("math.exp"), "MLIR should contain math.exp");
    assert!(mlir.contains("tt.reduce"), "MLIR should contain tt.reduce");
    assert!(
        mlir.contains("arith.select"),
        "MLIR should contain arith.select"
    );
    status_done!("MLIR natively compiled contains math.exp, tt.reduce, arith.select");

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    step!(3, "Initializing CUDA");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    status_done!("CUDA initialized on device 0");

    // ── Step 4: Prepare host data ────────────────────────────────────
    step!(4, "Preparing data ({} × {})", N_ROWS, NUM_COLS);

    // Deterministic "random" matrix: sin-based values for reproducibility
    let input_host: Vec<f32> = (0..N_ROWS * NUM_COLS)
        .map(|i| {
            let r = (i / NUM_COLS) as f32;
            let c = (i % NUM_COLS) as f32;
            (r * 0.1 + c * 0.03).sin() * 2.0
        })
        .collect();

    let expected = cpu_softmax(&input_host, N_ROWS, NUM_COLS);

    status!("Input matrix generated (sin-based deterministic values)");
    status_done!("CPU reference softmax computed");

    // ── Step 5: Allocate device memory ───────────────────────────────
    step!(5, "Allocating device memory");
    let input_dev = stream.memcpy_stod(&input_host)?;
    let mut output_dev = stream.alloc_zeros::<f32>(N_ROWS * NUM_COLS)?;
    status_done!("Input and output buffers allocated");

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    step!(6, "Launching kernel via SoftmaxLauncher");
    grid!(N_ROWS as u32, 1, 1);

    softmaxLauncher::<256>::launch(
        &stream,
        N_ROWS as u32,
        1,
        1,
        &input_dev,
        &mut output_dev,
        ROW_STRIDE as i32,
        NUM_COLS as i32,
    )?;

    stream.synchronize()?;
    status_done!("Kernel executed");

    // ── Step 7: Validate results ─────────────────────────────────────
    step!(7, "Validating results");
    let output_host: Vec<f32> = stream.memcpy_dtov(&output_dev)?;

    let mut max_err: f32 = 0.0;
    let mut errors = 0;
    for i in 0..N_ROWS * NUM_COLS {
        let err = (output_host[i] - expected[i]).abs();
        let tol = 1e-4 * expected[i].abs().max(1e-6);
        max_err = max_err.max(err);
        if err > tol {
            if errors < 5 {
                let r = i / NUM_COLS;
                let c = i % NUM_COLS;
                eprintln!(
                    "  MISMATCH at [{},{}]: expected {:.6}, got {:.6} (err={:.2e})",
                    r, c, expected[i], output_host[i], err
                );
            }
            errors += 1;
        }
    }

    // Verify each row sums to ~1.0
    let mut row_sum_errors = 0;
    for r in 0..N_ROWS {
        let row_sum: f32 = (0..NUM_COLS).map(|c| output_host[r * NUM_COLS + c]).sum();
        if (row_sum - 1.0).abs() > 1e-3 {
            if row_sum_errors < 3 {
                eprintln!(
                    "  ROW SUM ERROR: row {} sums to {:.6} (expected 1.0)",
                    r, row_sum
                );
            }
            row_sum_errors += 1;
        }
    }

    if errors == 0 && row_sum_errors == 0 {
        success_box!(
            N_ROWS * NUM_COLS,
            max_err,
            format!("ALL {} ROWS SUM TO ~1.0", N_ROWS),
        );
    } else {
        println!();
        if errors > 0 {
            error_count!(errors, N_ROWS * NUM_COLS, max_err);
        }
        if row_sum_errors > 0 {
            error_msg!("{} / {} rows had bad sums", row_sum_errors, N_ROWS);
        }
        std::process::exit(1);
    }

    // Sample results
    sample_header!("first row, first 5 cols");
    for c in 0..5usize {
        sample!(
            "softmax[0,{}] = {:.6} (expected {:.6})",
            c,
            output_host[c],
            expected[c]
        );
    }
    println!();
    println!("Row sum check (first 3 rows):");
    for r in 0..3 {
        let row_sum: f32 = (0..NUM_COLS).map(|c| output_host[r * NUM_COLS + c]).sum();
        sample!("row {} sum = {:.6}", r, row_sum);
    }

    Ok(())
}
