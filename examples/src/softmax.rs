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
use triton_dsl_macro::triton_module;

use cudarc::driver::CudaContext;

// ═══════════════════════════════════════════════════════════════════════
// Kernel definition
// ═══════════════════════════════════════════════════════════════════════

triton_module! {
    #[kernel(BLOCK_SIZE = 256)]
    #[allow(non_snake_case, unused_variables, dead_code)]
    fn softmax(
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        row_stride: i32,
        N_COLS: i32
    ) {
        // 1 block = 1 row of the matrix
        let row_idx = triton::program_id(0);

        // Setup pointers for this specific row
        let row_start_ptr = input + (row_idx * row_stride);
        let col_offsets = triton::arange(0, BLOCK_SIZE);
        let mask = col_offsets < N_COLS;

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

/// Block size must match the kernel's compile-time constant.
const BLOCK_SIZE: usize = 256;

/// Row stride (columns per row in memory, padded to BLOCK_SIZE for alignment).
const ROW_STRIDE: usize = NUM_COLS;

fn main() -> anyhow::Result<()> {
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║  Triton Softmax — Row-wise Fused Softmax            ║");
    println!("╚══════════════════════════════════════════════════════╝");
    println!();
    println!("  Matrix:     {} × {}", N_ROWS, NUM_COLS);
    println!("  BLOCK_SIZE: {}", BLOCK_SIZE);
    println!("  Grid:       ({}, 1, 1) — one block per row", N_ROWS);
    println!();

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    println!("── Step 1: Launcher Inspection ──────────────────────────");
    println!("  Struct:        SoftmaxLauncher");
    println!("  NUM_WARPS:     {}", SoftmaxLauncher::NUM_WARPS);
    println!("  NUM_STAGES:    {}", SoftmaxLauncher::NUM_STAGES);
    println!("  NUM_USER_ARGS: {}", SoftmaxLauncher::NUM_USER_ARGS);
    println!();

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    println!("── Step 2: Generated MLIR ──────────────────────────────");
    println!("{}", SoftmaxLauncher::MLIR);

    // Verify MLIR contains the expected ops
    let mlir = SoftmaxLauncher::MLIR;
    assert!(mlir.contains("math.exp"),      "MLIR should contain math.exp");
    assert!(mlir.contains("tt.reduce"),     "MLIR should contain tt.reduce");
    assert!(mlir.contains("arith.select"),  "MLIR should contain arith.select");
    println!("  ✓ MLIR contains math.exp, tt.reduce, arith.select");
    println!();

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    println!("── Step 3: Initializing CUDA ────────────────────────────");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    println!("  ✓ CUDA initialized on device 0");
    println!();

    // ── Step 4: Prepare host data ────────────────────────────────────
    println!("── Step 4: Preparing data ({} × {}) ─────────────────────", N_ROWS, NUM_COLS);

    // Deterministic "random" matrix: sin-based values for reproducibility
    let input_host: Vec<f32> = (0..N_ROWS * NUM_COLS)
        .map(|i| {
            let r = (i / NUM_COLS) as f32;
            let c = (i % NUM_COLS) as f32;
            (r * 0.1 + c * 0.03).sin() * 2.0
        })
        .collect();

    let expected = cpu_softmax(&input_host, N_ROWS, NUM_COLS);

    println!("  ✓ Input matrix generated (sin-based deterministic values)");
    println!("  ✓ CPU reference softmax computed");
    println!();

    // ── Step 5: Allocate device memory ───────────────────────────────
    println!("── Step 5: Allocating device memory ───────────────────────");
    let input_dev = stream.memcpy_stod(&input_host)?;
    let mut output_dev = stream.alloc_zeros::<f32>(N_ROWS * NUM_COLS)?;
    println!("  ✓ Input and output buffers allocated");
    println!();

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    println!("── Step 6: Launching kernel via SoftmaxLauncher ──────────");
    println!("  grid=({}, 1, 1)", N_ROWS);

    SoftmaxLauncher::launch(
        &stream,
        N_ROWS as u32, 1, 1,
        &input_dev, &mut output_dev, ROW_STRIDE as i32, NUM_COLS as i32,
    )?;

    stream.synchronize()?;
    println!("  ✓ Kernel executed");
    println!();

    // ── Step 7: Validate results ─────────────────────────────────────
    println!("── Step 7: Validating results ─────────────────────────────");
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
                eprintln!("  ROW SUM ERROR: row {} sums to {:.6} (expected 1.0)", r, row_sum);
            }
            row_sum_errors += 1;
        }
    }

    println!();
    if errors == 0 && row_sum_errors == 0 {
        println!("╔══════════════════════════════════════════════════════╗");
        println!("║  ✅ ALL {} ELEMENTS CORRECT                  ║", N_ROWS * NUM_COLS);
        println!("║     Max absolute error: {:.2e}                      ║", max_err);
        println!("║  ✅ ALL {} ROWS SUM TO ~1.0                        ║", N_ROWS);
        println!("╚══════════════════════════════════════════════════════╝");
    } else {
        if errors > 0 {
            println!("  ❌ {} / {} elements had mismatches (max err={:.2e})",
                errors, N_ROWS * NUM_COLS, max_err);
        }
        if row_sum_errors > 0 {
            println!("  ❌ {} / {} rows had bad sums", row_sum_errors, N_ROWS);
        }
        std::process::exit(1);
    }

    // Sample results
    println!();
    println!("Sample results (first row, first 5 cols):");
    for c in 0..5usize {
        println!("  softmax[0,{}] = {:.6} (expected {:.6})",
            c, output_host[c], expected[c]);
    }
    println!();
    println!("Row sum check (first 3 rows):");
    for r in 0..3 {
        let row_sum: f32 = (0..NUM_COLS).map(|c| output_host[r * NUM_COLS + c]).sum();
        println!("  row {} sum = {:.6}", r, row_sum);
    }

    Ok(())
}
