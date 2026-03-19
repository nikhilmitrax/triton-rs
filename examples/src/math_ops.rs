//! # Triton Math Ops — exp, sqrt, maximum Stress Test
//!
//! Computes `y = max(sqrt(exp(a)), sqrt(exp(b)))` element-wise, verifying
//! that the DSL correctly emits:
//! - `math.exp` for `triton::exp`
//! - `math.sqrt` for `triton::sqrt`
//! - `arith.maximumf` for `triton::maximum` (f32 dispatch)
//!
//! ## Validation Strategy
//!
//! For a[i] = i * 0.01, b[i] = (N-1-i) * 0.01:
//!   expected[i] = max(sqrt(exp(a[i])), sqrt(exp(b[i])))
//!              = max(exp(a[i]/2), exp(b[i]/2))

use triton_core::{Tensor, triton};
use triton_dsl_macro::triton_module;

use cudarc::driver::CudaContext;

// ═══════════════════════════════════════════════════════════════════════
// Kernel definition
// ═══════════════════════════════════════════════════════════════════════

triton_module! {
    #[kernel(BLOCK_SIZE = 256)]
    #[allow(non_snake_case, unused_variables, dead_code)]
    fn math_ops(
        a: &Tensor<f32>,
        b: &Tensor<f32>,
        y: &mut Tensor<f32>,
        N: i32
    ) {
        let pid = triton::program_id(0);
        let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
        let mask = offsets < N;

        let a_val = triton::load_masked(a + offsets, mask);
        let b_val = triton::load_masked(b + offsets, mask);

        // ── Math dialect ops (all tensor<256xf32>) ───────────────────
        let exp_a = triton::exp(a_val);                  // math.exp
        let exp_b = triton::exp(b_val);                  // math.exp
        let sqrt_a = triton::sqrt(exp_a);                // math.sqrt
        let sqrt_b = triton::sqrt(exp_b);                // math.sqrt
        let result = triton::maximum(sqrt_a, sqrt_b);    // arith.maximumf

        triton::store_masked(y + offsets, result, mask);
    }
}

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

const ARRAY_SIZE: usize = 1000;
const BLOCK_SIZE: usize = 256;
const NUM_BLOCKS: usize = (ARRAY_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;

fn main() -> anyhow::Result<()> {
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║  Triton Math Ops — exp / sqrt / maximum             ║");
    println!("╚══════════════════════════════════════════════════════╝");
    println!();
    println!("  y = max(sqrt(exp(a)), sqrt(exp(b)))");
    println!("  N = {} (BLOCK_SIZE = {})", ARRAY_SIZE, BLOCK_SIZE);
    println!();

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    println!("── Step 1: Launcher Inspection ──────────────────────────");
    println!("  Struct:        MathOpsLauncher");
    println!("  NUM_WARPS:     {}", MathOpsLauncher::NUM_WARPS);
    println!("  NUM_STAGES:    {}", MathOpsLauncher::NUM_STAGES);
    println!("  NUM_USER_ARGS: {}", MathOpsLauncher::NUM_USER_ARGS);
    println!();

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    println!("── Step 2: Generated MLIR ──────────────────────────────");
    println!("{}", MathOpsLauncher::MLIR);

    // Verify MLIR contains the expected ops
    let mlir = MathOpsLauncher::MLIR;
    assert!(mlir.contains("math.exp"),       "MLIR should contain math.exp");
    assert!(mlir.contains("math.sqrt"),      "MLIR should contain math.sqrt");
    assert!(mlir.contains("arith.maximumf"), "MLIR should contain arith.maximumf");
    println!("  ✓ MLIR contains math.exp, math.sqrt, arith.maximumf");
    println!();

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    println!("── Step 3: Initializing CUDA ────────────────────────────");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    println!("  ✓ CUDA initialized on device 0");
    println!();

    // ── Step 4: Prepare host data ────────────────────────────────────
    println!("── Step 4: Preparing data (N = {}) ───────────────────────", ARRAY_SIZE);

    // a[i] = i * 0.01, b[i] = (N-1-i) * 0.01  (cross at midpoint)
    let a_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| i as f32 * 0.01).collect();
    let b_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| (ARRAY_SIZE - 1 - i) as f32 * 0.01).collect();

    // expected: max(sqrt(exp(a)), sqrt(exp(b))) = max(exp(a/2), exp(b/2))
    let y_expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a.exp().sqrt().max(b.exp().sqrt()))
        .collect();

    println!("  ✓ a[i] = i*0.01, b[i] = (N-1-i)*0.01");
    println!("  ✓ Crossover at midpoint (i=500)");
    println!();

    // ── Step 5: Allocate device memory ───────────────────────────────
    println!("── Step 5: Allocating device memory ───────────────────────");
    let a_dev = stream.memcpy_stod(&a_host)?;
    let b_dev = stream.memcpy_stod(&b_host)?;
    let mut y_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE)?;
    println!("  ✓ All buffers allocated");
    println!();

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    println!("── Step 6: Launching kernel via MathOpsLauncher ──────────");
    println!("  grid=({}, 1, 1)", NUM_BLOCKS);

    let n_param = ARRAY_SIZE as i32;

    MathOpsLauncher::launch(
        &stream,
        NUM_BLOCKS as u32, 1, 1,
        &a_dev, &b_dev, &mut y_dev, n_param,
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
        let tol = 1e-3 * y_expected[i].abs().max(1.0);
        max_err = max_err.max(err);
        if err > tol {
            if errors < 5 {
                eprintln!(
                    "  MISMATCH at [{}]: a={:.3}, b={:.3}, expected {:.6}, got {:.6} (err={:.6})",
                    i, a_host[i], b_host[i], y_expected[i], y_host[i], err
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
    println!("Sample results (y = max(sqrt(exp(a)), sqrt(exp(b)))):");
    for &idx in &[0, 250, 500, 750, 999] {
        println!("  a[{}]={:.2}, b[{}]={:.2} → y = {:.4} (expected {:.4})",
            idx, a_host[idx], idx, b_host[idx], y_host[idx], y_expected[idx]);
    }

    Ok(())
}
