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
pub fn math_ops<const BLOCK_SIZE: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    y: &mut Tensor<f32>,
    N: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < N;

    let a_val = triton::load_masked(a + offsets, mask);
    let b_val = triton::load_masked(b + offsets, mask);

    // ── Math dialect ops (all tensor<256xf32>) ───────────────────
    let exp_a = triton::exp(a_val); // math.exp
    let exp_b = triton::exp(b_val); // math.exp
    let sqrt_a = triton::sqrt(exp_a); // math.sqrt
    let sqrt_b = triton::sqrt(exp_b); // math.sqrt
    let result = triton::maximum(sqrt_a, sqrt_b); // arith.maximumf

    triton::store_masked(y + offsets, result, mask);
}

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

const ARRAY_SIZE: usize = 1000;
const NUM_BLOCKS: usize = (ARRAY_SIZE + 255) / 256;

fn main() -> anyhow::Result<()> {
    banner!("Triton Math Ops — exp / sqrt / maximum");
    desc!("y = max(sqrt(exp(a)), sqrt(exp(b)))");
    desc!("N = {} (BLOCK_SIZE = {})", ARRAY_SIZE, 256);
    println!();

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    step!(1, "Launcher Inspection");
    launcher_info!(
        "math_opsLauncher::<256>",
        math_opsLauncher::<256>::NUM_WARPS,
        math_opsLauncher::<256>::NUM_STAGES,
        math_opsLauncher::<256>::NUM_USER_ARGS
    );

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    step!(2, "Generated MLIR");

    // Verify MLIR contains the expected ops
    let mlir_compiler = triton_backend::ir_compiler::MlirCompiler::new();
    let mlir = mlir_compiler.compile(&math_opsLauncher::<256>::compile());
    assert!(mlir.contains("math.exp"), "MLIR should contain math.exp");
    assert!(mlir.contains("math.sqrt"), "MLIR should contain math.sqrt");
    assert!(
        mlir.contains("arith.maximumf"),
        "MLIR should contain arith.maximumf"
    );
    status_done!("MLIR natively compiled contains math.exp, math.sqrt, arith.maximumf");

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    step!(3, "Initializing CUDA");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    status_done!("CUDA initialized on device 0");

    // ── Step 4: Prepare host data ────────────────────────────────────
    step!(4, "Preparing data (N = {})", ARRAY_SIZE);

    // a[i] = i * 0.01, b[i] = (N-1-i) * 0.01  (cross at midpoint)
    let a_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| i as f32 * 0.01).collect();
    let b_host: Vec<f32> = (0..ARRAY_SIZE)
        .map(|i| (ARRAY_SIZE - 1 - i) as f32 * 0.01)
        .collect();

    // expected: max(sqrt(exp(a)), sqrt(exp(b))) = max(exp(a/2), exp(b/2))
    let y_expected: Vec<f32> = a_host
        .iter()
        .zip(b_host.iter())
        .map(|(&a, &b)| a.exp().sqrt().max(b.exp().sqrt()))
        .collect();

    status!("a[i] = i*0.01, b[i] = (N-1-i)*0.01");
    status_done!("Crossover at midpoint (i=500)");

    // ── Step 5: Allocate device memory ───────────────────────────────
    step!(5, "Allocating device memory");
    let a_dev = stream.memcpy_stod(&a_host)?;
    let b_dev = stream.memcpy_stod(&b_host)?;
    let mut y_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE)?;
    status_done!("All buffers allocated");

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    step!(6, "Launching kernel via MathOpsLauncher");
    grid!(NUM_BLOCKS as u32, 1, 1);

    let n_param = ARRAY_SIZE as i32;

    math_opsLauncher::<256>::launch(
        &stream,
        NUM_BLOCKS as u32,
        1,
        1,
        &a_dev,
        &b_dev,
        &mut y_dev,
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

    if errors == 0 {
        success_box!(ARRAY_SIZE, max_err);
    } else {
        println!();
        error_count!(errors, ARRAY_SIZE, max_err);
        std::process::exit(1);
    }

    // Sample results
    sample_header!("y = max(sqrt(exp(a)), sqrt(exp(b)))");
    for &idx in &[0, 250, 500, 750, 999] {
        sample!(
            "a[{}]={:.2}, b[{}]={:.2} → y = {:.4} (expected {:.4})",
            idx,
            a_host[idx],
            idx,
            b_host[idx],
            y_host[idx],
            y_expected[idx]
        );
    }

    Ok(())
}
