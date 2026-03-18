//! # Triton Vector Addition — Unaligned Bounds Checking Stress Test
//!
//! This example stress-tests the DSL's:
//! - **Masked loads/stores** (`i1` mask generation via `arith.cmpi`)
//! - **Compile-time constant resolution** (`BLOCK_SIZE = 256`)
//! - **Dynamic bounds checking** (`N = 1000`, not a multiple of 256)
//! - **Auto-launcher** — generated `AddVectorsUnalignedLauncher` struct
//!
//! With 4 blocks of 256 threads covering indices 0..1023, the last block
//! must correctly mask off indices 1000..1023. If the mask logic is wrong,
//! the GPU will either read/write out-of-bounds memory or produce garbage.
//!
//! ## Validation Strategy
//!
//! 1. Allocate output buffer `c` of size 1024 (4 × BLOCK_SIZE), pre-filled
//!    with a sentinel value (`-999.0`).
//! 2. Launch kernel with `N = 1000`.
//! 3. Verify elements `0..999` are correct (`a[i] + b[i]`).
//! 4. Verify elements `1000..1023` are still the sentinel (no corruption).

use triton_core::{Tensor, triton};
use triton_dsl_macro::triton_module;

use cudarc::driver::CudaContext;

// ═══════════════════════════════════════════════════════════════════════
// Kernel definition
// ═══════════════════════════════════════════════════════════════════════

triton_module! {
    #[kernel(BLOCK_SIZE = 256)]
    #[allow(non_snake_case, unused_variables, dead_code)]
    fn add_vectors_unaligned(
        a: &Tensor<f32>, b: &Tensor<f32>, c: &mut Tensor<f32>, N: i32
    ) {
        let pid = triton::program_id(0);
        let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);

        // STRESS TEST: Bounds checking mask generation (i1)
        let mask = offsets < N;

        // STRESS TEST: Masked memory operations
        let a_val = triton::load_masked(a + offsets, mask);
        let b_val = triton::load_masked(b + offsets, mask);

        let res = a_val + b_val;

        triton::store_masked(c + offsets, res, mask);
    }
}

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

/// Array size — intentionally NOT a multiple of BLOCK_SIZE (256).
const ARRAY_SIZE: usize = 1000;

/// Block size must match the kernel's compile-time constant.
const BLOCK_SIZE: usize = 256;

/// Number of blocks to cover all N elements.
const NUM_BLOCKS: usize = (ARRAY_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE; // = 4

/// Total elements covered by the grid (may exceed N).
const GRID_COVERAGE: usize = NUM_BLOCKS * BLOCK_SIZE; // = 1024

/// Sentinel value for detecting out-of-bounds writes.
const SENTINEL: f32 = -999.0;

fn main() -> anyhow::Result<()> {
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║  Triton Vector Add — Unaligned Bounds Stress Test   ║");
    println!("╚══════════════════════════════════════════════════════╝");
    println!();
    println!("  N = {} (not a multiple of BLOCK_SIZE = {})", ARRAY_SIZE, BLOCK_SIZE);
    println!("  Grid: {} blocks × {} threads = {} coverage",
        NUM_BLOCKS, BLOCK_SIZE, GRID_COVERAGE);
    println!("  Masked region: indices {}..{}", ARRAY_SIZE, GRID_COVERAGE - 1);
    println!();

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    println!("── Step 1: Launcher Inspection ──────────────────────────");
    println!("  Struct:        AddVectorsUnalignedLauncher");
    println!("  NUM_WARPS:     {}", AddVectorsUnalignedLauncher::NUM_WARPS);
    println!("  NUM_STAGES:    {}", AddVectorsUnalignedLauncher::NUM_STAGES);
    println!("  NUM_USER_ARGS: {}", AddVectorsUnalignedLauncher::NUM_USER_ARGS);
    println!();

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    println!("── Step 2: Generated MLIR ──────────────────────────────");
    println!("{}", AddVectorsUnalignedLauncher::MLIR);

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    println!("── Step 3: Initializing CUDA ────────────────────────────");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    println!("  ✓ CUDA initialized on device 0");
    println!();

    // ── Step 4: Prepare host data ────────────────────────────────────
    println!("── Step 4: Preparing data (N = {}) ───────────────────────", ARRAY_SIZE);

    // Input arrays: a[i] = i as f32, b[i] = (i * 2) as f32
    let a_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| i as f32).collect();
    let b_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| (i * 2) as f32).collect();
    // Expected output: c[i] = a[i] + b[i] = i + 2i = 3i
    let c_expected: Vec<f32> = (0..ARRAY_SIZE).map(|i| (i * 3) as f32).collect();

    println!("  ✓ a[i] = i, b[i] = 2i, expected c[i] = 3i");
    println!();

    // ── Step 5: Allocate device memory ───────────────────────────────
    println!("── Step 5: Allocating device memory ───────────────────────");

    let a_dev = stream.memcpy_stod(&a_host)?;
    let b_dev = stream.memcpy_stod(&b_host)?;

    // Output buffer: GRID_COVERAGE elements, pre-filled with sentinel
    let c_init: Vec<f32> = vec![SENTINEL; GRID_COVERAGE];
    let mut c_dev = stream.memcpy_stod(&c_init)?;
    println!("  ✓ Output buffer: {} elements (sentinel = {})", GRID_COVERAGE, SENTINEL);
    println!("  ✓ All buffers allocated");
    println!();

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    println!("── Step 6: Launching kernel via AddVectorsUnalignedLauncher ──");
    println!("  grid=({}, 1, 1)", NUM_BLOCKS);

    let n_param = ARRAY_SIZE as i32;

    AddVectorsUnalignedLauncher::launch(
        &stream,
        NUM_BLOCKS as u32, 1, 1,
        &a_dev, &b_dev, &mut c_dev, n_param,
    )?;

    stream.synchronize()?;
    println!("  ✓ Kernel executed");
    println!();

    // ── Step 7: Validate results ─────────────────────────────────────
    println!("── Step 7: Validating results ─────────────────────────────");
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev)?;

    // Check valid region: elements 0..N-1
    let mut max_err: f32 = 0.0;
    let mut errors = 0;
    for i in 0..ARRAY_SIZE {
        let err = (c_host[i] - c_expected[i]).abs();
        max_err = max_err.max(err);
        if err > 1e-3 {
            if errors < 5 {
                eprintln!(
                    "  MISMATCH at [{}]: expected {:.4}, got {:.4} (err={:.6})",
                    i, c_expected[i], c_host[i], err
                );
            }
            errors += 1;
        }
    }

    // Check sentinel region: elements N..GRID_COVERAGE-1
    let mut corrupted = 0;
    for i in ARRAY_SIZE..GRID_COVERAGE {
        if c_host[i] != SENTINEL {
            if corrupted < 5 {
                eprintln!(
                    "  CORRUPTION at [{}]: expected sentinel {:.1}, got {:.4}",
                    i, SENTINEL, c_host[i]
                );
            }
            corrupted += 1;
        }
    }

    println!();
    if errors == 0 && corrupted == 0 {
        println!("╔══════════════════════════════════════════════════════╗");
        println!("║  ✅ ALL {} ELEMENTS CORRECT                      ║", ARRAY_SIZE);
        println!("║     Max absolute error: {:.2e}                      ║", max_err);
        println!("║  ✅ SENTINEL REGION INTACT ({} elements untouched) ║", GRID_COVERAGE - ARRAY_SIZE);
        println!("╚══════════════════════════════════════════════════════╝");
    } else {
        if errors > 0 {
            println!("  ❌ {} / {} elements had mismatches (max err={:.6})",
                errors, ARRAY_SIZE, max_err);
        }
        if corrupted > 0 {
            println!("  ❌ {} / {} sentinel elements were CORRUPTED",
                corrupted, GRID_COVERAGE - ARRAY_SIZE);
        }
        std::process::exit(1);
    }

    // Sample results
    println!();
    println!("Sample results (c = a + b):");
    for &idx in &[0, 1, 500, 999] {
        println!("  c[{}] = {:.1} (expected {:.1})", idx, c_host[idx], c_expected[idx]);
    }
    println!();
    println!("Sentinel check:");
    for &idx in &[1000, 1010, 1023] {
        println!("  c[{}] = {:.1} (expected sentinel {:.1})", idx, c_host[idx], SENTINEL);
    }

    Ok(())
}
