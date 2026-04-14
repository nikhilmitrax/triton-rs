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
pub fn add_vectors_unaligned<const BLOCK_SIZE: i32>(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    c: &mut Tensor<f32>,
    N: i32,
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

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

const BLOCK_SIZE: usize = 256;

/// Array size — intentionally NOT a multiple of BLOCK_SIZE (256).
const ARRAY_SIZE: usize = 1000;

/// Number of blocks to cover all N elements.
const NUM_BLOCKS: usize = (ARRAY_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE; // = 4

/// Total elements covered by the grid (may exceed N).
const GRID_COVERAGE: usize = NUM_BLOCKS * BLOCK_SIZE; // = 1024

/// Sentinel value for detecting out-of-bounds writes.
const SENTINEL: f32 = -999.0;

fn main() -> anyhow::Result<()> {
    banner!("Triton Vector Add — Unaligned Bounds Stress Test");
    desc!(
        "N = {} (not a multiple of BLOCK_SIZE = {})",
        ARRAY_SIZE,
        BLOCK_SIZE
    );
    desc!(
        "Grid: {} blocks × {} threads = {} coverage",
        NUM_BLOCKS,
        BLOCK_SIZE,
        GRID_COVERAGE
    );
    desc!(
        "Masked region: indices {}..{}",
        ARRAY_SIZE,
        GRID_COVERAGE - 1
    );
    println!();

    // ── Step 1: Inspect via launcher ─────────────────────────────────
    step!(1, "Launcher Inspection");
    launcher_info!(
        "AddVectorsUnalignedLauncher::<256>",
        add_vectors_unalignedLauncher::<256>::NUM_WARPS,
        add_vectors_unalignedLauncher::<256>::NUM_STAGES,
        add_vectors_unalignedLauncher::<256>::NUM_USER_ARGS
    );

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    step!(2, "Generated MLIR");
    // println!("{}", ...Launcher::MLIR); // Static MLIR deprecrated

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    step!(3, "Initializing CUDA");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    status_done!("CUDA initialized on device 0");

    // ── Step 4: Prepare host data ────────────────────────────────────
    step!(4, "Preparing data (N = {})", ARRAY_SIZE);

    // Input arrays: a[i] = i as f32, b[i] = (i * 2) as f32
    let a_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| i as f32).collect();
    let b_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| (i * 2) as f32).collect();
    // Expected output: c[i] = a[i] + b[i] = i + 2i = 3i
    let c_expected: Vec<f32> = (0..ARRAY_SIZE).map(|i| (i * 3) as f32).collect();

    status_done!("a[i] = i, b[i] = 2i, expected c[i] = 3i");

    // ── Step 5: Allocate device memory ───────────────────────────────
    step!(5, "Allocating device memory");

    let a_dev = stream.memcpy_stod(&a_host)?;
    let b_dev = stream.memcpy_stod(&b_host)?;

    // Output buffer: GRID_COVERAGE elements, pre-filled with sentinel
    let c_init: Vec<f32> = vec![SENTINEL; GRID_COVERAGE];
    let mut c_dev = stream.memcpy_stod(&c_init)?;
    status!(
        "Output buffer: {} elements (sentinel = {})",
        GRID_COVERAGE,
        SENTINEL
    );
    status_done!("All buffers allocated");

    // ── Step 6: Launch via auto-generated launcher ───────────────────
    step!(6, "Launching kernel via AddVectorsUnalignedLauncher");
    grid!(NUM_BLOCKS as u32, 1, 1);

    let n_param = ARRAY_SIZE as i32;

    add_vectors_unalignedLauncher::<256>::launch(
        &stream,
        NUM_BLOCKS as u32,
        1,
        1,
        &a_dev,
        &b_dev,
        &mut c_dev,
        n_param,
    )?;

    stream.synchronize()?;
    status_done!("Kernel executed");

    // ── Step 7: Validate results ─────────────────────────────────────
    step!(7, "Validating results");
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

    if errors == 0 && corrupted == 0 {
        success_box!(
            ARRAY_SIZE,
            max_err,
            format!(
                "SENTINEL REGION INTACT ({} elements untouched)",
                GRID_COVERAGE - ARRAY_SIZE
            ),
        );
    } else {
        println!();
        if errors > 0 {
            error_count!(errors, ARRAY_SIZE, max_err);
        }
        if corrupted > 0 {
            error_msg!(
                "{} / {} sentinel elements were CORRUPTED",
                corrupted,
                GRID_COVERAGE - ARRAY_SIZE
            );
        }
        std::process::exit(1);
    }

    // Sample results
    sample_header!("c = a + b");
    for &idx in &[0, 1, 500, 999] {
        sample!(
            "c[{}] = {:.1} (expected {:.1})",
            idx,
            c_host[idx],
            c_expected[idx]
        );
    }
    println!();
    println!("Sentinel check:");
    for &idx in &[1000, 1010, 1023] {
        sample!(
            "c[{}] = {:.1} (expected sentinel {:.1})",
            idx,
            c_host[idx],
            SENTINEL
        );
    }

    Ok(())
}
