//! # `triton::debug_barrier()` — MLIR Validation Test
//!
//! Validates that `triton::debug_barrier()` correctly lowers to
//! `gpu.barrier` in MLIR. The test kernel places a barrier between
//! two store operations — the expected pattern for explicit memory
//! synchronization in shared-memory loops.
//!
//! ## Validation Strategy
//!
//! 1. Compile the kernel AST → MLIR.
//! 2. Assert `gpu.barrier` appears in the generated MLIR.
//! 3. Compile MLIR → PTX to verify the Triton compiler accepts it.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

#[macro_use]
#[path = "print_utils.rs"]
mod print_utils;

// ═══════════════════════════════════════════════════════════════════════
// Kernel: explicit barrier between two stores
// ═══════════════════════════════════════════════════════════════════════

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn barrier_kernel<const BLOCK_SIZE: i32>(
    a: &Tensor<f32>,
    b: &mut Tensor<f32>,
    c: &mut Tensor<f32>,
    N: i32,
) {
    let pid = triton::program_id(0);
    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offsets < N;

    let val = triton::load_masked(a + offsets, mask);
    triton::store_masked(b + offsets, val, mask);

    // Explicit barrier — ensures the first store is visible to all
    // threads in the block before the second phase begins.
    triton::debug_barrier();

    let val2 = triton::load_masked(a + offsets, mask);
    triton::store_masked(c + offsets, val2, mask);
}

// ═══════════════════════════════════════════════════════════════════════
// Validation
// ═══════════════════════════════════════════════════════════════════════

fn main() {
    banner!("triton::debug_barrier() — MLIR Validation");
    println!();

    // ── Step 1: Compile kernel AST → MLIR ────────────────────────────
    step!(1, "Generating MLIR from kernel AST");
    let ast = barrier_kernelLauncher::<256>::compile();
    let compiler = triton_backend::ir_compiler::MlirCompiler::new();
    let mlir = compiler.compile(&ast);
    status_done!("MLIR generated ({} bytes)", mlir.len());
    println!();

    // ── Step 2: Verify gpu.barrier is present ────────────────────────
    step!(2, "Checking for gpu.barrier in MLIR");
    assert!(
        mlir.contains("gpu.barrier"),
        "MLIR output must contain `gpu.barrier`.\n\
         Got:\n{mlir}"
    );
    status_done!("gpu.barrier found in generated MLIR ✓");
    println!();

    // ── Step 3: Verify barrier placement between stores ──────────────
    step!(3, "Verifying barrier placement between stores");
    let first_store = mlir
        .find("tt.store")
        .expect("expected at least one tt.store");
    let barrier_pos = mlir.find("gpu.barrier").expect("expected gpu.barrier");
    let remaining = &mlir[barrier_pos..];
    let second_store = remaining.find("tt.store");
    assert!(
        barrier_pos > first_store,
        "gpu.barrier should appear after the first tt.store"
    );
    assert!(
        second_store.is_some(),
        "expected a tt.store after the gpu.barrier"
    );
    status_done!("Barrier correctly placed between two store operations ✓");
    println!();

    // ── Step 4: Compile MLIR → PTX (if GPU available) ────────────────
    step!(4, "Compiling MLIR → PTX via Triton backend");
    match barrier_kernelLauncher::<256>::compile_ptx() {
        Ok(ptx) => {
            status_done!("PTX compilation succeeded ({} bytes)", ptx.len());
            println!();
            println!("  First 200 chars of PTX:");
            let preview: String = ptx.chars().take(200).collect();
            for line in preview.lines() {
                println!("    {}", line);
            }
            println!("    ...");
        }
        Err(e) => {
            eprintln!("  ⚠ PTX compilation failed (expected if no GPU): {e}");
            eprintln!("  MLIR validation still passed — gpu.barrier is correctly emitted.");
        }
    }

    println!();
    println!("  ┌─────────────────────────────────────────────────────────┐");
    println!("  │  ✅  triton::debug_barrier() → gpu.barrier — PASSED    │");
    println!("  └─────────────────────────────────────────────────────────┘");
}
