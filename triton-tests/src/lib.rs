//! # triton-tests
//!
//! End-to-end GPU kernel correctness tests for triton-rs.
//!
//! These tests write kernels using the `#[kernel]` macro, compile them
//! through the full Triton pipeline (Rust DSL → AST → MLIR → PTX),
//! launch on a real GPU, and validate output against CPU reference
//! implementations.
//!
//! ## Running
//!
//! ```bash
//! # Build only (no GPU needed):
//! cargo build -p triton-tests
//!
//! # Run all GPU tests:
//! cargo test -p triton-tests -- --ignored
//!
//! # Run a specific test:
//! cargo test -p triton-tests test_add_f32 -- --ignored
//! ```
//!
//! GPU launch tests are `#[ignore]` by default so `cargo test` works on
//! CI without a GPU. Compile-only tests may run normally.

// Test modules
#[cfg(test)]
mod test_bin_op;
#[cfg(test)]
mod test_broadcast;
#[cfg(test)]
mod test_cast;
#[cfg(test)]
mod test_compare_op;
#[cfg(test)]
mod test_dtype_mapping;
#[cfg(test)]
mod test_grid_3d;
#[cfg(test)]
mod test_memory;
#[cfg(test)]
mod test_reduce;
#[cfg(test)]
mod test_select;
#[cfg(test)]
mod test_tensor_create;
#[cfg(test)]
mod test_tensor_descriptor;
#[cfg(test)]
mod test_unary_op;

// ── Tier 2 test modules ─────────────────────────────────────────────
#[cfg(test)]
mod test_atomic;
#[cfg(test)]
mod test_bitwise_shift_op;
#[cfg(test)]
mod test_dot;
#[cfg(test)]
mod test_floor_div_mod;
#[cfg(test)]
mod test_math_extended;
#[cfg(test)]
mod test_maximum_minimum;
#[cfg(test)]
mod test_reshape_ops;

// ═══════════════════════════════════════════════════════════════════════
// Shared test harness
// ═══════════════════════════════════════════════════════════════════════

use cudarc::driver::{CudaContext, CudaStream};
use std::sync::{Arc, LazyLock};

/// Shared GPU context — initialized once, reused across all tests.
///
/// Creating a CudaContext is expensive (~100ms). By sharing one across
/// all tests in this crate, we avoid repeated initialization overhead.
/// Each test still creates its own allocations, so there's no state
/// leakage between tests.
static GPU: LazyLock<Arc<CudaStream>> = LazyLock::new(|| {
    let ctx = CudaContext::new(0).expect(
        "No CUDA device found. GPU tests require a CUDA-capable GPU.\n\
         To skip GPU tests, run: cargo test -p triton-tests (without --ignored)",
    );
    ctx.default_stream()
});

/// Get a reference to the shared GPU stream.
///
/// # Panics
/// Panics if no CUDA device is available.
pub fn gpu_stream() -> Arc<CudaStream> {
    GPU.clone()
}

// ── Data generation ──────────────────────────────────────────────────

/// Generate a deterministic pseudo-random f32 vector.
///
/// Uses a simple LCG (linear congruential generator) for reproducibility
/// without external dependencies. Values are in the range [-1.0, 1.0].
pub fn random_f32_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            // LCG: x_{n+1} = (a * x_n + c) mod m
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Map to [-1.0, 1.0]
            ((state >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect()
}

/// Generate a deterministic pseudo-random f32 vector with positive values only.
///
/// Values are in the range [0.01, 2.0]. Useful for log/sqrt tests.
pub fn random_positive_f32_vec(n: usize, seed: u64) -> Vec<f32> {
    random_f32_vec(n, seed)
        .into_iter()
        .map(|x| x.abs() * 0.995 + 0.01) // Map to [0.01, 2.0]
        .collect()
}

/// Generate a sequential f32 vector: [0.0, 1.0, 2.0, ...].
pub fn sequential_f32_vec(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32).collect()
}

/// Generate a sequential i32 vector: [0, 1, 2, ...].
pub fn sequential_i32_vec(n: usize) -> Vec<i32> {
    (0..n).map(|i| i as i32).collect()
}

// ── Validation ───────────────────────────────────────────────────────

/// Assert that two f32 slices are element-wise close within tolerance.
///
/// Reports the first few mismatches and the maximum error for debugging.
///
/// # Panics
/// Panics if any element exceeds the tolerance.
pub fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "Length mismatch: actual={}, expected={}",
        actual.len(),
        expected.len()
    );

    let mut max_err: f32 = 0.0;
    let mut mismatches = 0;
    let mut first_mismatches = Vec::new();

    for i in 0..actual.len() {
        let err = (actual[i] - expected[i]).abs();
        let tol = atol + rtol * expected[i].abs();
        max_err = max_err.max(err);

        if err > tol {
            if first_mismatches.len() < 5 {
                first_mismatches.push(format!(
                    "  [{}]: actual={:.6}, expected={:.6}, err={:.2e}, tol={:.2e}",
                    i, actual[i], expected[i], err, tol
                ));
            }
            mismatches += 1;
        }
    }

    if mismatches > 0 {
        let msg = first_mismatches.join("\n");
        panic!(
            "{}/{} elements exceeded tolerance (atol={:.0e}, rtol={:.0e}), max_err={:.2e}:\n{}{}",
            mismatches,
            actual.len(),
            atol,
            rtol,
            max_err,
            msg,
            if mismatches > 5 {
                format!("\n  ... and {} more", mismatches - 5)
            } else {
                String::new()
            }
        );
    }
}

/// Assert that two i32 slices are exactly equal.
///
/// # Panics
/// Panics if any element differs.
pub fn assert_exact_i32(actual: &[i32], expected: &[i32]) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "Length mismatch: actual={}, expected={}",
        actual.len(),
        expected.len()
    );

    let mut mismatches = 0;
    let mut first_mismatches = Vec::new();

    for i in 0..actual.len() {
        if actual[i] != expected[i] {
            if first_mismatches.len() < 5 {
                first_mismatches.push(format!(
                    "  [{}]: actual={}, expected={}",
                    i, actual[i], expected[i]
                ));
            }
            mismatches += 1;
        }
    }

    if mismatches > 0 {
        let msg = first_mismatches.join("\n");
        panic!(
            "{}/{} elements differ:\n{}{}",
            mismatches,
            actual.len(),
            msg,
            if mismatches > 5 {
                format!("\n  ... and {} more", mismatches - 5)
            } else {
                String::new()
            }
        );
    }
}

/// Assert that a sentinel region is untouched (no out-of-bounds writes).
///
/// # Panics
/// Panics if any element in the region differs from the sentinel.
pub fn assert_sentinel_intact(data: &[f32], sentinel: f32) {
    let mut corrupted = 0;
    let mut first_corrupted = Vec::new();

    for (i, &val) in data.iter().enumerate() {
        if val != sentinel {
            if first_corrupted.len() < 5 {
                first_corrupted.push(format!(
                    "  [{}]: expected sentinel {:.1}, got {:.4}",
                    i, sentinel, val
                ));
            }
            corrupted += 1;
        }
    }

    if corrupted > 0 {
        let msg = first_corrupted.join("\n");
        panic!(
            "{}/{} sentinel elements were CORRUPTED:\n{}",
            corrupted,
            data.len(),
            msg
        );
    }
}
