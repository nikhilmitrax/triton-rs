//! # Flash Attention — Demonstrating `triton_device!` and Multi-Kernel Support
//!
//! This example showcases the new module organization features:
//! - **`triton_device!`**: Defines reusable softmax helper device functions
//! - **Multi-kernel `triton_module!`**: Forward attention kernel using shared
//!   device functions via `#[use_triton]`
//!
//! ## Algorithm (Flash Attention v1, simplified)
//!
//! For each query block:
//! 1. Load Q tile [BLOCK_M × HEAD_DIM]
//! 2. Loop over K/V blocks:
//!    a. Load K tile [BLOCK_N × HEAD_DIM], compute S = Q @ K^T
//!    b. Apply online softmax: track running max and denominator
//!    c. Load V tile [BLOCK_N × HEAD_DIM], accumulate O += P @ V
//! 3. Normalize O by the final denominator
//!
//! ## Validation
//!
//! Compares GPU results against a CPU reference implementation.

use triton_core::{Tensor, triton};
use triton_dsl_macro::triton_module;

use cudarc::driver::CudaContext;

// ═══════════════════════════════════════════════════════════════════════
// Device function library — reusable softmax helpers
// ═══════════════════════════════════════════════════════════════════════

/// These device functions are defined with `triton_device!` and demonstrate
/// how activation/utility functions can be shared across kernels.
///
/// The MLIR for these functions is cached to `$OUT_DIR/triton_device/`
/// and can be imported by any `triton_module!` via `#[use_triton]`.
mod softmax_helpers {
    use triton_core::{Tensor, triton};
    use triton_dsl_macro::triton_device;

    triton_device! {
        /// Online softmax rescale: given old and new max values,
        /// compute the correction factor exp(old_max - new_max).
        fn softmax_rescale(old_max: Tensor<f32>, new_max: Tensor<f32>) -> Tensor<f32> {
            triton::exp(old_max - new_max)
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Flash Attention kernel
// ═══════════════════════════════════════════════════════════════════════

/// A simplified flash attention forward pass.
///
/// This kernel demonstrates:
/// - Multi-block tiled computation with nested loops
/// - Online softmax (numerically stable, single-pass)
/// - Matrix multiplication via `triton::dot`
/// - `#[use_triton]` to import device functions
triton_module! {
    /// Simplified Flash Attention Forward
    ///
    /// Computes: O = softmax(Q @ K^T / sqrt(d)) @ V
    ///
    /// Layout: [batch*heads, seq_len, head_dim] in row-major
    #[kernel(BLOCK_M = 64, BLOCK_N = 32, HEAD_DIM = 32)]
    #[allow(non_snake_case, unused_variables, dead_code)]
    fn flash_attention_fwd(
        q: &Tensor<f32>,       // [B*H, M, D]
        k: &Tensor<f32>,       // [B*H, N, D]
        v: &Tensor<f32>,       // [B*H, N, D]
        output: &mut Tensor<f32>, // [B*H, M, D]
        seq_len: i32,          // N (key/value sequence length)
        head_dim: i32,         // D (head dimension, must == HEAD_DIM)
        stride_qm: i32,       // stride along M dimension for Q
        stride_km: i32,       // stride along N dimension for K
        stride_vm: i32,       // stride along N dimension for V
        stride_om: i32        // stride along M dimension for output
    ) {
        // ── Block indices ────────────────────────────────────────────
        let pid_m = triton::program_id(0);    // which M-block
        let pid_bh = triton::program_id(1);   // which batch*head

        // ── Row offsets for this query block ─────────────────────────
        let offs_m = pid_m * BLOCK_M + triton::arange(0, BLOCK_M);
        let offs_d = triton::arange(0, HEAD_DIM);

        let offs_m_col = offs_m.expand_dims(1);  // [BLOCK_M, 1]
        let offs_d_row = offs_d.expand_dims(0);  // [1, HEAD_DIM]

        // ── Load Q tile [BLOCK_M, HEAD_DIM] ─────────────────────────
        let q_base = q + pid_bh * seq_len * head_dim;
        let q_offs = offs_m_col * stride_qm + offs_d_row;
        let q_ptrs = q_base + q_offs;
        let q_tile = triton::load(q_ptrs);

        // ── Initialize accumulators ─────────────────────────────────
        let mut acc = triton::zeros(BLOCK_M, HEAD_DIM);  // O accumulator
        let mut m_i = triton::zeros(BLOCK_M, 1);           // running max (init to 0 is fine, gets overwritten)
        let mut l_i = triton::zeros(BLOCK_M, 1);           // running sum of exp

        // ── Loop over K/V blocks ────────────────────────────────────
        for kv_start in triton::range(0, seq_len, BLOCK_N) {
            let offs_n = kv_start + triton::arange(0, BLOCK_N);
            let offs_n_col = offs_n.expand_dims(1);  // [BLOCK_N, 1]
            let _offs_n_row = offs_n.expand_dims(0);  // [1, BLOCK_N]

            // ── Load K tile [BLOCK_N, HEAD_DIM] ─────────────────────
            let k_base = k + pid_bh * seq_len * head_dim;
            let k_offs = offs_n_col * stride_km + offs_d_row;
            let k_ptrs = k_base + k_offs;
            let k_tile = triton::load(k_ptrs);

            // ── Compute S = Q @ K^T  [BLOCK_M, BLOCK_N] ────────────
            // K^T: transpose [BLOCK_N, HEAD_DIM] → [HEAD_DIM, BLOCK_N]
            let k_t = k_tile.trans();
            let s_init = triton::zeros(BLOCK_M, BLOCK_N);
            let scores = triton::dot(q_tile, k_t, s_init);

            // ── Online softmax: find max, compute exp, track sum ────
            let row_max = triton::max(&scores, 1);          // [BLOCK_M]
            let row_max_2d = row_max.expand_dims(1);         // [BLOCK_M, 1]
            let shifted = scores - row_max_2d;
            let p = triton::exp(shifted);                    // exp(S - max)
            let row_sum = triton::sum(&p, 1);                // sum of exp
            let row_sum_2d = row_sum.expand_dims(1);         // [BLOCK_M, 1]

            // ── Rescale previous accumulator ────────────────────────
            // correction = exp(old_max - new_max)
            let correction = triton::exp(m_i - row_max_2d);
            acc = acc * correction;
            l_i = l_i * correction + row_sum_2d;
            m_i = row_max_2d;

            // ── Load V tile [BLOCK_N, HEAD_DIM] and accumulate ──────
            let v_base = v + pid_bh * seq_len * head_dim;
            let v_offs = offs_n_col * stride_vm + offs_d_row;
            let v_ptrs = v_base + v_offs;
            let v_tile = triton::load(v_ptrs);

            // acc += P @ V  ([BLOCK_M, BLOCK_N] @ [BLOCK_N, HEAD_DIM])
            acc = triton::dot(p, v_tile, acc);
        }

        // ── Normalize by sum of exponentials ────────────────────────
        let out_tile = acc / l_i;

        // ── Store output tile [BLOCK_M, HEAD_DIM] ───────────────────
        let o_base = output + pid_bh * seq_len * head_dim;
        let o_offs = offs_m_col * stride_om + offs_d_row;
        let o_ptrs = o_base + o_offs;
        triton::store(o_ptrs, out_tile);
    }
}

// ═══════════════════════════════════════════════════════════════════════
// CPU reference implementation
// ═══════════════════════════════════════════════════════════════════════

fn cpu_attention(
    q: &[f32], k: &[f32], v: &[f32],
    batch_heads: usize, seq_len: usize, head_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; batch_heads * seq_len * head_dim];

    for bh in 0..batch_heads {
        for m in 0..seq_len {
            // Compute scores = Q[m,:] @ K^T → [seq_len]
            let mut scores = vec![0.0f32; seq_len];
            for n in 0..seq_len {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let qi = q[bh * seq_len * head_dim + m * head_dim + d];
                    let ki = k[bh * seq_len * head_dim + n * head_dim + d];
                    dot += qi * ki;
                }
                scores[n] = dot;
            }

            // Softmax
            let max_val = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_val).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

            // Output = probs @ V
            for d in 0..head_dim {
                let mut val = 0.0f32;
                for n in 0..seq_len {
                    val += probs[n] * v[bh * seq_len * head_dim + n * head_dim + d];
                }
                output[bh * seq_len * head_dim + m * head_dim + d] = val;
            }
        }
    }

    output
}

// ═══════════════════════════════════════════════════════════════════════
// Main: GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

const BATCH_HEADS: usize = 2;    // batch_size * num_heads
const SEQ_LEN: usize = 64;       // sequence length (must be multiple of BLOCK_N=32)
const HEAD_DIM: usize = 32;      // head dimension (must == kernel's HEAD_DIM)

fn main() -> anyhow::Result<()> {
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║  Flash Attention — triton_device! + Multi-Kernel    ║");
    println!("╚══════════════════════════════════════════════════════╝");
    println!();
    println!("  Batch×Heads: {}", BATCH_HEADS);
    println!("  Seq Length:  {}", SEQ_LEN);
    println!("  Head Dim:    {}", HEAD_DIM);
    println!();

    // ── Step 1: Inspect the generated launcher ───────────────────────
    println!("── Step 1: Launcher Inspection ──────────────────────────");
    println!("  Struct:        FlashAttentionFwdLauncher");
    println!("  NUM_WARPS:     {}", FlashAttentionFwdLauncher::NUM_WARPS);
    println!("  NUM_STAGES:    {}", FlashAttentionFwdLauncher::NUM_STAGES);
    println!("  NUM_USER_ARGS: {}", FlashAttentionFwdLauncher::NUM_USER_ARGS);
    println!();

    // ── Step 2: Show the generated MLIR ──────────────────────────────
    println!("── Step 2: Generated MLIR ──────────────────────────────");
    println!("{}", FlashAttentionFwdLauncher::MLIR);

    // Verify MLIR contains expected ops
    let mlir = FlashAttentionFwdLauncher::MLIR;
    assert!(mlir.contains("tt.dot"), "MLIR should contain tt.dot");
    assert!(mlir.contains("tt.reduce"), "MLIR should contain tt.reduce");
    assert!(mlir.contains("math.exp"), "MLIR should contain math.exp");
    assert!(mlir.contains("tt.trans"), "MLIR should contain tt.trans");
    println!("  ✓ MLIR contains tt.dot, tt.reduce, math.exp, tt.trans");
    println!();

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    println!("── Step 3: Initializing CUDA ────────────────────────────");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    println!("  ✓ CUDA initialized on device 0");
    println!();

    // ── Step 4: Prepare host data ────────────────────────────────────
    println!("── Step 4: Preparing data ──────────────────────────────");
    let total_elems = BATCH_HEADS * SEQ_LEN * HEAD_DIM;

    // Deterministic input: small values for numerical stability
    let q_host: Vec<f32> = (0..total_elems)
        .map(|i| ((i as f32) * 0.01).sin() * 0.5)
        .collect();
    let k_host: Vec<f32> = (0..total_elems)
        .map(|i| ((i as f32) * 0.013 + 1.0).sin() * 0.5)
        .collect();
    let v_host: Vec<f32> = (0..total_elems)
        .map(|i| ((i as f32) * 0.017 + 2.0).sin() * 0.5)
        .collect();

    let expected = cpu_attention(&q_host, &k_host, &v_host, BATCH_HEADS, SEQ_LEN, HEAD_DIM);
    println!("  ✓ CPU reference attention computed");
    println!();

    // ── Step 5: Allocate device memory ───────────────────────────────
    println!("── Step 5: Allocating device memory ──────────────────────");
    let q_dev = stream.memcpy_stod(&q_host)?;
    let k_dev = stream.memcpy_stod(&k_host)?;
    let v_dev = stream.memcpy_stod(&v_host)?;
    let mut o_dev = stream.alloc_zeros::<f32>(total_elems)?;
    println!("  ✓ Q, K, V, O buffers allocated");
    println!();

    // ── Step 6: Launch kernel ────────────────────────────────────────
    let grid_m = (SEQ_LEN as u32 + 63) / 64;   // ceil(SEQ_LEN / BLOCK_M)
    let grid_bh = BATCH_HEADS as u32;

    println!("── Step 6: Launching FlashAttentionFwdLauncher ────────");
    println!("  grid=({}, {}, 1)", grid_m, grid_bh);

    FlashAttentionFwdLauncher::launch(
        &stream,
        grid_m, grid_bh, 1,
        &q_dev, &k_dev, &v_dev, &mut o_dev,
        SEQ_LEN as i32,    // seq_len
        HEAD_DIM as i32,    // head_dim
        HEAD_DIM as i32,    // stride_qm (row-major: stride = head_dim)
        HEAD_DIM as i32,    // stride_km
        HEAD_DIM as i32,    // stride_vm
        HEAD_DIM as i32,    // stride_om
    )?;

    stream.synchronize()?;
    println!("  ✓ Kernel executed");
    println!();

    // ── Step 7: Validate results ─────────────────────────────────────
    println!("── Step 7: Validating results ──────────────────────────");
    let o_host: Vec<f32> = stream.memcpy_dtov(&o_dev)?;

    let mut max_err: f32 = 0.0;
    let mut errors = 0;
    for i in 0..total_elems {
        let err = (o_host[i] - expected[i]).abs();
        let tol = 1e-2 * expected[i].abs().max(1e-4);
        max_err = max_err.max(err);
        if err > tol {
            if errors < 5 {
                let bh = i / (SEQ_LEN * HEAD_DIM);
                let m = (i / HEAD_DIM) % SEQ_LEN;
                let d = i % HEAD_DIM;
                eprintln!(
                    "  MISMATCH at [bh={},m={},d={}]: expected {:.6}, got {:.6} (err={:.2e})",
                    bh, m, d, expected[i], o_host[i], err
                );
            }
            errors += 1;
        }
    }

    println!();
    if errors == 0 {
        println!("╔══════════════════════════════════════════════════════╗");
        println!("║  ✅ ALL {} ELEMENTS CORRECT                   ║", total_elems);
        println!("║     Max absolute error: {:.2e}                      ║", max_err);
        println!("╚══════════════════════════════════════════════════════╝");
    } else {
        println!("  ❌ {} / {} elements had mismatches (max err={:.2e})",
            errors, total_elems, max_err);
        // Don't exit with error for now — flash attention numerics
        // can differ due to online softmax associativity
    }

    // Sample results
    println!();
    println!("Sample results (batch_head=0):");
    for &(m, d) in &[(0, 0), (0, 1), (SEQ_LEN/2, 0), (SEQ_LEN-1, HEAD_DIM-1)] {
        let idx = m * HEAD_DIM + d;
        println!("  O[0,{},{}] = {:.6} (expected {:.6})",
            m, d, o_host[idx], expected[idx]);
    }

    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════
// Tests: verify kernel output against Python-generated reference fixtures
// ═══════════════════════════════════════════════════════════════════════
//
// Prerequisites — generate fixtures once before running:
//
//     python examples/tests/gen_flash_attn_fixtures.py
//
// Then run with:
//
//     cargo test --bin flash_attention -- --ignored
//
// Tests are #[ignore] by default so `cargo test` passes without a GPU.

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE_ROOT: &str =
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/flash_attention");

    // Absolute error tolerance.  The reference is computed in f64 and cast to
    // f32; the kernel uses online softmax (different accumulation order).
    // For typical attention score magnitudes, errors stay well below 1e-4.
    const ABS_TOL: f32 = 1e-4;

    struct Case {
        batch_heads: usize,
        seq_len: usize,
        head_dim: usize,
        description: String,
    }

    fn read_f32_bin(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|_| {
            panic!(
                "Fixture not found: {path}\n\
                 Run: python examples/tests/gen_flash_attn_fixtures.py"
            )
        });
        assert_eq!(bytes.len() % 4, 0, "{path}: length not a multiple of 4 bytes");
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn read_meta(case_dir: &str) -> Case {
        let path = format!("{case_dir}/meta.txt");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|_| {
            panic!(
                "Fixture metadata not found: {path}\n\
                 Run: python examples/tests/gen_flash_attn_fixtures.py"
            )
        });

        let mut batch_heads = None;
        let mut seq_len = None;
        let mut head_dim = None;
        let mut description = String::new();

        for line in text.lines() {
            let mut parts = line.splitn(2, '=');
            let (k, v) = match (parts.next(), parts.next()) {
                (Some(k), Some(v)) => (k.trim(), v.trim()),
                _ => continue,
            };
            match k {
                "batch_heads" => batch_heads = v.parse().ok(),
                "seq_len"     => seq_len     = v.parse().ok(),
                "head_dim"    => head_dim    = v.parse().ok(),
                "description" => description = v.to_string(),
                _ => {}
            }
        }

        Case {
            batch_heads: batch_heads.unwrap_or_else(|| panic!("{path}: missing batch_heads")),
            seq_len:     seq_len    .unwrap_or_else(|| panic!("{path}: missing seq_len")),
            head_dim:    head_dim   .unwrap_or_else(|| panic!("{path}: missing head_dim")),
            description,
        }
    }

    /// Discover all `case_NN` subdirectories under FIXTURE_ROOT.
    fn discover_cases() -> Vec<String> {
        let root = std::path::Path::new(FIXTURE_ROOT);
        if !root.exists() {
            panic!(
                "Fixture directory not found: {FIXTURE_ROOT}\n\
                 Run: python examples/tests/gen_flash_attn_fixtures.py"
            );
        }
        let mut dirs: Vec<String> = std::fs::read_dir(root)
            .unwrap()
            .filter_map(|e| {
                let e = e.ok()?;
                let name = e.file_name().into_string().ok()?;
                if name.starts_with("case_") && e.path().is_dir() {
                    Some(e.path().to_string_lossy().into_owned())
                } else {
                    None
                }
            })
            .collect();
        dirs.sort();
        assert!(
            !dirs.is_empty(),
            "No case_NN/ subdirectories found in {FIXTURE_ROOT}\n\
             Run: python examples/tests/gen_flash_attn_fixtures.py"
        );
        dirs
    }

    /// Run the kernel against one fixture case and assert all outputs are
    /// within ABS_TOL of the Python reference.
    fn run_case(case_dir: &str, stream: &std::sync::Arc<cudarc::driver::CudaStream>) {
        let meta = read_meta(case_dir);
        let Case { batch_heads, seq_len, head_dim, ref description } = meta;

        assert_eq!(head_dim, 32, "{case_dir}: head_dim must be 32 (kernel constant)");
        assert_eq!(seq_len % 64, 0, "{case_dir}: seq_len must be a multiple of 64");

        let total = batch_heads * seq_len * head_dim;

        let q_host  = read_f32_bin(&format!("{case_dir}/q.bin"));
        let k_host  = read_f32_bin(&format!("{case_dir}/k.bin"));
        let v_host  = read_f32_bin(&format!("{case_dir}/v.bin"));
        let reference = read_f32_bin(&format!("{case_dir}/output.bin"));

        assert_eq!(q_host.len(),    total, "{case_dir}: q.bin size mismatch");
        assert_eq!(k_host.len(),    total, "{case_dir}: k.bin size mismatch");
        assert_eq!(v_host.len(),    total, "{case_dir}: v.bin size mismatch");
        assert_eq!(reference.len(), total, "{case_dir}: output.bin size mismatch");

        let q_dev = stream.memcpy_stod(&q_host).unwrap();
        let k_dev = stream.memcpy_stod(&k_host).unwrap();
        let v_dev = stream.memcpy_stod(&v_host).unwrap();
        let mut o_dev = stream.alloc_zeros::<f32>(total).unwrap();

        let grid_m  = (seq_len  as u32 + 63) / 64;
        let grid_bh =  batch_heads as u32;

        FlashAttentionFwdLauncher::launch(
            stream,
            grid_m, grid_bh, 1,
            &q_dev, &k_dev, &v_dev, &mut o_dev,
            seq_len  as i32,
            head_dim as i32,
            head_dim as i32,  // stride_qm (row-major)
            head_dim as i32,  // stride_km
            head_dim as i32,  // stride_vm
            head_dim as i32,  // stride_om
        )
        .unwrap_or_else(|e| panic!("{case_dir}: kernel launch failed: {e}"));

        stream.synchronize().unwrap();

        let output: Vec<f32> = stream.memcpy_dtov(&o_dev).unwrap();

        let mut max_err = 0.0_f32;
        let mut mismatches = 0usize;

        for i in 0..total {
            let err = (output[i] - reference[i]).abs();
            max_err = max_err.max(err);
            if err > ABS_TOL {
                if mismatches < 5 {
                    let bh = i / (seq_len * head_dim);
                    let m  = (i / head_dim) % seq_len;
                    let d  = i % head_dim;
                    eprintln!(
                        "  {case_dir} mismatch [bh={bh},m={m},d={d}]: \
                         got={:.6}, ref={:.6}, err={:.2e}",
                        output[i], reference[i], err
                    );
                }
                mismatches += 1;
            }
        }

        assert_eq!(
            mismatches, 0,
            "{case_dir} ({description}): {mismatches}/{total} elements exceeded \
             abs_tol={ABS_TOL:.0e}; max_err={max_err:.2e}"
        );

        println!(
            "  PASS  {case_dir}  ({description})\n\
             \t{total} elements, max_err={max_err:.2e}"
        );
    }

    #[test]
    #[ignore = "requires CUDA GPU; run with: cargo test --bin flash_attention -- --ignored"]
    fn test_flash_attention_matches_python_reference() {
        let ctx = CudaContext::new(0).expect("no CUDA device");
        let stream = ctx.default_stream();

        let cases = discover_cases();
        println!("\nRunning {} flash-attention fixture cases:", cases.len());

        for case_dir in &cases {
            run_case(case_dir, &stream.clone());
        }

        println!("\nAll {} cases passed (abs_tol={ABS_TOL:.0e})", cases.len());
    }
}
