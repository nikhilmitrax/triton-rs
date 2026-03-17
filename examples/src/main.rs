//! # Triton Matmul Example
//!
//! End-to-end demonstration:
//! 1. Write a matmul kernel in the Triton DSL via `triton_module!`
//! 2. Compile the generated MLIR → PTX via the Triton compiler
//! 3. Launch the kernel on GPU via cudarc
//! 4. Validate results against a CPU reference implementation

use triton_core::{Tensor, triton};
use triton_dsl_macro::triton_module;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

// ═══════════════════════════════════════════════════════════════════════
// Matmul kernel definition
// ═══════════════════════════════════════════════════════════════════════

#[allow(non_snake_case, unused_variables, unused_attributes)]
triton_module! {
    #[kernel(BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32)]
    fn matmul(
        a: &Tensor, b: &Tensor, c: &Tensor,
        M: i32, N: i32, K: i32
    ) {
        // ── Block tile indices ───────────────────────────────────────
        let pid_m = triton::program_id(0);
        let pid_n = triton::program_id(1);

        // ── Row/column offsets for this block ────────────────────────
        // offs_m = pid_m * 64 + arange(0, 64)    →  tensor<64xi32>
        // Auto-splat handles (i32 * i32) + tensor<64xi32>
        let offs_m = pid_m * 64 + triton::arange(0, 64);
        let offs_n = pid_n * 64 + triton::arange(0, 64);

        // ── Expand to 2D for broadcasting ────────────────────────────
        let offs_m_col = offs_m.expand_dims(1);    // tensor<64x1xi32>
        let offs_n_row = offs_n.expand_dims(0);    // tensor<1x64xi32>

        // ── Zero accumulator ─────────────────────────────────────────
        let mut acc = triton::zeros(64, 64);        // tensor<64x64xf32>

        // ── Main K-dimension reduction loop ──────────────────────────
        for k in triton::range(0, K, 32) {
            // Current K-offsets: arange(0, 32) + k
            let offs_k = triton::arange(0, 32) + k;
            let offs_k_row = offs_k.expand_dims(0); // tensor<1x32xi32>
            let offs_k_col = offs_k.expand_dims(1); // tensor<32x1xi32>

            // ── A tile pointers [64×32] ──────────────────────────────
            // a_offs = offs_m_col * K + offs_k_row
            //   → broadcast: tensor<64x1> * splat(K) + tensor<1x32> → tensor<64x32>
            let a_offs = offs_m_col * K + offs_k_row;
            let a_ptrs = a + a_offs;      // splat ptr → tensor<64x32x!tt.ptr<f32>>
            let a_tile = triton::load(a_ptrs);  // → tensor<64x32xf32>

            // ── B tile pointers [32×64] ──────────────────────────────
            // b_offs = offs_k_col * N + offs_n_row
            let b_offs = offs_k_col * N + offs_n_row;
            let b_ptrs = b + b_offs;
            let b_tile = triton::load(b_ptrs);  // → tensor<32x64xf32>

            // ── Dot product accumulate ───────────────────────────────
            acc = triton::dot(a_tile, b_tile, acc);
        }

        // ── Store result tile [64×64] ────────────────────────────────
        let c_offs = offs_m_col * N + offs_n_row;
        let c_ptrs = c + c_offs;
        triton::store(c_ptrs, acc);
    }
}

// ═══════════════════════════════════════════════════════════════════════
// GPU execution and validation
// ═══════════════════════════════════════════════════════════════════════

const DIM_M: usize = 64;
const DIM_N: usize = 64;
const DIM_K: usize = 32;
const BLOCK_SIZE: u32 = 128;

/// CPU reference matmul: C = A × B
fn cpu_matmul(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
    c
}

fn main() -> anyhow::Result<()> {
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║     Triton Matmul — GPU Kernel Execution Demo       ║");
    println!("╚══════════════════════════════════════════════════════╝");
    println!();

    // ── Step 1: Show the generated MLIR ──────────────────────────────
    println!("── Step 1: Generated MLIR ──────────────────────────────");
    println!("{}", MLIR);

    // ── Step 2: Compile MLIR → PTX ───────────────────────────────────
    println!("── Step 2: Compiling MLIR → PTX ────────────────────────");
    let ptx_string = triton_backend::compile_mlir_to_ptx(MLIR)
        .map_err(|e| anyhow::anyhow!("Triton compilation failed: {}", e))?;
    println!("  ✓ PTX generated ({} bytes)", ptx_string.len());
    for line in ptx_string.lines().take(5) {
        println!("    {}", line);
    }
    println!("    ...");
    println!();

    // ── Step 3: Initialize CUDA ──────────────────────────────────────
    println!("── Step 3: Initializing CUDA ────────────────────────────");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    println!("  ✓ CUDA initialized on device 0");
    println!();

    // ── Step 4: Load PTX and get kernel function ─────────────────────
    println!("── Step 4: Loading kernel ────────────────────────────────");
    let ptx = Ptx::from_src(ptx_string);
    let module = ctx.load_module(ptx)?;
    let kernel = module.load_function("matmul")?;
    println!("  ✓ Kernel 'matmul' loaded");
    println!();

    // ── Step 5: Prepare host data ────────────────────────────────────
    println!("── Step 5: Preparing data ({}×{} × {}×{}) ─────────────", DIM_M, DIM_K, DIM_K, DIM_N);
    let a_host: Vec<f32> = (0..DIM_M * DIM_K).map(|i| (i as f32) * 0.01).collect();
    let b_host: Vec<f32> = (0..DIM_K * DIM_N).map(|i| (i as f32) * 0.01).collect();
    let c_expected = cpu_matmul(&a_host, &b_host, DIM_M, DIM_N, DIM_K);
    println!("  ✓ CPU reference computed");
    println!();

    // ── Step 6: Copy to device ───────────────────────────────────────
    println!("── Step 6: Copying to GPU ────────────────────────────────");
    let a_dev = stream.memcpy_stod(&a_host)?;
    let b_dev = stream.memcpy_stod(&b_host)?;
    let mut c_dev = stream.alloc_zeros::<f32>(DIM_M * DIM_N)?;
    println!("  ✓ Buffers allocated and copied");
    println!();

    // ── Step 7: Launch kernel ────────────────────────────────────────
    let grid_m = (DIM_M as u32 + 63) / 64;
    let grid_n = (DIM_N as u32 + 63) / 64;
    let config = LaunchConfig {
        grid_dim: (grid_m, grid_n, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: 32768,  // Shared memory for dot product tiles
    };

    println!("── Step 7: Launching kernel ─────────────────────────────");
    println!("  grid=({}, {}, 1) block=({}, 1, 1)", grid_m, grid_n, BLOCK_SIZE);

    let m_param = DIM_M as i32;
    let n_param = DIM_N as i32;
    let k_param = DIM_K as i32;

    // Triton compiler adds scratch params
    let scratch1 = stream.alloc_zeros::<u8>(1)?;
    let scratch2 = stream.alloc_zeros::<u8>(1)?;

    unsafe {
        let mut builder = stream.launch_builder(&kernel);
        builder.arg(&a_dev);
        builder.arg(&b_dev);
        builder.arg(&mut c_dev);
        builder.arg(&m_param);
        builder.arg(&n_param);
        builder.arg(&k_param);
        builder.arg(&scratch1);
        builder.arg(&scratch2);
        builder.launch(config)?;
    };

    stream.synchronize()?;
    println!("  ✓ Kernel executed");
    println!();

    // ── Step 8: Validate results ─────────────────────────────────────
    println!("── Step 8: Validating results ─────────────────────────────");
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev)?;

    let mut max_err: f32 = 0.0;
    let mut errors = 0;
    for i in 0..DIM_M * DIM_N {
        let err = (c_host[i] - c_expected[i]).abs();
        max_err = max_err.max(err);
        if err > 1e-3 {
            if errors < 5 {
                let row = i / DIM_N;
                let col = i % DIM_N;
                eprintln!(
                    "  MISMATCH at [{},{}]: expected {:.4}, got {:.4} (err={:.6})",
                    row, col, c_expected[i], c_host[i], err
                );
            }
            errors += 1;
        }
    }

    println!();
    if errors == 0 {
        println!("╔══════════════════════════════════════════════════════╗");
        println!("║  ✅ ALL {} ELEMENTS CORRECT                       ║", DIM_M * DIM_N);
        println!("║     Max absolute error: {:.2e}                      ║", max_err);
        println!("╚══════════════════════════════════════════════════════╝");
    } else {
        println!("  ❌ {} / {} elements had mismatches (max err={:.6})",
            errors, DIM_M * DIM_N, max_err);
        std::process::exit(1);
    }

    // Sample results
    println!();
    println!("Sample results (C = A × B):");
    for &(r, c) in &[(0, 0), (0, 1), (DIM_M / 2, DIM_N / 2), (DIM_M - 1, DIM_N - 1)] {
        let idx = r * DIM_N + c;
        println!("  C[{},{}] = {:.4} (expected {:.4})",
            r, c, c_host[idx], c_expected[idx]);
    }

    Ok(())
}
