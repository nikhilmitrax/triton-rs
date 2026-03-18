//! # triton-runner
//!
//! End-to-end Triton kernel execution demo:
//! 1. The `#[triton_kernel]` macro emits the MLIR constant at compile time
//! 2. At runtime, compile MLIR → PTX via the Triton compiler (triton-backend)
//! 3. Load the PTX on GPU and execute the kernel via cudarc
//! 4. Validate the results on the host

use triton_core::Tensor;
#[allow(unused_imports)]
use triton_core::triton;
use triton_dsl_macro::triton_kernel;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

// ── Define a Triton kernel via the DSL macro ─────────────────────────
//
// At compile time the macro will:
//   1. Parse the function into its syn AST
//   2. Generate Triton-dialect MLIR and emit it as a `const MLIR: &str`
//   3. Emit the original function back unchanged
//

#[triton_kernel]
#[allow(non_snake_case)]
fn add_vectors(a: &Tensor, b: &Tensor, c: &mut Tensor, N: usize) {
    let pid = triton::program_id(0);
    let offset = pid;  // scalar: one element per block
    let mask = offset < N;

    let a_val = triton::load(a + offset, mask);
    let b_val = triton::load(b + offset, mask);
    let res = a_val + b_val;

    triton::store(c + offset, res, mask);
}

const ARRAY_SIZE: usize = 1024;
const BLOCK_SIZE: u32 = 128;  // Triton sets nvvm.reqntid=128

fn main() -> anyhow::Result<()> {
    println!("╔══════════════════════════════════════════╗");
    println!("║  triton-rs  •  GPU Kernel Execution      ║");
    println!("╚══════════════════════════════════════════╝");
    println!();

    // ── Step 1: Show the generated MLIR ──────────────────────────────
    println!("── Generated MLIR ──────────────────────────────────");
    println!("{}", MLIR);
    println!("───────────────────────────────────────────────────");
    println!();

    // ── Step 2: Compile MLIR → PTX via Triton compiler ───────────────
    println!("⏳ Compiling MLIR to PTX...");
    let result = triton_backend::compile_triton_mlir(MLIR, 4, 3)
        .map_err(|e| anyhow::anyhow!("Triton compilation failed: {}", e))?;
    println!("✓ PTX generated ({} bytes)", result.ptx.len());
    println!("  Kernel name: '{}'", result.kernel_name);
    println!("  Shared memory: {} bytes", result.shared_mem_bytes);
    println!();

    // Print first few lines of PTX
    for line in result.ptx.lines().take(10) {
        println!("  {}", line);
    }
    println!("  ...");
    println!();

    // ── Step 3: Initialize CUDA via cudarc ───────────────────────────
    println!("⏳ Initializing CUDA...");
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    println!("✓ CUDA initialized on device 0");

    // ── Step 4: Load PTX module and get kernel function ──────────────
    println!("⏳ Loading PTX module...");
    let ptx = Ptx::from_src(result.ptx);
    let module = ctx.load_module(ptx)?;
    let kernel = module.load_function(&result.kernel_name)?;
    println!("✓ Kernel '{}' loaded", result.kernel_name);

    // ── Step 5: Prepare host data ────────────────────────────────────
    let a_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| i as f32).collect();
    let b_host: Vec<f32> = (0..ARRAY_SIZE).map(|i| (2 * i) as f32).collect();

    // ── Step 6: Copy to device ───────────────────────────────────────
    println!("⏳ Copying data to GPU...");
    let a_dev = stream.memcpy_stod(&a_host)?;
    let b_dev = stream.memcpy_stod(&b_host)?;
    let mut c_dev = stream.alloc_zeros::<f32>(ARRAY_SIZE)?;

    // ── Step 7: Launch kernel ────────────────────────────────────────
    // Launch 1 block per element (scalar kernel: each pid computes 1 element)
    let grid_size = ARRAY_SIZE as u32;
    let config = LaunchConfig {
        grid_dim: (grid_size, 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),  // Triton requires 128 threads per block
        shared_mem_bytes: result.shared_mem_bytes,
    };

    println!(
        "⏳ Launching kernel: grid=({}, 1, 1) block=({}, 1, 1)...",
        grid_size, BLOCK_SIZE
    );

    let n_param = ARRAY_SIZE as i32;

    // Triton compiler adds 2 extra params for global scratch memory
    // (global_scratch_ptr, profile_scratch_ptr) — allocate dummy buffers
    let scratch1 = stream.alloc_zeros::<u8>(1)?;
    let scratch2 = stream.alloc_zeros::<u8>(1)?;

    unsafe {
        let mut builder = stream.launch_builder(&kernel);
        builder.arg(&a_dev);
        builder.arg(&b_dev);
        builder.arg(&mut c_dev);
        builder.arg(&n_param);
        builder.arg(&scratch1);
        builder.arg(&scratch2);
        builder.launch(config)?;
    };

    stream.synchronize()?;
    println!("✓ Kernel executed");

    // ── Step 8: Copy result back and validate ────────────────────────
    println!("⏳ Validating results...");
    let c_host: Vec<f32> = stream.memcpy_dtov(&c_dev)?;

    let mut errors = 0;
    for i in 0..ARRAY_SIZE {
        let expected = a_host[i] + b_host[i];
        if (c_host[i] - expected).abs() > 1e-5 {
            if errors < 5 {
                eprintln!(
                    "  MISMATCH at [{}]: expected {}, got {}",
                    i, expected, c_host[i]
                );
            }
            errors += 1;
        }
    }

    println!();
    if errors == 0 {
        println!("╔══════════════════════════════════════════╗");
        println!("║  ✓ ALL {} ELEMENTS CORRECT              ║", ARRAY_SIZE);
        println!("║    c[i] == a[i] + b[i] for all i        ║");
        println!("╚══════════════════════════════════════════╝");
    } else {
        println!("✗ {} / {} elements had mismatches", errors, ARRAY_SIZE);
        std::process::exit(1);
    }

    // Print a few sample results
    println!();
    println!("Sample results:");
    for i in [0, 1, 2, ARRAY_SIZE / 2, ARRAY_SIZE - 2, ARRAY_SIZE - 1] {
        println!(
            "  c[{}] = {} + {} = {}",
            i, a_host[i], b_host[i], c_host[i]
        );
    }

    Ok(())
}
