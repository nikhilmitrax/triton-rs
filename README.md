# triton-rs

Experimental Rust library GPU kernels in Rust. Compile them through OpenAI's [Triton](https://github.com/triton-lang/triton) compiler. Run them on NVIDIA GPUs.

```
Rust DSL  →  proc-macro  →  MLIR  →  Triton compiler (C++ FFI)  →  PTX  →  GPU
```

## Status
- Feature complete for basic use cases, up to and including flash attention. (See `examples/`)
- Kernels are written as normal Rust functions with `#[kernel]`.
- Device helpers use `#[device_fn]`.
- PTX is generated on demand and cached in-process.
- API surface is still moving.
- For production use case, I recommend people currently look at https://github.com/NVlabs/cutile-rs as the safer bet right now.

 
## What is this?

`triton-rs` lets you write Triton GPU kernels entirely in Rust. A `#[kernel]` proc-macro walks your Rust AST and emits Triton-dialect MLIR. The MLIR is compiled to PTX through the real Triton C++ compiler via FFI, then launched on GPU through [`cudarc`](https://github.com/coreylowman/cudarc).

No Python. No code generation scripts. Just Rust.

```rust
use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

#[allow(non_snake_case, unused_variables, unused_attributes)]
#[kernel]
fn vector_add<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    z: &mut Tensor<f32>,
    n: i32,
) {
    let pid = triton::program_id(0);
    let offs = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
    let mask = offs < n;

    let a = triton::load_masked(x + offs, mask);
    let b = triton::load_masked(y + offs, mask);
    triton::store_masked(z + offs, a + b, mask);
}
```

The macro generates a `vector_addLauncher::<BLOCK_SIZE>` struct with `compile()`, `compile_ptx()`, `launch()`, and `launch_with_config()` methods. PTX compilation, caching, scratch buffers, and kernel dispatch are handled automatically.

## Features

| Feature | Details |
|---|---|
| **Frontend** | `#[kernel]` entry points, `#[device_fn]` helpers, generated launcher structs |
| **Types** | `Tensor<T>`, `f16`, `bf16`, FP8 storage types, `i32`, `i64`, `f32`, `f64` |
| **Arithmetic** | Scalar/tensor ops, comparisons, bitwise ops, shifts, auto-splat, auto-broadcast |
| **Memory** | `load`, `store`, masked variants, pointer arithmetic, tensor descriptors |
| **Control flow** | `scf.for` loops with SSA iter_args for loop-carried state |
| **Math** | `exp`, `log`, `sqrt`, `sin`, `cos`, `tanh`, `relu`, `sigmoid`, `maximum`, `minimum`, `abs`, `floor_div`, `where_` |
| **Reductions** | `sum`, `max` lowering to `tt.reduce` |
| **Shape ops** | `expand_dims`, `splat`, `trans`, `reshape`, `permute` |
| **Dot products** | `dot`, `dot_with_input_precision` (`tf32`, `tf32x3`, `ieee`, `bf16x3`, `bf16x6`) |
| **Grids** | `program_id(0/1/2)` and 3-D launcher grids |
| **Atomics** | `atomic_add`, `atomic_max` |
| **Tuning** | `launch_with_config()`, `autotune!`, `num_warps`, `num_stages` |
| **Compute capability** | Auto-detected at runtime (or override via `TRITON_COMPUTE_CAPABILITY`) |
| **Validation** | Native MLIR parse/verify path and source-context compiler errors |

## Prerequisites

- **Rust** ≥ 1.85 (nightly not required)
- **CUDA Toolkit** ≥ 12.x with an NVIDIA GPU
- **LLVM 19** and **CMake** ≥ 3.20
- **Triton compiler** built from source (see below)

## Getting Started

### 1. Install system dependencies

```bash
./install_deps.sh    # Installs LLVM 19, CMake, CUDA toolkit, Python, etc.
```

### 2. Build the Triton compiler

```bash
./build_triton.sh    # Clones triton, builds with CMake, installs headers + libs
```

### 3. Run an example

```bash
# Set compute capability (auto-detected if omitted)
export TRITON_COMPUTE_CAPABILITY=90   # H100

# Run the matmul example
cargo run --example matmul --release
```

## Architecture

```
triton-rs/
├── triton-core/          Placeholder types (Tensor<T>, TensorDescriptor<T>, triton::*)
├── triton-dsl-macro/     Proc-macros — AST walker, type system, IR generation
├── triton-sys/           C++ FFI bridge — links against libtriton, runs MLIR → PTX pipeline
├── triton-backend/       Safe Rust wrapper — MLIR emission, validation, caching, autotune
├── examples/             End-to-end GPU examples
├── build_triton.sh       Builds the Triton compiler from source
└── install_deps.sh       Installs system dependencies
```

**Frontend:** The `#[kernel]` and `#[device_fn]` proc-macros parse Rust via `syn`, resolve types and constants, and build a small Triton IR.

**Backend:** The Rust backend emits Triton-dialect MLIR. A C++ bridge parses it, runs the full Triton optimization pipeline (TritonGPU layouts, coalescing, pipelining, shared memory allocation), and lowers to PTX via LLVM's NVPTX backend.

**Execution:** The auto-generated launcher handles PTX caching, CUDA module loading, scratch buffer detection (via PTX `.param` parsing), 3-D grids, and kernel dispatch — all through `cudarc`.

## Examples

| Example | What it demonstrates |
|---|---|
| `matmul` | Tiled matrix multiply with K-reduction loop |
| `matmul_bias` | Matmul + bias add with `Tensor<f16>` inputs |
| `vector_add` | Masked element-wise add (safe for any N) |
| `polynomial` | Polynomial evaluation with math ops |
| `math_ops` | `exp`, `sqrt`, `maximum` end-to-end |
| `softmax` | Row-wise softmax |
| `flash_attention` | `#[device_fn]`, dot, reductions, masking |
| `debug_barrier` | Explicit GPU barrier |
| `matmul_bias_autotune` | `autotune!` over launch configs |

Run any example:
```bash
cargo run --example vector_add --release
cargo run --example matmul_bias --release
```

## License

Licensed under either of:

- [MIT license](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.

## Acknowledgments

This project builds on [OpenAI Triton](https://github.com/triton-lang/triton), which is used as the backend compiler via FFI. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full attribution.
