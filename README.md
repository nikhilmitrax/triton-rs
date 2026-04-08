# triton-rs

Experimental Rust library GPU kernels in Rust. Compile them through OpenAI's [Triton](https://github.com/triton-lang/triton) compiler. Run them on NVIDIA GPUs.

```
Rust DSL  →  proc-macro  →  MLIR  →  Triton compiler (C++ FFI)  →  PTX  →  GPU
```

## Status
- Feature complete for basic use cases, upto and including being able to write and compile flash attention. (See `examples/`)
- The API surface area probably needs some refactor.
    - There is currently no ergonomic way to distribute/import 'partial' kernels. (`triton_module` is redistributable)
    - No real "JIT". The kernels are converted to PTX at compile-time. (This is debatable as I consider it an advantage for large-scale deployments to pre-compile the kernels)
    - `triton_module` is a bit clunky an interface. 
- For production use case, I recommend people currently look at https://github.com/NVlabs/cutile-rs as the safer bet right now.

 
## What is this?

`triton-rs` lets you write Triton GPU kernels entirely in Rust. A `triton_module!` proc-macro walks your Rust AST at compile time and emits Triton-dialect MLIR. At runtime, the MLIR is compiled to PTX through the real Triton C++ compiler via FFI, then launched on GPU through [`cudarc`](https://github.com/coreylowman/cudarc).

No Python. No code generation scripts. Just Rust.

```rust
use triton_core::{Tensor, triton};
use triton_dsl_macro::triton_module;

#[allow(non_snake_case, unused_variables, unused_attributes)]
triton_module! {
    #[kernel(BLOCK_SIZE = 1024)]
    fn vector_add(
        x: &Tensor, y: &Tensor, z: &mut Tensor, N: i32
    ) {
        let pid = triton::program_id(0);
        let offs = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
        let mask = offs < N;

        let a = triton::load_masked(x + offs, mask);
        let b = triton::load_masked(y + offs, mask);
        triton::store_masked(z + offs, a + b, mask);
    }
}
```

The macro generates a `VectorAddLauncher` struct with a type-safe `launch()` method — PTX compilation, caching, scratch buffer management, and kernel dispatch are all handled automatically.

## Features

| Feature | Details |
|---|---|
| **Type system** | Generic tensors (`Tensor<f32>`, `Tensor<f16>`, `Tensor<i32>`), compile-time shape inference, type mismatch detection |
| **Arithmetic** | Full scalar/tensor ops with auto-splat (scalar→tensor) and auto-broadcast (NumPy-style) |
| **Memory** | `tt.load`, `tt.store` with mask support, pointer arithmetic via `tt.addptr` |
| **Control flow** | `scf.for` loops with SSA iter_args for loop-carried state |
| **Math** | `exp`, `log`, `sqrt`, `maximum`, `where_` — mapped to MLIR `math`/`arith` dialects |
| **Reductions** | `sum`, `max` → `tt.reduce` with inline combination regions |
| **Shape ops** | `expand_dims`, `splat`, `broadcast`, `trans` |
| **Dot products** | `tt.dot` for matrix multiplication tiles |
| **Tuning** | `num_warps`, `num_stages` as kernel attributes |
| **Compute capability** | Auto-detected at runtime (or override via `TRITON_COMPUTE_CAPABILITY`) |
| **Launcher codegen** | Auto-generated structs with type-safe `launch()`, built-in PTX caching, scratch buffer detection |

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
├── triton-core/          Placeholder types (Tensor<T>, triton::*) for Rust compilation
├── triton-dsl-macro/     Proc-macro — AST walker, type system, MLIR code generation
├── triton-sys/           C++ FFI bridge — links against libtriton, runs MLIR → PTX pipeline
├── triton-backend/       Safe Rust wrapper — compile_or_get() with thread-safe caching
├── examples/             End-to-end GPU examples (matmul, vector_add, polynomial, math_ops)
├── build_triton.sh       Builds the Triton compiler from source
└── install_deps.sh       Installs system dependencies
```

**Frontend:** The `triton_module!` proc-macro parses Rust via `syn`, resolves types and constants, and emits Triton-dialect MLIR text.

**Backend:** A C++ bridge parses the MLIR, runs the full Triton optimization pipeline (TritonGPU layouts, coalescing, pipelining, shared memory allocation), and lowers to PTX via LLVM's NVPTX backend.

**Execution:** The auto-generated launcher struct handles PTX caching, CUDA module loading, scratch buffer detection (via PTX `.param` parsing), and kernel dispatch — all through `cudarc`.

## Examples

| Example | What it demonstrates |
|---|---|
| `matmul` | Tiled matrix multiply with K-reduction loop |
| `matmul_bias` | Matmul + bias add with `Tensor<f16>` inputs |
| `vector_add` | Masked element-wise add (safe for any N) |
| `polynomial` | Polynomial evaluation with math ops |
| `math_ops` | `exp`, `sqrt`, `maximum` end-to-end |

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
