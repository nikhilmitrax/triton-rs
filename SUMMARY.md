# triton-rs

Write GPU kernels in Rust, compile them through the Triton compiler, run them on NVIDIA GPUs.

## What It Does

You write a matmul kernel in Rust syntax inside a `triton_module!` macro. At compile time, a proc-macro walks the Rust AST and generates Triton-dialect MLIR. At runtime, the MLIR is fed through the actual Triton C++ compiler (via FFI) to produce PTX, which is launched on GPU via `cudarc`.

```
Rust DSL  →  syn AST  →  MLIR text  →  Triton compiler  →  PTX  →  GPU
```

**Currently verified:** 64×32 × 32×64 matmul — all 4096 output elements match CPU reference (max error 9.77e-4).

## Workspace Structure

```
triton-rs/
├── triton-core/          Placeholder types (Tensor<T>, triton::*) so kernel code compiles in Rust
├── triton-dsl-macro/     Proc-macro crate — the heart of the project
│   ├── types.rs          TritonType enum, SymbolTable, broadcast_shapes()
│   ├── module_parser.rs  Parses triton_module! blocks, extracts #[kernel] metadata,
│   │                     generates launcher struct (KernelArg, extract_kernel_args,
│   │                     generate_launcher_tokens, build_arg_push_lines)
│   ├── ast_walker.rs     Walks syn AST → calls IRBuilder (auto-splat, auto-broadcast)
│   ├── ir_builder.rs     Builds MLIR text (SSA ops, scf.for, tt.* dialect ops)
│   └── mlir_gen.rs       Legacy single-function MLIR generator
├── triton-sys/           C++ FFI — links against libtriton, runs the compiler pipeline
│   ├── triton_bridge.cpp MLIR parse → Triton passes → TritonGPU → LLVM → PTX
│   └── build.rs          CMake-based build linking LLVM, MLIR, Triton, CUDA libs
├── triton-backend/       Safe Rust wrapper around triton-sys (compile_triton_mlir → CompilationResult)
├── triton-runner/        (Placeholder for future kernel launch abstraction)
├── examples/             End-to-end GPU examples using auto-generated launcher structs
├── build_triton.sh       Builds Triton compiler from source
└── install_deps.sh       Installs system dependencies (LLVM, CUDA, CMake, etc.)
```

## Technical Approach

### Frontend (triton-dsl-macro)

The `triton_module!` macro parses Rust functions using `syn`, identifies the `#[kernel]` entry point, and walks the AST. The macro also emits `NUM_WARPS` and `NUM_STAGES` constants from `#[kernel(num_warps=8, num_stages=5)]` (defaults: 4 warps, 3 stages):

- **Type system** — `TritonType` enum: `F32`, `F16`, `I32`, `I1`, `Index`, `Ptr(elem)`, `Tensor(shape, elem)`, `Void`
- **Generic tensors** — `&Tensor<f16>` → `Ptr(F16)`, `&Tensor<i32>` → `Ptr(I32)`, bare `&Tensor` defaults to `Ptr(F32)` for backward compatibility
- **Compile-time constant resolution** — `#[kernel(BLOCK_SIZE = 64)]` metadata is threaded to the AstWalker. Identifiers like `BLOCK_SIZE` in `triton::arange(0, BLOCK_SIZE)` or `pid * BLOCK_SIZE` are resolved to their integer values at macro expansion time, enabling correct `tensor<64xi32>` shapes and `arith.constant 64` emission
- **Type-safe binary ops** — Type mismatch between tensor element types (e.g. `tensor<64xf32> + tensor<64xi32>`) produces a compile-time panic with a descriptive error
- **Comparison operators** — All six (`<`, `>`, `<=`, `>=`, `==`, `!=`) emit `arith.cmpi` with correct predicates (`slt`, `sgt`, `sle`, `sge`, `eq`, `ne`) and `I1`/`tensor<…xi1>` result types
- **Symbol table** — Scoped variable tracking with monotonic SSA IDs (`%0`, `%1`, …)
- **Auto-splat** — When a binary op has scalar + tensor operands (e.g. `i32 + tensor<64xi32>`), a `tt.splat` is automatically inserted to promote the scalar
- **Auto-broadcast** — When both operands are tensors with compatible but different shapes (e.g. `tensor<64x1xi32>` + `tensor<1x32xi32>`), `tt.broadcast` ops are inserted to match shapes via NumPy-style broadcasting
- **Pointer arithmetic** — `ptr + tensor_offset` auto-splats the pointer to a tensor of pointers, then emits `tt.addptr`
- **Loop lowering** — Rust `for k in triton::range(0, K, 32)` becomes `scf.for` with `arith.index_cast` for i32↔index conversion and SSA iter_args for mutated loop-carried variables
- **Method chaining** — `.expand_dims(axis)` and `.splat(size)` are recognized and lowered
- **Auto-launcher struct** — Generates a `PascalCaseLauncher` struct (e.g. `MatmulBiasLauncher`) per kernel with:
  - Associated constants: `MLIR`, `NUM_WARPS`, `NUM_STAGES`, `NUM_USER_ARGS`
  - Inspection API: `compile_ptx()`, `get_shared_memory_size()`
  - Type-safe `launch(stream, grid, user_args...)` method that handles PTX compilation/caching, module loading, dynamic scratch buffer detection (via PTX `.param` parsing), scratch allocation, and kernel launch — all in one call

### Backend (triton-sys + triton-backend)

C++ bridge that runs the full Triton compiler pipeline, returning a `CompilationResult` struct:
1. Parse MLIR text with all Triton dialects registered
2. Extract kernel name from the first public `tt.func`
3. `TritonToTritonGPU` — assign hardware-specific tensor layouts (using caller-provided `num_warps`)
4. `TritonGPU` optimization passes (coalescing, pipeline, prefetch)
5. `TritonGPUToLLVM` + `AllocateSharedMemoryNv` — lower and compute shared memory
6. Query `ttg.shared` module attribute for shared memory size
7. `translateModuleToLLVMIR` + NVPTX backend → PTX assembly

The `CompilationResult` struct returns `ptx`, `shared_mem_bytes`, and `kernel_name` through the cxx bridge.

### Execution (examples)

`cudarc` handles device init, memory allocation, H↔D copies. All examples use the auto-generated **launcher struct** for compilation and kernel launch:

```rust
// Before (manual — ~80 lines of boilerplate per example):
let result = triton_backend::compile_triton_mlir(MLIR, NUM_WARPS, NUM_STAGES)?;
let ptx = Ptx::from_src(result.ptx);
let module = ctx.load_module(ptx)?;
let kernel = module.load_function(&result.kernel_name)?;
// ... count_ptx_params, scratch allocation, builder.arg()..., launch ...

// After (auto-launcher — one call):
MatmulBiasLauncher::launch(
    &stream, grid_m, grid_n, 1,
    &a_dev, &b_dev, &bias_dev, &mut c_dev,
    m_param, n_param, k_param,
)?;
```

The launcher internally:
- Compiles MLIR → PTX (cached via `compile_or_get`)
- Loads PTX as a CUDA module and retrieves the kernel function
- Detects compiler-appended scratch buffers by parsing PTX `.param` entries
- Allocates 1 MiB zeroed device buffers per scratch parameter
- Configures `LaunchConfig` with `NUM_WARPS * 32` threads and dynamic `shared_mem_bytes`
- Pushes all user arguments (type-safe, macro-generated) and scratch buffers
- Validates results against a CPU reference implementation

## Current Capabilities

| Feature | Status |
|---------|--------|
| Generic tensor types (`Tensor<f32>`, `Tensor<f16>`, `Tensor<i32>`) | ✅ Parsed from AST |
| Compile-time constant resolution (`#[kernel(BLOCK_SIZE = 64)]`) | ✅ Identifier → literal |
| Scalar arithmetic (`arith.addi/addf/muli/subf/subi/mulf`) | ✅ Type-aware |
| Comparison operators (`arith.cmpi` — slt/sgt/sle/sge/eq/ne) | ✅ I1 result type |
| Type mismatch detection (incompatible tensor element types) | ✅ Compile-time panic |
| Pointer arithmetic (`tt.addptr`) | ✅ Tensor + scalar |
| Tensor operations (`tt.make_range`, `tt.dot`, `tt.load`, `tt.store`) | ✅ |
| Typed zeros (`triton::zeros::<f16>(M, N)`) | ✅ Turbofish + default |
| Shape manipulation (`tt.expand_dims`, `tt.splat`, `tt.broadcast`) | ✅ |
| Control flow (`scf.for` with iter_args) | ✅ With index type |
| Auto-splat (scalar → tensor promotion) | ✅ |
| Auto-broadcast (shape unification) | ✅ NumPy-style |
| Masked memory ops (`tt.load %ptr, %mask`, `tt.store %ptr, %val, %mask`) | ✅ |
| Masked vector add kernel | ✅ Safe for any N |
| MLIR → PTX compilation | ✅ Via Triton C++ |
| `CompilationResult` struct (ptx, shared_mem, kernel_name) | ✅ cxx shared type |
| Tuning parameters (`num_warps`, `num_stages`) | ✅ Macro → FFI → C++ |
| Dynamic scratch buffer detection + allocation | ✅ PTX `.param` parsing |
| Auto-launcher struct generation (`PascalCaseLauncher`) | ✅ Type-safe `launch()` |
| Inspection API (`compile_ptx()`, `get_shared_memory_size()`) | ✅ |
| GPU execution + validation | ✅ cudarc |
| Matmul kernel | ✅ 64×64 verified |
| 81 unit tests | ✅ |

## Known Shortcuts & Limitations

These are deliberate simplifications made to reach the current milestone. None are fundamental blockers — they're all addressable incrementally.

### Type System

1. **Shape inference from literals and `#[kernel]` constants** — `triton::arange(0, BLOCK_SIZE)` resolves `BLOCK_SIZE` from kernel metadata. However, truly dynamic shapes (e.g. `arange(0, N)` where N is a runtime parameter, not a kernel constant) still fall back to a hardcoded default of `64`.

2. **`triton::zeros(M, N)` supports literals and kernel constants** — Dimensions can be integer literals or `#[kernel]` constants. Truly dynamic shapes are not supported.

3. **No automatic type casting** — Mismatched tensor element types panic at compile time. A future enhancement could emit `arith.sitofp` or similar casting ops automatically.

### MLIR Generation

5. **`tt.dot` assumes contraction dimension** — The dot product builder infers input/output tensor shapes from the types passed in, but doesn't validate that the inner dimensions actually match for matrix multiplication.

6. **No `tt.trans` or layout annotations** — The generated MLIR relies on Triton's default layout inference. An explicit `#blocked` or `#shared` layout system would be needed for advanced optimizations.

7. **`scf.for` step must be a compile-time constant** — The loop step is extracted as a literal; using a runtime parameter as the step would fail silently.

8. **Generic function calls** (`walk_generic_call`) — Assume `F32` return type. A proper function signature registry is needed for device function composition.

### Backend

_(Items 9–11 from previous versions — shared memory query, num_warps/num_stages control, and scratch buffers — have all been resolved.)_

### DSL Surface Syntax

12. **No bounds-checking in the matmul example** — The matmul kernel does unconditional loads without `offs_m < M` bounds masks. The DSL supports masked loads/stores and comparisons, but the example kernel doesn't use them yet. This works only when dimensions are exact multiples of block sizes.

13. **No `tl.where` / `tl.maximum` / `tl.sigmoid`** — Only basic arithmetic, dot, load, store, and arange are implemented. Adding more is straightforward but not done yet.

14. **Expression types not always inferrable** — Rust type inference sometimes fails for complex expressions like `pid * 64 + arange(0, 64)`, requiring the `i32 + Tensor` impl in triton-core. More operator overloads may be needed as the DSL grows.

15. **Single kernel per module** — `triton_module!` supports multiple functions but only one `#[kernel]` entry point. Multi-kernel modules would need a different code generation strategy.
