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
├── triton-core/          Placeholder types (Tensor, triton::*) so kernel code compiles in Rust
├── triton-dsl-macro/     Proc-macro crate — the heart of the project
│   ├── types.rs          TritonType enum, SymbolTable, broadcast_shapes()
│   ├── module_parser.rs  Parses triton_module! blocks, extracts #[kernel] metadata
│   ├── ast_walker.rs     Walks syn AST → calls IRBuilder (auto-splat, auto-broadcast)
│   ├── ir_builder.rs     Builds MLIR text (SSA ops, scf.for, tt.* dialect ops)
│   └── mlir_gen.rs       Legacy single-function MLIR generator
├── triton-sys/           C++ FFI — links against libtriton, runs the compiler pipeline
│   ├── triton_bridge.cpp MLIR parse → Triton passes → TritonGPU → LLVM → PTX
│   └── build.rs          CMake-based build linking LLVM, MLIR, Triton, CUDA libs
├── triton-backend/       Safe Rust wrapper around triton-sys (compile_mlir_to_ptx)
├── triton-runner/        (Placeholder for future kernel launch abstraction)
├── examples/             End-to-end matmul: generates MLIR, compiles to PTX, runs on GPU
├── build_triton.sh       Builds Triton compiler from source
└── install_deps.sh       Installs system dependencies (LLVM, CUDA, CMake, etc.)
```

## Technical Approach

### Frontend (triton-dsl-macro)

The `triton_module!` macro parses Rust functions using `syn`, identifies the `#[kernel]` entry point, and walks the AST:

- **Type system** — `TritonType` enum: `F32`, `I32`, `Index`, `Ptr(elem)`, `Tensor(shape, elem)`, `Void`
- **Symbol table** — Scoped variable tracking with monotonic SSA IDs (`%0`, `%1`, …)
- **Auto-splat** — When a binary op has scalar + tensor operands (e.g. `i32 + tensor<64xi32>`), a `tt.splat` is automatically inserted to promote the scalar
- **Auto-broadcast** — When both operands are tensors with compatible but different shapes (e.g. `tensor<64x1xi32>` + `tensor<1x32xi32>`), `tt.broadcast` ops are inserted to match shapes via NumPy-style broadcasting
- **Pointer arithmetic** — `ptr + tensor_offset` auto-splats the pointer to a tensor of pointers, then emits `tt.addptr`
- **Loop lowering** — Rust `for k in triton::range(0, K, 32)` becomes `scf.for` with `arith.index_cast` for i32↔index conversion and SSA iter_args for mutated loop-carried variables
- **Method chaining** — `.expand_dims(axis)` and `.splat(size)` are recognized and lowered

### Backend (triton-sys + triton-backend)

C++ bridge that runs the full Triton compiler pipeline:
1. Parse MLIR text with all Triton dialects registered
2. `TritonToTritonGPU` — assign hardware-specific tensor layouts
3. `TritonGPU` optimization passes (coalescing, pipeline, prefetch)
4. `TritonGPUToLLVM` — lower to LLVM dialect
5. `translateModuleToLLVMIR` + NVPTX backend → PTX assembly

### Execution (examples)

`cudarc` handles device init, memory allocation, H↔D copies, and kernel launch. The matmul example validates results against a CPU reference implementation.

## Current Capabilities

| Feature | Status |
|---------|--------|
| Scalar arithmetic (`arith.addi/addf/muli/subf/subi/mulf`) | ✅ Type-aware |
| Pointer arithmetic (`tt.addptr`) | ✅ Tensor + scalar |
| Tensor operations (`tt.make_range`, `tt.dot`, `tt.load`, `tt.store`) | ✅ |
| Shape manipulation (`tt.expand_dims`, `tt.splat`, `tt.broadcast`) | ✅ |
| Control flow (`scf.for` with iter_args) | ✅ With index type |
| Auto-splat (scalar → tensor promotion) | ✅ |
| Auto-broadcast (shape unification) | ✅ NumPy-style |
| MLIR → PTX compilation | ✅ Via Triton C++ |
| GPU execution + validation | ✅ cudarc |
| Matmul kernel | ✅ 64×64 verified |
| 49 unit tests | ✅ |

## Known Shortcuts & Limitations

These are deliberate simplifications made to reach the current milestone. None are fundamental blockers — they're all addressable incrementally.

### Type System

1. **Hardcoded `f32` element type** — The kernel signature parser assumes all `&Tensor` parameters are `f32` pointers. A proper implementation would parse generic types like `Tensor<f16>` and propagate element types throughout.

2. **Shape inference from literals only** — `triton::arange(0, 64)` extracts the shape `[64]` from literal integer args. Dynamic shapes (e.g. `arange(0, N)` where N is a runtime param) fall back to a hardcoded default of `64`.

3. **`triton::zeros(M, N)` requires literal dimensions** — Dynamic shapes for zero-initialization are not supported.

4. **No i1 type for comparison results** — `arith.cmpi` returns the operand type instead of a proper `tensor<...xi1>` or `i1`. Triton is lenient here but it's technically incorrect.

### MLIR Generation

5. **`tt.dot` assumes contraction dimension** — The dot product builder infers input/output tensor shapes from the types passed in, but doesn't validate that the inner dimensions actually match for matrix multiplication.

6. **No `tt.trans` or layout annotations** — The generated MLIR relies on Triton's default layout inference. An explicit `#blocked` or `#shared` layout system would be needed for advanced optimizations.

7. **`scf.for` step must be a compile-time constant** — The loop step is extracted as a literal; using a runtime parameter as the step would fail silently.

8. **Generic function calls** (`walk_generic_call`) — Assume `F32` return type. A proper function signature registry is needed for device function composition.

### Backend

9. **No shared memory size query** — The launch config hardcodes `shared_mem_bytes: 32768`. The correct approach is to query the compiled kernel's shared memory requirement from the PTX metadata (`.shared` annotations) or from Triton's compilation metadata.

10. **No `num_warps` / `num_stages` control** — These Triton compiler hints are not exposed through the DSL. They're currently set to Triton defaults.

11. **Scratch buffer parameters** — Triton's compiler adds 2 extra pointer parameters for internal scratch space. We allocate 1-byte dummy buffers for these, which works but isn't robust.

### DSL Surface Syntax

12. **No bounds-checking masks** — The matmul kernel does unconditional loads without `offs_m < M` bounds masks. This works only when dimensions are exact multiples of block sizes.

13. **No `tl.where` / `tl.maximum` / `tl.sigmoid`** — Only basic arithmetic, dot, load, store, and arange are implemented. Adding more is straightforward but not done yet.

14. **Expression types not always inferrable** — Rust type inference sometimes fails for complex expressions like `pid * 64 + arange(0, 64)`, requiring the `i32 + Tensor` impl in triton-core. More operator overloads may be needed as the DSL grows.

15. **Single kernel per module** — `triton_module!` supports multiple functions but only one `#[kernel]` entry point. Multi-kernel modules would need a different code generation strategy.
