# Third-Party Notices

This project depends on, links against, or includes code from the following third-party projects.

---

## OpenAI Triton

triton-rs links against the Triton compiler via FFI to compile MLIR to PTX.

- **Source:** https://github.com/triton-lang/triton
- **License:** MIT
- **Copyright:** Copyright 2018-2020 Philippe Tillet, Copyright 2020-2022 OpenAI

The Triton compiler is not distributed with this project. Users must build it from source (see `build_triton.sh`).

---

## Rust Crate Dependencies

The following Rust crates are used as dependencies. They are fetched and compiled by Cargo.

| Crate | License | Usage |
|---|---|---|
| [syn](https://crates.io/crates/syn) | MIT OR Apache-2.0 | Rust AST parsing in the proc-macro |
| [quote](https://crates.io/crates/quote) | MIT OR Apache-2.0 | Rust token generation in the proc-macro |
| [proc-macro2](https://crates.io/crates/proc-macro2) | MIT OR Apache-2.0 | Proc-macro token stream utilities |
| [cxx](https://crates.io/crates/cxx) | MIT OR Apache-2.0 | Safe C++/Rust FFI bridge |
| [cudarc](https://crates.io/crates/cudarc) | MIT OR Apache-2.0 | CUDA driver API bindings |
| [libc](https://crates.io/crates/libc) | MIT OR Apache-2.0 | C standard library types |
| [thiserror](https://crates.io/crates/thiserror) | MIT OR Apache-2.0 | Error derive macros |
| [anyhow](https://crates.io/crates/anyhow) | MIT OR Apache-2.0 | Error handling in examples |
| [tracing](https://crates.io/crates/tracing) | MIT | Structured logging |
| [tracing-subscriber](https://crates.io/crates/tracing-subscriber) | MIT | Log output formatting |

---

## NVIDIA CUDA Toolkit

This project requires the NVIDIA CUDA Toolkit for GPU compilation and execution. CUDA is not distributed with this project. See [NVIDIA's CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html) for terms.

## LLVM

The Triton compiler depends on LLVM for code generation. LLVM is licensed under the [Apache License v2.0 with LLVM Exceptions](https://llvm.org/LICENSE.txt).
