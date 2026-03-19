# Contributing to triton-rs

Thanks for your interest in contributing! Here's how to get started.

## Development Setup

### Prerequisites

- Rust ≥ 1.85 (`rustup` recommended)
- CUDA Toolkit ≥ 12.x
- LLVM 19
- CMake ≥ 3.20

### First-time setup

```bash
# Install system dependencies
./install_deps.sh

# Build the Triton compiler from source
./build_triton.sh

# Verify everything works
cargo test --workspace
```

### Running examples

```bash
# Optional: set compute capability (auto-detected otherwise)
export TRITON_COMPUTE_CAPABILITY=90

cargo run --example vector_add --release
cargo run --example matmul --release
```

## Making Changes

1. **Fork and clone** the repository
2. **Create a branch** for your change
3. **Run tests** before submitting: `cargo test --workspace`
4. **Open a pull request** with a clear description of what changed and why

## Code Style

- Run `cargo fmt` before committing
- Run `cargo clippy --workspace` and address warnings
- Keep commit messages clear and descriptive

## What to Work On

Check the [issues](../../issues) for open tasks. Areas that are particularly welcome:

- New Triton DSL operations (missing MLIR ops, type casts, etc.)
- Additional examples and benchmarks
- Documentation improvements
- Test coverage for edge cases

## License

By contributing, you agree that your contributions will be licensed under the same terms as this project (MIT OR Apache-2.0).
