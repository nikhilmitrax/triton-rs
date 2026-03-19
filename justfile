# triton-rs build recipes
# Usage: just build-prereqs   (first time setup)
#        just build            (cargo build)
#        just test             (cargo test)

# ── Configuration ─────────────────────────────────────────────────────
# Override these with env vars or a .env file:
#   TRITON_RS_LLVM_DIR=/path/to/llvm-install just build
llvm_install_dir     := env("TRITON_RS_LLVM_DIR", justfile_directory() / "vendor" / "llvm-install")
triton_src_dir       := env("TRITON_RS_TRITON_SRC_DIR", justfile_directory() / "vendor" / "triton")
triton_install_dir   := env("TRITON_RS_TRITON_INSTALL_DIR", justfile_directory() / "vendor" / "triton-install")
cuda_home            := env("CUDA_HOME", if path_exists("/usr/local/cuda") == "true" { "/usr/local/cuda" } else { "/opt/cuda" })
nproc                := env("NPROC", `nproc`)

# ── Prerequisite builds ───────────────────────────────────────────────

# Build LLVM/MLIR from the commit pinned in vendor/triton/cmake/llvm-hash.txt
build-llvm:
    #!/usr/bin/env bash
    set -euo pipefail

    LLVM_INSTALL="{{ llvm_install_dir }}"
    TRITON_SRC="{{ triton_src_dir }}"
    NPROC="{{ nproc }}"

    if [ -f "${LLVM_INSTALL}/lib/cmake/mlir/MLIRConfig.cmake" ]; then
        echo "[INFO] LLVM/MLIR already built at ${LLVM_INSTALL}, skipping."
        echo "[INFO] To rebuild, delete ${LLVM_INSTALL} and re-run."
        exit 0
    fi

    # Read the LLVM commit hash that Triton expects
    if [ ! -f "${TRITON_SRC}/cmake/llvm-hash.txt" ]; then
        echo "[ERROR] ${TRITON_SRC}/cmake/llvm-hash.txt not found."
        echo "[ERROR] Run: git submodule update --init --depth 1"
        exit 1
    fi
    LLVM_COMMIT=$(cat "${TRITON_SRC}/cmake/llvm-hash.txt" | tr -d '[:space:]')
    echo "[INFO] Building LLVM at commit ${LLVM_COMMIT} (from vendor/triton/cmake/llvm-hash.txt)"
    echo "[INFO] This will take 30-60 minutes with ${NPROC} cores."

    LLVM_SRC="/tmp/llvm-project-triton-rs"
    if [ ! -d "${LLVM_SRC}/.git" ]; then
        git clone --depth 1 https://github.com/llvm/llvm-project.git "${LLVM_SRC}"
    fi

    cd "${LLVM_SRC}"
    git fetch --depth 1 origin "${LLVM_COMMIT}"
    git checkout "${LLVM_COMMIT}"

    cmake -G Ninja -S llvm -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${LLVM_INSTALL}" \
        -DCMAKE_C_COMPILER=clang \
        -DCMAKE_CXX_COMPILER=clang++ \
        -DLLVM_USE_LINKER=lld \
        -DLLVM_ENABLE_PROJECTS="mlir;lld" \
        -DLLVM_TARGETS_TO_BUILD="host;NVPTX" \
        -DLLVM_INSTALL_UTILS=ON \
        -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
        -DLLVM_ENABLE_ASSERTIONS=ON \
        -DLLVM_ENABLE_RTTI=ON \
        -DLLVM_ENABLE_ZLIB=ON \
        -DLLVM_ENABLE_ZSTD=ON \
        -DLLVM_BUILD_EXAMPLES=OFF \
        -DLLVM_BUILD_TESTS=OFF \
        -DMLIR_BUILD_EXAMPLES=OFF

    cmake --build build --target install -- -j"${NPROC}"
    echo "[INFO] LLVM/MLIR installed to ${LLVM_INSTALL}"

# Build the Triton compiler (C++ libraries only, no Python)
build-triton: build-llvm
    #!/usr/bin/env bash
    set -euo pipefail

    LLVM_INSTALL="{{ llvm_install_dir }}"
    TRITON_SRC="{{ triton_src_dir }}"
    TRITON_INSTALL="{{ triton_install_dir }}"
    CUDA_HOME="{{ cuda_home }}"
    NPROC="{{ nproc }}"

    if [ ! -f "${LLVM_INSTALL}/lib/cmake/mlir/MLIRConfig.cmake" ]; then
        echo "[ERROR] LLVM/MLIR not found at ${LLVM_INSTALL}. Run: just build-llvm"
        exit 1
    fi

    echo "[INFO] Building Triton from ${TRITON_SRC}"
    echo "[INFO] Using LLVM at ${LLVM_INSTALL}"
    echo "[INFO] Using CUDA at ${CUDA_HOME}"

    cd "${TRITON_SRC}"

    cmake -G Ninja -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${TRITON_INSTALL}" \
        -DCMAKE_C_COMPILER=clang \
        -DCMAKE_CXX_COMPILER=clang++ \
        -DLLVM_SYSPATH="${LLVM_INSTALL}" \
        -DJSON_SYSPATH="/usr" \
        -DLLVM_INCLUDE_DIRS="${LLVM_INSTALL}/include" \
        -DLLVM_LIBRARY_DIR="${LLVM_INSTALL}/lib" \
        -DTRITON_BUILD_PYTHON_MODULE=OFF \
        -DTRITON_BUILD_UT=OFF \
        -DTRITON_BUILD_PROTON=OFF \
        -DTRITON_CACHE_PATH="/tmp/triton-cache" \
        -DTRITON_CODEGEN_BACKENDS="nvidia;amd" \
        -DTRITON_OFFLINE_BUILD=OFF \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

    cmake --build build -- -j"${NPROC}"
    cmake --install build

    echo "[INFO] Triton installed to ${TRITON_INSTALL}"

# Build both LLVM and Triton (one-command setup)
build-prereqs: build-llvm build-triton
    @echo "[INFO] All prerequisites built successfully."
    @echo ""
    @echo "You can now build triton-rs:"
    @echo "  just build"

# ── Development ───────────────────────────────────────────────────────

# Build the workspace
build:
    cargo build --workspace

# Build in release mode
build-release:
    cargo build --workspace --release

# Run all tests
test:
    cargo test --workspace

# Run a specific example (e.g., just example matmul)
example name:
    cargo run --example {{ name }} --release

# Run all examples
examples:
    cargo run --example matmul --release
    cargo run --example vector_add --release
    cargo run --example matmul_bias --release
    cargo run --example polynomial --release
    cargo run --example math_ops --release

# Format code
fmt:
    cargo fmt --all

# Lint
lint:
    cargo clippy --workspace

# ── Cleanup ───────────────────────────────────────────────────────────

# Clean cargo build artifacts
clean:
    cargo clean

# Clean all vendor build artifacts (LLVM + Triton builds)
clean-all: clean
    rm -rf vendor/llvm-install vendor/triton-install vendor/triton/build
