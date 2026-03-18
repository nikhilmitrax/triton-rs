#!/usr/bin/env bash
# build_triton.sh — Clone and build the Triton compiler (C++ only, no Python)
#
# Prerequisites:
#   - LLVM/MLIR built at ~/llvm-triton (via install_deps.sh)
#   - CMake, Ninja, Clang, Python3 installed
#   - CUDA Toolkit installed
#
# Usage:
#   chmod +x build_triton.sh && ./build_triton.sh
#
# Output:
#   Triton source cloned into  <project-root>/triton-src
#   Triton installed into      <project-root>/triton-install

set -euo pipefail

# Resolve project root (directory containing this script)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

LLVM_INSTALL="${LLVM_BUILD_DIR:-$HOME/llvm-triton}"
TRITON_INSTALL="${TRITON_INSTALL_DIR:-${SCRIPT_DIR}/triton-install}"
TRITON_SRC="${TRITON_SRC_DIR:-${SCRIPT_DIR}/triton-src}"
NPROC="${NPROC:-$(nproc)}"

# Expand tilde in paths (env vars from fish shell may contain literal ~)
LLVM_INSTALL="${LLVM_INSTALL/#\~/$HOME}"
TRITON_INSTALL="${TRITON_INSTALL/#\~/$HOME}"
TRITON_SRC="${TRITON_SRC/#\~/$HOME}"

info()  { echo -e "\033[1;34m[INFO]\033[0m  $*"; }
error() { echo -e "\033[1;31m[ERROR]\033[0m $*" >&2; exit 1; }

# ─── 1. Verify LLVM is built ─────────────────────────────────────────
if [ ! -f "${LLVM_INSTALL}/lib/cmake/mlir/MLIRConfig.cmake" ]; then
    error "LLVM/MLIR not found at ${LLVM_INSTALL}. Run install_deps.sh first."
fi
info "Using LLVM/MLIR at: ${LLVM_INSTALL}"

# ─── 2. Clone Triton ─────────────────────────────────────────────────
if [ -d "${TRITON_SRC}/.git" ]; then
    info "Triton source already cloned at ${TRITON_SRC}"
    cd "${TRITON_SRC}"
    git pull --ff-only || true
else
    info "Cloning Triton..."
    git clone --depth 1 https://github.com/triton-lang/triton.git "${TRITON_SRC}"
    cd "${TRITON_SRC}"
fi

# Verify LLVM commit compatibility
TRITON_LLVM_HASH=$(cat cmake/llvm-hash.txt | tr -d '[:space:]')
info "Triton expects LLVM commit: ${TRITON_LLVM_HASH}"

# ─── 3. Resolve CUDA path ────────────────────────────────────────────
CUDA_HOME="${CUDA_HOME:-}"
if [ -z "$CUDA_HOME" ]; then
    if [ -d "/usr/local/cuda" ]; then
        CUDA_HOME="/usr/local/cuda"
    elif [ -d "/opt/cuda" ]; then
        CUDA_HOME="/opt/cuda"
    else
        error "Cannot find CUDA. Set CUDA_HOME."
    fi
fi
info "Using CUDA at: ${CUDA_HOME}"

# ─── 4. Build Triton (C++ only) ──────────────────────────────────────
info "Configuring Triton (C++ libraries only, no Python)..."

# Triton requires a cache path
TRITON_CACHE="/tmp/triton-cache"
mkdir -p "${TRITON_CACHE}"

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
    -DTRITON_CACHE_PATH="${TRITON_CACHE}" \
    -DTRITON_CODEGEN_BACKENDS="nvidia;amd" \
    -DTRITON_OFFLINE_BUILD=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

info "Building Triton with ${NPROC} cores..."
cmake --build build -- -j"${NPROC}"

info "Installing Triton to ${TRITON_INSTALL}..."
cmake --install build

# ─── 5. Summary ──────────────────────────────────────────────────────
info "Triton built and installed successfully!"
echo ""
echo "Triton source:  ${TRITON_SRC}"
echo "Triton install: ${TRITON_INSTALL}"
echo ""
echo "No environment variables needed — build.rs auto-detects these paths."
echo ""

# List what was installed
echo "Installed libraries:"
find "${TRITON_INSTALL}" -name "*.a" -o -name "*.so" 2>/dev/null | head -20 || true
echo ""
echo "Installed headers:"
find "${TRITON_INSTALL}/include" -name "*.h" 2>/dev/null | head -20 || true
