#!/usr/bin/env bash
# install_deps.sh — Install all dependencies for triton-rs
# Targets: Ubuntu 22.04+ / Manjaro (Arch) with an NVIDIA GPU
set -euo pipefail

LLVM_COMMIT="278dba37d0acb40984ea1970288108c70ff11164"  # Triton-pinned LLVM 23-dev
LLVM_INSTALL_PREFIX="${LLVM_INSTALL_PREFIX:-$HOME/llvm-triton}"
CUDA_VERSION="${CUDA_VERSION:-12-6}"  # e.g. 12-6 for CUDA 12.6 (used on Ubuntu)
NPROC="${NPROC:-$(nproc)}"

info()  { echo -e "\033[1;34m[INFO]\033[0m  $*"; }
warn()  { echo -e "\033[1;33m[WARN]\033[0m  $*"; }
error() { echo -e "\033[1;31m[ERROR]\033[0m $*" >&2; exit 1; }

# ─── 0. Detect distro family ─────────────────────────────────────────
detect_distro() {
    if [ -f /etc/os-release ]; then
        . /etc/os-release
        case "${ID:-}${ID_LIKE:-}" in
            *arch*|*manjaro*) echo "arch" ;;
            *debian*|*ubuntu*) echo "debian" ;;
            *) error "Unsupported distribution: ${PRETTY_NAME:-unknown}. Supported: Ubuntu/Debian, Manjaro/Arch." ;;
        esac
    else
        error "Cannot detect distribution (missing /etc/os-release)."
    fi
}

DISTRO_FAMILY="$(detect_distro)"
info "Detected distro family: ${DISTRO_FAMILY}"

# ─── 1. System packages ──────────────────────────────────────────────
info "Installing system build dependencies..."
if [ "$DISTRO_FAMILY" = "debian" ]; then
    sudo apt-get update -qq
    sudo apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
        clang \
        lld \
        git \
        curl \
        wget \
        pkg-config \
        python3 \
        python3-pip \
        zlib1g-dev \
        libzstd-dev \
        libedit-dev \
        libxml2-dev \
        libncurses-dev \
        ca-certificates \
        gnupg
elif [ "$DISTRO_FAMILY" = "arch" ]; then
    sudo pacman -Syu --noconfirm
    sudo pacman -S --needed --noconfirm \
        base-devel \
        cmake \
        ninja \
        clang \
        lld \
        git \
        curl \
        wget \
        pkgconf \
        python \
        python-pip \
        zlib \
        zstd \
        libedit \
        libxml2 \
        ncurses \
        ca-certificates \
        gnupg
fi

# ─── 2. Rust (latest stable) ─────────────────────────────────────────
if command -v rustup &>/dev/null; then
    info "Rust already installed, updating to latest stable..."
    rustup update stable
else
    info "Installing Rust via rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    source "$HOME/.cargo/env"
fi
rustc --version
cargo --version

# ─── 3. CUDA Toolkit ─────────────────────────────────────────────────
if command -v nvcc &>/dev/null; then
    info "CUDA Toolkit already installed: $(nvcc --version | grep release)"
else
    info "Installing CUDA Toolkit..."
    if [ "$DISTRO_FAMILY" = "debian" ]; then
        DISTRO_CODE="ubuntu$(lsb_release -rs | tr -d '.')"
        ARCH="$(dpkg --print-architecture)"

        # Add NVIDIA repo key + apt source
        wget -qO - "https://developer.download.nvidia.com/compute/cuda/repos/${DISTRO_CODE}/${ARCH}/3bf863cc.pub" \
            | sudo gpg --dearmor -o /usr/share/keyrings/cuda-archive-keyring.gpg
        echo "deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] \
https://developer.download.nvidia.com/compute/cuda/repos/${DISTRO_CODE}/${ARCH}/ /" \
            | sudo tee /etc/apt/sources.list.d/cuda.list

        sudo apt-get update -qq
        sudo apt-get install -y "cuda-toolkit-${CUDA_VERSION}"
    elif [ "$DISTRO_FAMILY" = "arch" ]; then
        sudo pacman -S --needed --noconfirm cuda
    fi
fi

export CUDA_HOME="${CUDA_HOME:-/opt/cuda}"
# Prefer /usr/local/cuda if it exists (common on Ubuntu), else /opt/cuda (Arch)
if [ -d "/usr/local/cuda" ]; then
    export CUDA_HOME="/usr/local/cuda"
elif [ -d "/opt/cuda" ]; then
    export CUDA_HOME="/opt/cuda"
fi
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

# ─── 4. LLVM + MLIR (from source at Triton's pinned commit) ──────────
if [ -f "${LLVM_INSTALL_PREFIX}/lib/cmake/mlir/MLIRConfig.cmake" ]; then
    info "LLVM/MLIR already built at ${LLVM_INSTALL_PREFIX}, skipping."
else
    info "Building LLVM/MLIR from source (commit ${LLVM_COMMIT:0:12})..."
    info "This will take 30-60 minutes with ${NPROC} cores."

    LLVM_SRC="/tmp/llvm-project"
    if [ ! -d "${LLVM_SRC}/.git" ]; then
        git clone --depth 1 https://github.com/llvm/llvm-project.git "${LLVM_SRC}"
    fi

    cd "${LLVM_SRC}"
    git fetch --depth 1 origin "${LLVM_COMMIT}"
    git checkout "${LLVM_COMMIT}"

    cmake -G Ninja -S llvm -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${LLVM_INSTALL_PREFIX}" \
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
    info "LLVM/MLIR installed to ${LLVM_INSTALL_PREFIX}"
fi

export LLVM_BUILD_DIR="${LLVM_INSTALL_PREFIX}"
export PATH="${LLVM_INSTALL_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${LLVM_INSTALL_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

# ─── 5. Summary ──────────────────────────────────────────────────────
info "All dependencies installed successfully!"
echo ""
echo "Add the following to your shell profile (~/.bashrc, ~/.zshrc, etc.):"
echo ""
cat <<ENVBLOCK
# triton-rs environment
export CUDA_HOME="${CUDA_HOME}"
export LLVM_BUILD_DIR="\$HOME/llvm-triton"
export PATH="\$CUDA_HOME/bin:\$LLVM_BUILD_DIR/bin:\$PATH"
export LD_LIBRARY_PATH="\$CUDA_HOME/lib64:\$LLVM_BUILD_DIR/lib:\${LD_LIBRARY_PATH:-}"
ENVBLOCK
echo ""
info "Done. Run 'cargo build --workspace' to build the project."
