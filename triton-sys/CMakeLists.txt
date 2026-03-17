cmake_minimum_required(VERSION 3.20)
project(triton_bridge LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ─── LLVM / MLIR ─────────────────────────────────────────────────────
# Expect LLVM_BUILD_DIR to be set (either via env var or -D flag).
# This should point to the prefix where LLVM was installed by
# install_deps.sh (default: ~/llvm-triton).
if(NOT DEFINED LLVM_BUILD_DIR)
    set(LLVM_BUILD_DIR "$ENV{LLVM_BUILD_DIR}")
endif()

if(LLVM_BUILD_DIR STREQUAL "")
    message(FATAL_ERROR
        "LLVM_BUILD_DIR is not set. "
        "Point it to your LLVM install prefix (e.g. ~/llvm-triton). "
        "Run install_deps.sh first.")
endif()

find_package(LLVM REQUIRED CONFIG
    PATHS "${LLVM_BUILD_DIR}/lib/cmake/llvm"
    NO_DEFAULT_PATH
)
find_package(MLIR REQUIRED CONFIG
    PATHS "${LLVM_BUILD_DIR}/lib/cmake/mlir"
    NO_DEFAULT_PATH
)

message(STATUS "Found LLVM ${LLVM_VERSION} at ${LLVM_DIR}")
message(STATUS "Found MLIR at ${MLIR_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
link_directories(${LLVM_LIBRARY_DIR})

separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

# ─── CUDA ─────────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)
message(STATUS "Found CUDA ${CUDAToolkit_VERSION} at ${CUDAToolkit_TARGET_DIR}")

# On some distros (e.g. Arch/Manjaro) only the static nvptxcompiler is
# shipped, so FindCUDAToolkit won't create the imported target.
if(NOT TARGET CUDA::nvptxcompiler)
    find_library(NVPTXCOMPILER_STATIC_LIB
        NAMES nvptxcompiler_static
        PATHS "${CUDAToolkit_LIBRARY_DIR}"
              "${CUDAToolkit_TARGET_DIR}/lib"
        NO_DEFAULT_PATH
    )
    if(NVPTXCOMPILER_STATIC_LIB)
        add_library(CUDA::nvptxcompiler STATIC IMPORTED)
        set_target_properties(CUDA::nvptxcompiler PROPERTIES
            IMPORTED_LOCATION "${NVPTXCOMPILER_STATIC_LIB}"
        )
        message(STATUS "Using static nvptxcompiler: ${NVPTXCOMPILER_STATIC_LIB}")
    else()
        message(FATAL_ERROR "Could not find nvptxcompiler (shared or static).")
    endif()
endif()

# ─── triton_bridge static library ─────────────────────────────────────
add_library(triton_bridge STATIC
    src/triton_bridge.cpp
)

target_include_directories(triton_bridge PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Get required LLVM libraries for NVPTX code generation
llvm_map_components_to_libnames(LLVM_LIBS
    core
    support
    nativecodegen
    nvptxcodegen
    nvptxdesc
    nvptxinfo
    target
    mc
    passes
    irreader
    analysis
    transformutils
    scalaropts
    instcombine
)

# MLIR libraries needed for Triton dialect lowering
set(MLIR_LIBS
    MLIRParser
    MLIRPass
    MLIRTransforms
    MLIRSupport
    MLIRIR
    MLIRLLVMDialect
    MLIRLLVMToLLVMIRTranslation
    MLIRGPUDialect
    MLIRNVVMDialect
    MLIRNVVMToLLVMIRTranslation
    MLIRTargetLLVMIRExport
    MLIRBuiltinToLLVMIRTranslation
    MLIRFuncDialect
    MLIRArithDialect
    MLIRSCFDialect
    MLIRIndexDialect
    MLIRMemRefDialect
)

target_link_libraries(triton_bridge
    PUBLIC
        ${MLIR_LIBS}
        ${LLVM_LIBS}
        CUDA::cuda_driver
        CUDA::nvptxcompiler
)

# ─── Install ──────────────────────────────────────────────────────────
install(TARGETS triton_bridge
    ARCHIVE DESTINATION lib
)
install(DIRECTORY include/
    DESTINATION include
)
