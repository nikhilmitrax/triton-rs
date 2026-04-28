/// triton_bridge.cpp — Triton MLIR → PTX compilation via cxx bridge
///
/// Uses the actual Triton compiler dialects and lowering passes to
/// compile Triton-dialect MLIR down to PTX assembly.

#include "triton-sys/src/lib.rs.h"

#include <string>
#include <mutex>
#include <stdexcept>

// MLIR core headers
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Transforms/Passes.h"

// Triton dialect headers
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

// Triton conversion passes
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"

// Triton dialect transformation passes
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"

// Triton target (LLVM IR lowering)
#include "triton/Target/LLVMIR/Passes.h"

// NVIDIA backend passes
#include "nvidia/include/TritonNVIDIAGPUToLLVM/Passes.h"
#include "nvidia/include/NVGPUToLLVM/Passes.h"

// LLVM headers for PTX code generation
#include "llvm/TargetParser/Triple.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/Linker/Linker.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/SourceMgr.h"
#include <unordered_set>
#include <filesystem>
// ─── One-time LLVM initialization ────────────────────────────────────
static std::once_flag g_llvm_init;

static void init_llvm_targets() {
    std::call_once(g_llvm_init, []() {
        LLVMInitializeNVPTXTargetInfo();
        LLVMInitializeNVPTXTarget();
        LLVMInitializeNVPTXTargetMC();
        LLVMInitializeNVPTXAsmPrinter();
    });
}

// ─── Configuration ───────────────────────────────────────────────────
static constexpr int kThreadsPerWarp = 32;
static constexpr int kNumCTAs = 1;

/// Derive the PTX ISA version from the compute capability.
static int ptx_version_for_cc(int cc) {
    if (cc >= 90) return 83;   // Hopper+
    if (cc >= 80) return 80;   // Ampere+
    return 75;                 // Turing / Volta
}

static void configure_mlir_context(mlir::MLIRContext& context) {
    context.allowUnregisteredDialects();

    // Register standard MLIR dialects
    context.loadDialect<
        mlir::LLVM::LLVMDialect,
        mlir::NVVM::NVVMDialect,
        mlir::func::FuncDialect,
        mlir::arith::ArithDialect,
        mlir::math::MathDialect,
        mlir::scf::SCFDialect,
        mlir::index::IndexDialect,
        mlir::cf::ControlFlowDialect,
        mlir::gpu::GPUDialect
    >();

    // Register Triton dialects
    context.loadDialect<
        mlir::triton::TritonDialect,
        mlir::triton::gpu::TritonGPUDialect,
        mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect
    >();

    // Register translation interfaces for LLVM IR export
    mlir::registerBuiltinDialectTranslation(context);
    mlir::registerLLVMDialectTranslation(context);
    mlir::registerNVVMDialectTranslation(context);
}

static mlir::OwningOpRef<mlir::ModuleOp> parse_triton_module(
    rust::Str mlir_text,
    mlir::MLIRContext& context,
    std::string& mlir_diagnostics
) {
    auto source_str = llvm::StringRef(mlir_text.data(), mlir_text.size());
    llvm::SourceMgr source_mgr;
    source_mgr.AddNewSourceBuffer(
        llvm::MemoryBuffer::getMemBufferCopy(source_str, "triton-rs-kernel.mlir"),
        llvm::SMLoc());

    llvm::raw_string_ostream mlir_diagnostics_os(mlir_diagnostics);
    mlir::SourceMgrDiagnosticHandler source_mgr_handler(
        source_mgr, &context, mlir_diagnostics_os);
    auto module = mlir::parseSourceFile<mlir::ModuleOp>(
        source_mgr, mlir::ParserConfig(&context));
    mlir_diagnostics_os.flush();
    if (!module) {
        if (mlir_diagnostics.empty()) {
            mlir_diagnostics = "no MLIR parser diagnostic was produced";
        }
        throw std::runtime_error(
            "Failed to parse MLIR module:\n" + mlir_diagnostics);
    }

    return module;
}

void validate_triton_mlir(rust::Str mlir_text) {
    mlir::MLIRContext context;
    configure_mlir_context(context);

    std::string mlir_diagnostics;
    (void)parse_triton_module(mlir_text, context, mlir_diagnostics);
}

// ─── Main compilation entry point ────────────────────────────────────

CompilationResult compile_triton_mlir(rust::Str mlir_text, int32_t num_warps, int32_t num_stages, int32_t compute_capability) {
    const int kComputeCapability = compute_capability;
    const int kPtxVersion = ptx_version_for_cc(compute_capability);
    init_llvm_targets();

    // 1. Set up MLIR context with all required dialects
    mlir::MLIRContext context;
    configure_mlir_context(context);

    // 2. Parse the MLIR text with source-manager diagnostics so Rust callers
    // get line/column context instead of a generic parse failure.
    auto source_str = llvm::StringRef(mlir_text.data(), mlir_text.size());
    llvm::SourceMgr source_mgr;
    source_mgr.AddNewSourceBuffer(
        llvm::MemoryBuffer::getMemBufferCopy(source_str, "triton-rs-kernel.mlir"),
        llvm::SMLoc());
    std::string mlir_diagnostics;
    llvm::raw_string_ostream mlir_diagnostics_os(mlir_diagnostics);
    mlir::SourceMgrDiagnosticHandler source_mgr_handler(
        source_mgr, &context, mlir_diagnostics_os);
    auto module = mlir::parseSourceFile<mlir::ModuleOp>(
        source_mgr, mlir::ParserConfig(&context));
    if (!module) {
        mlir_diagnostics_os.flush();
        if (mlir_diagnostics.empty()) {
            mlir_diagnostics = "no MLIR parser diagnostic was produced";
        }
        throw std::runtime_error(
            "Failed to parse MLIR module:\n" + mlir_diagnostics);
    }
    mlir_diagnostics_os.flush();
    mlir_diagnostics.clear();

    // 2b. Extract kernel name from first public tt.func before lowering
    std::string kernel_name;
    module->walk([&](mlir::triton::FuncOp funcOp) {
        if (kernel_name.empty() &&
            funcOp.getVisibility() == mlir::SymbolTable::Visibility::Public) {
            kernel_name = funcOp.getName().str();
        }
    });
    if (kernel_name.empty()) {
        // Fallback: try any FuncOp
        module->walk([&](mlir::func::FuncOp funcOp) {
            if (kernel_name.empty()) {
                kernel_name = funcOp.getName().str();
            }
        });
    }

    // 3. Run the Triton lowering pipeline
    //
    // This follows the Triton compiler's pass ordering:
    //   a) Triton IR → TritonGPU IR (assign tensor layouts)
    //   b) TritonGPU optimizations
    //   c) TritonGPU IR → LLVM dialect (via NVIDIA backend)
    //   d) Final LLVM dialect cleanup

    mlir::PassManager pm(&context);
    pm.enableVerifier(true);

    // ── Phase 1: Triton → TritonGPU ──────────────────────────────────
    // Upstream CUDA lowers tensor descriptors differently by architecture:
    // pre-Hopper targets do not have TMA, so descriptors are rewritten back
    // into pointer/mask based loads and stores before TritonGPU conversion.
    if (kComputeCapability / 10 < 9) {
        pm.addPass(mlir::triton::createTritonRewriteTensorDescriptorToPointer());
    }

    // Assigns blocked/sliced layouts to tensor operations
    std::string target = "cuda:" + std::to_string(kComputeCapability);
    mlir::triton::ConvertTritonToTritonGPUOptions ttgOptions;
    ttgOptions.target = target;
    ttgOptions.numWarps = num_warps;
    ttgOptions.threadsPerWarp = kThreadsPerWarp;
    ttgOptions.numCTAs = kNumCTAs;
    pm.addPass(mlir::triton::createConvertTritonToTritonGPU(ttgOptions));

    if (kComputeCapability / 10 >= 9) {
        pm.addPass(mlir::triton::nvidia_gpu::createTritonNvidiaGPUOptimizeDescriptorEncodingPass());
    }

    // Software pipelining: assign load latencies, schedule loop stages, then
    // expand the scheduled loops. `num_stages` comes from launch config /
    // autotune and must affect the compiler pipeline, not just block_dim.
    mlir::triton::gpu::TritonGPUAssignLatenciesOptions latencyOptions;
    latencyOptions.numStages = num_stages;
    pm.addPass(mlir::triton::gpu::createTritonGPUAssignLatencies(latencyOptions));
    pm.addPass(mlir::triton::gpu::createTritonGPUScheduleLoops());

    mlir::triton::gpu::TritonGPUPipelineOptions pipelineOptions;
    pipelineOptions.numStages = num_stages;
    pipelineOptions.dumpIntermediateSteps = false;
    pm.addPass(mlir::triton::gpu::createTritonGPUPipeline(pipelineOptions));

    if (kComputeCapability / 10 >= 9) {
        pm.addPass(mlir::triton::nvidia_gpu::createTritonNvidiaGPUTMALoweringPass());
    }

    // ── Phase 2: TritonGPU → LLVM dialect (NVIDIA backend) ──────────
    // Following the exact pass ordering from
    // third_party/nvidia/backend/compiler.py make_llir()

    // SCF to control flow first
    pm.addPass(mlir::createSCFToControlFlowPass());

    // Allocate shared memory (NVIDIA-specific pass)
    pm.addPass(mlir::triton::createAllocateSharedMemoryNvPass(
        kComputeCapability, kPtxVersion));

    // Allocate global scratch memory
    pm.addPass(mlir::triton::gpu::createTritonGPUGlobalScratchAllocationPass());

    // Main TritonGPU → LLVM conversion (NVIDIA backend)
    pm.addPass(mlir::triton::createConvertTritonGPUToLLVMPass(
        kComputeCapability, kPtxVersion));

    // Canonicalize the generated LLVM IR (operates on LLVMFuncOp)
    pm.addNestedPass<mlir::LLVM::LLVMFuncOp>(
        mlir::triton::gpu::createCanonicalizeLLVMIR());

    // Warp specialize → LLVM
    pm.addPass(mlir::triton::createConvertWarpSpecializeToLLVM());

    // NVGPU → LLVM
    pm.addPass(mlir::triton::createConvertNVGPUToLLVM());

    // Canonicalizer + CSE
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());

    // NVVM → LLVM
    pm.addPass(mlir::createConvertNVVMToLLVMPass());

    // Clean up unrealized conversion casts
    pm.addPass(mlir::createReconcileUnrealizedCastsPass());

    if (mlir::failed(pm.run(*module))) {
        mlir_diagnostics_os.flush();

        // Dump the module for debugging
        std::string mod_str;
        llvm::raw_string_ostream os(mod_str);
        module->print(os);

        std::string message = "Triton MLIR pass pipeline failed.";
        if (!mlir_diagnostics.empty()) {
            message += "\n\nPass diagnostics:\n" + mlir_diagnostics;
        }
        message += "\n\nModule state:\n" + mod_str;
        throw std::runtime_error(
            message);
    }

    // 4. Query shared memory size from the ttg.shared module attribute
    uint32_t shared_mem_bytes = 0;
    if (auto sharedAttr = (*module)->getAttrOfType<mlir::IntegerAttr>("ttg.shared")) {
        shared_mem_bytes = static_cast<uint32_t>(sharedAttr.getInt());
    }

    // 5. Translate MLIR (LLVM dialect) → LLVM IR
    llvm::LLVMContext llvm_ctx;
    auto llvm_module = mlir::translateModuleToLLVMIR(*module, llvm_ctx);
    if (!llvm_module) {
        throw std::runtime_error("Failed to translate MLIR to LLVM IR");
    }

    // 6. Compile LLVM IR → PTX via NVPTX backend
    llvm::Triple target_triple("nvptx64-nvidia-cuda");
    llvm_module->setTargetTriple(target_triple);

    // 6a. Link libdevice.10.bc for math intrinsics
    {
        std::vector<std::string> search_paths = {
            "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
            "/opt/cuda/nvvm/libdevice/libdevice.10.bc",
            "/home/nikhil/dev/triton-rs/triton-src/third_party/nvidia/backend/lib/libdevice.10.bc",
        };
        if (const char* env_p = std::getenv("TRITON_RS_LIBDEVICE_PATH")) {
            search_paths.insert(search_paths.begin(), env_p);
        }

        std::string libdevice_path;
        for (const auto& path : search_paths) {
            if (std::filesystem::exists(path)) {
                libdevice_path = path;
                break;
            }
        }

        if (!libdevice_path.empty()) {
            llvm::Linker linker(*llvm_module);
            llvm::SMDiagnostic err;
            std::unique_ptr<llvm::Module> libMod = llvm::parseIRFile(libdevice_path, err, llvm_ctx);
            if (libMod) {
                libMod->setTargetTriple(llvm_module->getTargetTriple());
                libMod->setDataLayout(llvm_module->getDataLayout());

                std::unordered_set<std::string> externalFns;
                for (llvm::Function &fn : libMod->functions()) {
                    if (!fn.isDeclaration()) {
                        externalFns.insert(fn.getName().str());
                    }
                }

                if (!linker.linkInModule(std::move(libMod), llvm::Linker::Flags::LinkOnlyNeeded)) {
                    // Mark linked-in functions as internal
                    for (llvm::Function &fn : llvm_module->functions()) {
                        if (externalFns.count(fn.getName().str())) {
                            fn.setLinkage(llvm::GlobalValue::InternalLinkage);
                        }
                    }
                }
            }
        }
    }

    std::string error_str;
    auto* llvm_target = llvm::TargetRegistry::lookupTarget(
        target_triple, error_str);
    if (!llvm_target) {
        throw std::runtime_error("NVPTX target not found: " + error_str);
    }

    std::string cpu = "sm_" + std::to_string(kComputeCapability);
    std::string features = "+ptx" + std::to_string(kPtxVersion);

    llvm::TargetOptions options;
    auto target_machine = std::unique_ptr<llvm::TargetMachine>(
        llvm_target->createTargetMachine(
            target_triple,
            cpu,
            features,
            options,
            llvm::Reloc::PIC_
        )
    );

    llvm_module->setDataLayout(target_machine->createDataLayout());

    llvm::SmallString<0> ptx_buf;
    llvm::raw_svector_ostream ptx_stream(ptx_buf);
    llvm::legacy::PassManager codegen_pm;
    if (target_machine->addPassesToEmitFile(
            codegen_pm, ptx_stream, nullptr,
            llvm::CodeGenFileType::AssemblyFile)) {
        throw std::runtime_error(
            "Failed to set up PTX code generation pipeline");
    }
    codegen_pm.run(*llvm_module);

    // 7. Return the CompilationResult
    CompilationResult result;
    result.ptx = rust::String(ptx_buf.data(), ptx_buf.size());
    result.shared_mem_bytes = shared_mem_bytes;
    result.kernel_name = rust::String(kernel_name.data(), kernel_name.size());
    return result;
}
