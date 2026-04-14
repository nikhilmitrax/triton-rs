/// build.rs — Build triton-sys: compile the C++ bridge with cxx-build
/// and link against LLVM, MLIR, Triton (object files), and CUDA.
///
/// ## Path Resolution
///
/// All paths can be overridden via environment variables. If not set,
/// defaults point to the `vendor/` directory layout created by `just build-prereqs`.
///
/// | Env Var                        | Default                          | Description                    |
/// |--------------------------------|----------------------------------|--------------------------------|
/// | `TRITON_RS_LLVM_DIR`           | `<workspace>/vendor/llvm-install`| LLVM/MLIR install prefix       |
/// | `TRITON_RS_TRITON_INSTALL_DIR` | `<workspace>/vendor/triton-install`| Triton cmake install prefix  |
/// | `TRITON_RS_TRITON_BUILD_DIR`   | `<workspace>/vendor/triton/build`| Triton cmake build directory   |
/// | `CUDA_HOME` / `CUDA_PATH`      | `/usr/local/cuda` or `/opt/cuda` | CUDA toolkit root              |
///
/// Legacy env vars (`LLVM_BUILD_DIR`, `TRITON_INSTALL_DIR`, `TRITON_SRC_DIR`) are
/// also accepted as fallbacks for backward compatibility.
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_dir = manifest_dir.parent().unwrap();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // ── Resolve paths ────────────────────────────────────────────────
    let llvm_dir = resolve_path(
        &["TRITON_RS_LLVM_DIR", "LLVM_BUILD_DIR"],
        workspace_dir.join("vendor/llvm-install"),
    );

    let triton_install = resolve_path(
        &["TRITON_RS_TRITON_INSTALL_DIR", "TRITON_INSTALL_DIR"],
        workspace_dir.join("vendor/triton-install"),
    );

    // For the Triton build dir (contains .o files), check new env var first,
    // then legacy TRITON_SRC_DIR + "/build", then default vendor path.
    let triton_build = resolve_triton_build_dir(workspace_dir);

    let cuda_home = resolve_cuda_home();

    let llvm_include = format!("{}/include", llvm_dir);
    let llvm_lib = format!("{}/lib", llvm_dir);
    let triton_include = format!("{}/include", triton_install);

    // ── Validate paths ───────────────────────────────────────────────
    validate_path(
        &llvm_include,
        "LLVM include",
        "Run `just build-prereqs` or set TRITON_RS_LLVM_DIR",
    );
    validate_path(
        &triton_include,
        "Triton install include",
        "Run `just build-prereqs` or set TRITON_RS_TRITON_INSTALL_DIR",
    );
    validate_path(
        &triton_build,
        "Triton build",
        "Run `just build-prereqs` or set TRITON_RS_TRITON_BUILD_DIR",
    );

    // ── Resolve Triton source root (for third_party includes) ────────
    // The build dir is typically <triton_src>/build, so the source root
    // is one level up. If using a custom build dir, TRITON_RS_TRITON_SRC_DIR
    // can be set explicitly.
    let triton_src = resolve_triton_src_dir(workspace_dir, &triton_build);

    // ── Build C++ bridge via cxx-build ───────────────────────────────
    let mut build = cxx_build::bridge("src/lib.rs");

    build
        .file("src/triton_bridge.cpp")
        .std("c++17")
        .include(&llvm_include)
        .include(&triton_include)
        // Triton build tree has generated tablegen headers
        .include(format!("{}/include", triton_build))
        // Third party root (so "nvidia/include/..." resolves)
        .include(format!("{}/third_party", triton_src))
        .include(format!("{}/third_party", triton_build))
        // Third party nvidia specifically
        .include(format!("{}/third_party/nvidia/include", triton_src))
        .include(format!("{}/third_party/nvidia/include", triton_build))
        .include(workspace_dir) // For "triton-sys/include/triton_bridge.h"
        .flag("-fno-rtti") // Match Triton's build flags
        .flag("-Wno-unused-parameter")
        .flag("-Wno-covered-switch-default")
        .flag("-Wno-comment");

    build.compile("triton_bridge");

    // ── Collect Triton object files into static archives ─────────────
    let triton_obj_libs = [
        // Core Triton libraries
        ("TritonAnalysis", "lib/Analysis"),
        ("TritonIR", "lib/Dialect/Triton/IR"),
        ("TritonTransforms", "lib/Dialect/Triton/Transforms"),
        ("TritonGPUIR", "lib/Dialect/TritonGPU/IR"),
        ("TritonGPUTransforms", "lib/Dialect/TritonGPU/Transforms"),
        ("TritonNvidiaGPUIR", "lib/Dialect/TritonNvidiaGPU/IR"),
        (
            "TritonNvidiaGPUTransforms",
            "lib/Dialect/TritonNvidiaGPU/Transforms",
        ),
        ("TritonToTritonGPU", "lib/Conversion/TritonToTritonGPU"),
        ("TritonGPUToLLVM", "lib/Conversion/TritonGPUToLLVM"),
        ("TritonLLVMIR", "lib/Target/LLVMIR"),
        ("TritonTools", "lib/Tools"),
        // Gluon dialect (dependency)
        ("GluonIR", "lib/Dialect/Gluon/IR"),
        ("GluonTransforms", "lib/Dialect/Gluon/Transforms"),
        // Instrument dialect (dependency)
        ("TritonInstrumentIR", "lib/Dialect/TritonInstrument/IR"),
        (
            "TritonInstrumentTransforms",
            "lib/Dialect/TritonInstrument/Transforms",
        ),
        (
            "TritonInstrumentToLLVM",
            "lib/Conversion/TritonInstrumentToLLVM",
        ),
    ];

    let third_party_obj_libs = [("f2reduce", "third_party/f2reduce")];

    let nvidia_obj_libs = [
        ("TritonNVIDIAGPUToLLVM", "lib/TritonNVIDIAGPUToLLVM"),
        ("NVGPUToLLVM", "lib/NVGPUToLLVM"),
        ("NVGPUIR", "lib/Dialect/NVGPU/IR"),
        ("NVHopperTransforms", "hopper/lib/Transforms"),
        ("NVWSIR", "lib/Dialect/NVWS/IR"),
        ("NVWSTransforms", "lib/Dialect/NVWS/Transforms"),
    ];

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());

    for (lib_name, subdir) in &triton_obj_libs {
        let obj_dir = format!("{}/{}/CMakeFiles/{}.dir", triton_build, subdir, lib_name);
        create_archive_from_objects(&ar, &out_dir, lib_name, &obj_dir);
    }

    for (lib_name, subdir) in &third_party_obj_libs {
        let obj_dir = format!("{}/{}/CMakeFiles/{}.dir", triton_build, subdir, lib_name);
        create_archive_from_objects(&ar, &out_dir, lib_name, &obj_dir);
    }

    for (lib_name, subdir) in &nvidia_obj_libs {
        let obj_dir = format!(
            "{}/third_party/nvidia/{}/CMakeFiles/{}.dir",
            triton_build, subdir, lib_name
        );
        create_archive_from_objects(&ar, &out_dir, lib_name, &obj_dir);
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());

    // ── Link: MLIR libraries ─────────────────────────────────────────
    println!("cargo:rustc-link-search=native={}", llvm_lib);

    let llvm_lib_path = Path::new(&llvm_lib);
    if let Ok(entries) = std::fs::read_dir(llvm_lib_path) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str.starts_with("libMLIR")
                && name_str.ends_with(".a")
                && !name_str.contains("Test")
                && !name_str.contains("CAPI")
                && !name_str.contains("JitRunner")
                && !name_str.contains("ExecutionEngine")
                && !name_str.contains("MlirOpt")
                && !name_str.contains("Reduce")
                && !name_str.contains("Lsp")
                && !name_str.contains("Query")
                && !name_str.contains("PluginsLib")
                && !name_str.contains("TranslateLib")
                && !name_str.contains("Plugin")
            {
                let lib = &name_str[3..name_str.len() - 2];
                println!("cargo:rustc-link-lib=static={}", lib);
            }
        }
    }

    // ── Link: LLVM libraries via llvm-config ─────────────────────────
    let llvm_config = format!("{}/bin/llvm-config", llvm_dir);
    let output = Command::new(&llvm_config)
        .args([
            "--link-static",
            "--libs",
            "core",
            "support",
            "nativecodegen",
            "nvptxcodegen",
            "target",
            "mc",
            "passes",
            "irreader",
            "analysis",
            "transformutils",
            "scalaropts",
            "instcombine",
            "codegen",
            "bitwriter",
            "bitreader",
            "asmparser",
            "mcparser",
            "binaryformat",
            "remarks",
            "demangle",
            "targetparser",
            "profiledata",
            "debuginfodwarf",
            "object",
        ])
        .output()
        .unwrap_or_else(|e| {
            panic!(
                "Failed to run llvm-config at {}. \
             Run `just build-prereqs` or set TRITON_RS_LLVM_DIR. Error: {}",
                llvm_config, e
            )
        });

    if !output.status.success() {
        panic!(
            "llvm-config failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let libs_str = String::from_utf8(output.stdout).expect("llvm-config output not utf8");
    for flag in libs_str.split_whitespace() {
        if let Some(lib) = flag.strip_prefix("-l") {
            println!("cargo:rustc-link-lib=static={}", lib);
        }
    }

    let sys_output = Command::new(&llvm_config)
        .args(["--system-libs"])
        .output()
        .expect("Failed to run llvm-config --system-libs");

    let sys_libs = String::from_utf8(sys_output.stdout).unwrap();
    for flag in sys_libs.split_whitespace() {
        if let Some(lib) = flag.strip_prefix("-l") {
            println!("cargo:rustc-link-lib=dylib={}", lib);
        }
    }

    // ── Link: CUDA libraries ─────────────────────────────────────────
    println!("cargo:rustc-link-search=native={}/lib64", cuda_home);
    println!("cargo:rustc-link-search=native={}/lib64/stubs", cuda_home);
    println!(
        "cargo:rustc-link-search=native={}/targets/x86_64-linux/lib",
        cuda_home
    );
    println!(
        "cargo:rustc-link-search=native={}/targets/x86_64-linux/lib/stubs",
        cuda_home
    );
    println!("cargo:rustc-link-lib=dylib=cuda");

    // ── Link: System libraries ───────────────────────────────────────
    println!("cargo:rustc-link-lib=dylib=stdc++");

    // ── Rebuild triggers ─────────────────────────────────────────────
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join("src/triton_bridge.cpp").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join("include/triton_bridge.h").display()
    );
    println!("cargo:rerun-if-env-changed=TRITON_RS_LLVM_DIR");
    println!("cargo:rerun-if-env-changed=TRITON_RS_TRITON_INSTALL_DIR");
    println!("cargo:rerun-if-env-changed=TRITON_RS_TRITON_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=TRITON_RS_TRITON_SRC_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    // Legacy env vars
    println!("cargo:rerun-if-env-changed=LLVM_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=TRITON_INSTALL_DIR");
    println!("cargo:rerun-if-env-changed=TRITON_SRC_DIR");
}

// ── Helper functions ─────────────────────────────────────────────────

/// Resolve a path from env vars (tried in order) with a default fallback.
fn resolve_path(env_vars: &[&str], default: PathBuf) -> String {
    for var in env_vars {
        if let Ok(val) = env::var(var) {
            let expanded = expand_tilde(&val);
            println!("cargo:warning=Using {}={}", var, expanded);
            return expanded;
        }
    }
    default.display().to_string()
}

/// Resolve the Triton CMake build directory.
fn resolve_triton_build_dir(workspace_dir: &Path) -> String {
    // 1. New env var
    if let Ok(val) = env::var("TRITON_RS_TRITON_BUILD_DIR") {
        return expand_tilde(&val);
    }
    // 2. Legacy: TRITON_SRC_DIR + "/build"
    if let Ok(val) = env::var("TRITON_SRC_DIR") {
        return format!("{}/build", expand_tilde(&val));
    }
    // 3. Default
    workspace_dir
        .join("vendor/triton/build")
        .display()
        .to_string()
}

/// Resolve the Triton source root (for third_party include paths).
fn resolve_triton_src_dir(workspace_dir: &Path, triton_build: &str) -> String {
    // 1. Explicit env var
    if let Ok(val) = env::var("TRITON_RS_TRITON_SRC_DIR") {
        return expand_tilde(&val);
    }
    // 2. Legacy env var
    if let Ok(val) = env::var("TRITON_SRC_DIR") {
        return expand_tilde(&val);
    }
    // 3. Infer: if build dir is <src>/build, src is one level up
    let build_path = Path::new(triton_build);
    if let Some(parent) = build_path.parent() {
        if parent.join("third_party").exists() {
            return parent.display().to_string();
        }
    }
    // 4. Default
    workspace_dir.join("vendor/triton").display().to_string()
}

/// Resolve CUDA home directory.
fn resolve_cuda_home() -> String {
    if let Ok(val) = env::var("CUDA_HOME") {
        return expand_tilde(&val);
    }
    if let Ok(val) = env::var("CUDA_PATH") {
        return expand_tilde(&val);
    }
    if Path::new("/usr/local/cuda").exists() {
        return "/usr/local/cuda".to_string();
    }
    if Path::new("/opt/cuda").exists() {
        return "/opt/cuda".to_string();
    }
    panic!(
        "CUDA not found. Set CUDA_HOME to your CUDA toolkit directory.\n\
         Common locations: /usr/local/cuda, /opt/cuda"
    );
}

/// Validate that a path exists, panicking with a helpful message if not.
fn validate_path(path: &str, description: &str, hint: &str) {
    assert!(
        Path::new(path).exists(),
        "\n\n{} not found at: {}\n\n  → {}\n",
        description,
        path,
        hint
    );
}

/// Expand `~` to `$HOME` at the start of a path.
fn expand_tilde(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME") {
            return format!("{}/{}", home, rest);
        }
    }
    path.to_string()
}

/// Collect all .cpp.o files from a CMake OBJECT library dir and archive them.
fn create_archive_from_objects(ar: &str, out_dir: &Path, lib_name: &str, obj_dir: &str) {
    let obj_path = Path::new(obj_dir);
    if !obj_path.exists() {
        eprintln!(
            "cargo:warning=Triton object dir not found: {} (skipping {})",
            obj_dir, lib_name
        );
        return;
    }

    let mut obj_files: Vec<PathBuf> = Vec::new();
    collect_object_files(obj_path, &mut obj_files);

    if obj_files.is_empty() {
        eprintln!(
            "cargo:warning=No object files found in {} for {}",
            obj_dir, lib_name
        );
        return;
    }

    let archive = out_dir.join(format!("lib{}.a", lib_name));

    let mut cmd = Command::new(ar);
    cmd.arg("rcs").arg(&archive);
    for obj in &obj_files {
        cmd.arg(obj);
    }

    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("Failed to run ar for {}: {}", lib_name, e));
    if !status.success() {
        panic!("ar failed for {}", lib_name);
    }

    println!("cargo:rustc-link-lib=static={}", lib_name);
}

/// Recursively collect .o files from a directory.
fn collect_object_files(dir: &Path, files: &mut Vec<PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_object_files(&path, files);
            } else if let Some(ext) = path.extension() {
                if ext == "o" {
                    files.push(path);
                }
            }
        }
    }
}
