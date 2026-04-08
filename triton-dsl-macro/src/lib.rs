//! # triton-dsl-macro
//!
//! Proc-macro crate providing `#[triton_kernel]`, `triton_module!`, and `triton_device!` —
//! the front-end of the Rust-to-Triton DSL.
//!
//! - `#[triton_kernel]` parses a single kernel function (legacy).
//! - `triton_module! { ... }` parses a block of multiple functions with
//!   function composition, identifying the `#[kernel(...)]` entry point(s).
//! - `triton_device! { ... }` defines device-only helper functions that
//!   can be imported by `triton_module!` via `#[use_triton(crate::path)]`.

mod ast_walker;
mod ir_builder;
mod mlir_gen;
mod module_parser;
mod types;

use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, ItemFn};

use std::collections::HashMap;

use ast_walker::AstWalker;
use ir_builder::IRBuilder;
use mlir_gen::MlirGenerator;
use module_parser::{TritonModule, TritonDevice};

/// Attribute macro that inspects a Triton kernel function.
///
/// At compile time it:
/// 1. Extracts and prints the function signature (name, parameters, types).
/// 2. Prints the full `syn` AST of the function body statements.
/// 3. Re-emits the original function unchanged.
///
/// # Example
///
/// ```rust,ignore
/// use triton_dsl_macro::triton_kernel;
/// use triton_core::{Tensor, triton};
///
/// #[triton_kernel]
/// fn add_vectors(a: &Tensor, b: &Tensor, c: &mut Tensor, N: usize) {
///     let pid = triton::program_id(0);
///     let offset = pid * 128;
///     let mask = offset < N;
///     let a_val = triton::load(a + offset, mask);
///     let b_val = triton::load(b + offset, mask);
///     let res = a_val + b_val;
///     triton::store(c + offset, res, mask);
/// }
/// ```
#[proc_macro_attribute]
pub fn triton_kernel(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let input_fn = parse_macro_input!(item as ItemFn);

    // ── 1. Extract and print function signature ──────────────────────
    let fn_name = &input_fn.sig.ident;
    eprintln!("══════════════════════════════════════════════════════");
    eprintln!("  #[triton_kernel] — Parsing kernel: {}", fn_name);
    eprintln!("══════════════════════════════════════════════════════");

    eprintln!("\n── Function signature ──────────────────────────────");
    eprintln!("  Name: {}", fn_name);
    eprintln!("  Parameters:");

    for (i, arg) in input_fn.sig.inputs.iter().enumerate() {
        match arg {
            syn::FnArg::Typed(pat_type) => {
                let pat = &pat_type.pat;
                let ty = &pat_type.ty;
                eprintln!("    [{}] {} : {}", i, quote!(#pat), quote!(#ty));
            }
            syn::FnArg::Receiver(r) => {
                eprintln!("    [{}] self ({})", i, quote!(#r));
            }
        }
    }

    if let syn::ReturnType::Type(_, ty) = &input_fn.sig.output {
        eprintln!("  Return type: {}", quote!(#ty));
    } else {
        eprintln!("  Return type: ()");
    }

    // ── 2. Extract and print the block statements ────────────────────
    let stmts = &input_fn.block.stmts;

    eprintln!("\n── Block statements (syn AST) ──────────────────────");
    eprintln!("{:#?}", stmts);
    eprintln!("════════════════════════════════════════════════════\n");

    // ── 3. Generate MLIR text from the AST ───────────────────────────
    let mlir_text = MlirGenerator::new(&input_fn).generate();

    eprintln!("── Generated MLIR ──────────────────────────────────");
    eprintln!("{}", mlir_text);
    eprintln!("════════════════════════════════════════════════════\n");

    // ── 4. Emit the original function + MLIR constant ────────────────
    let expanded = quote! {
        #input_fn

        /// Auto-generated MLIR text for the kernel above.
        #[allow(dead_code)]
        const MLIR: &str = #mlir_text;
    };

    expanded.into()
}

// ═══════════════════════════════════════════════════════════════════════
// triton_module! — multi-function block macro with composition support
// ═══════════════════════════════════════════════════════════════════════

/// Block macro that parses multiple Rust functions as a Triton module.
///
/// One function must be annotated `#[kernel(...)]` to mark it as the
/// GPU entry point. The rest are device-only helper functions that the
/// kernel may call.
///
/// # Example
///
/// ```rust,ignore
/// use triton_dsl_macro::triton_module;
///
/// triton_module! {
///     fn relu(x: f32) -> f32 {
///         if x > 0.0 { x } else { 0.0 }
///     }
///
///     #[kernel(BLOCK_SIZE = 128)]
///     fn my_kernel(a: &Tensor, b: &mut Tensor) {
///         let pid = triton::program_id(0);
///     }
/// }
/// ```
#[proc_macro]
pub fn triton_module(input: TokenStream) -> TokenStream {
    let module = parse_macro_input!(input as TritonModule);

    // ── Debug output at compile time ─────────────────────────────────
    eprintln!("══════════════════════════════════════════════════════");
    eprintln!("  triton_module! — Parsed module ({} kernel(s))",
              module.kernels.len());
    eprintln!("══════════════════════════════════════════════════════");

    eprintln!("\n── Device functions ({}) ────────────────────────────",
              module.device_fns.len());
    for (i, f) in module.device_fns.iter().enumerate() {
        eprintln!("  [{}] fn {}", i, f.sig.ident);
        let sig = &f.sig;
        eprintln!("      sig:  {}", quote!(#sig));
        eprintln!("      body: {:#?}", f.block.stmts);
    }

    for (ki, k) in module.kernels.iter().enumerate() {
        eprintln!("\n── Kernel entry point [{}] ──────────────────────────", ki);
        eprintln!("  fn {}", k.func.sig.ident);
        let k_sig = &k.func.sig;
        eprintln!("  sig:  {}", quote!(#k_sig));
        eprintln!("  body: {:#?}", k.func.block.stmts);

        eprintln!("\n── Kernel metadata [{}] ─────────────────────────────", ki);
        for (key, val) in &k.meta.params {
            eprintln!("  {} = {}", key, quote!(#val));
        }
    }
    eprintln!("════════════════════════════════════════════════════\n");

    // ── Extract #[use_triton(...)] imports ───────────────────────────
    let mut module = module; // take ownership for mutation
    let import_paths = extract_use_triton_attrs(&mut module.kernels);
    let device_mlir = if !import_paths.is_empty() {
        eprintln!("── use_triton imports: {:?} ──", import_paths);
        load_device_mlir(&import_paths)
    } else {
        String::new()
    };

    // ── Walk the module AST and generate MLIR ───────────────────────
    let mut builder = IRBuilder::new();
    {
        let empty_constants = HashMap::new();
        let mut walker = AstWalker::new(&mut builder, empty_constants.clone());

        // Walk device (helper) functions as private (no constants).
        for f in &module.device_fns {
            walker.walk_fn(f, false);
        }

        // Walk each kernel entry point as public (with its own constants).
        for kernel in &module.kernels {
            walker.constants = kernel.meta.params.clone();
            walker.walk_fn(&kernel.func, true);
        }
    }

    let mut mlir_text = builder.finish();

    // ── Inject imported device function MLIR ────────────────────────
    // Insert the device function definitions right after `module {`.
    if !device_mlir.is_empty() {
        mlir_text = mlir_text.replacen(
            "module {\n",
            &format!("module {{\n{}\n", device_mlir),
            1,
        );
    }

    eprintln!("── Generated MLIR (via AstWalker) ──────────────────");
    eprintln!("{}", mlir_text);
    eprintln!("════════════════════════════════════════════════════\n");

    // ── Emit all functions back + MLIR constant ────────────────────────
    //
    // For each kernel function we inject `const` definitions for each
    // `#[kernel(...)]` parameter so that symbolic names like `BLOCK_SIZE`
    // are valid Rust identifiers in the re-emitted body.
    let device_fns = &module.device_fns;

    // Reserved meta-only params that are NOT user constants.
    let meta_only: std::collections::HashSet<&str> =
        ["num_warps", "num_stages"].iter().copied().collect();

    // Build kernel function tokens (with injected const definitions).
    let mut kernel_fn_tokens: Vec<syn::ItemFn> = Vec::new();
    for kernel in &module.kernels {
        let mut kernel_fn = kernel.func.clone();

        // Build `const NAME: TYPE = VALUE;` statements for each user constant.
        let mut const_stmts: Vec<syn::Stmt> = Vec::new();
        for (name, lit) in &kernel.meta.params {
            if meta_only.contains(name.as_str()) {
                continue;
            }
            let ident = syn::Ident::new(name, proc_macro2::Span::call_site());
            let stmt: syn::Stmt = match lit {
                syn::Lit::Int(int_lit) => {
                    let val: i32 = int_lit.base10_parse().unwrap_or(0);
                    syn::parse_quote! {
                        #[allow(non_snake_case, dead_code)]
                        const #ident: i32 = #val;
                    }
                }
                syn::Lit::Float(float_lit) => {
                    let val: f32 = float_lit.base10_parse().unwrap_or(0.0);
                    syn::parse_quote! {
                        #[allow(non_snake_case, dead_code)]
                        const #ident: f32 = #val;
                    }
                }
                _ => continue,
            };
            const_stmts.push(stmt);
        }

        // Prepend const definitions to the kernel function body.
        let original_stmts = kernel_fn.block.stmts.clone();
        kernel_fn.block.stmts = const_stmts;
        kernel_fn.block.stmts.extend(original_stmts);

        kernel_fn_tokens.push(kernel_fn);
    }

    // Use the first kernel's metadata for backward-compatible module-level
    // constants (MLIR, NUM_WARPS, NUM_STAGES).
    let first_kernel = &module.kernels[0];
    let num_warps = first_kernel.meta.num_warps() as i32;
    let num_stages = first_kernel.meta.num_stages() as i32;

    // ── Generate a launcher struct per kernel ────────────────────────────
    let launcher_tokens: Vec<proc_macro2::TokenStream> = module
        .kernels
        .iter()
        .map(|k| module_parser::generate_single_launcher_tokens(k, &mlir_text))
        .collect();

    let expanded = quote! {
        #(#device_fns)*
        #(#kernel_fn_tokens)*

        /// Auto-generated MLIR text for this triton module.
        #[allow(dead_code)]
        const MLIR: &str = #mlir_text;

        /// Number of warps configured for the first kernel (from `#[kernel(...)]`).
        #[allow(dead_code)]
        const NUM_WARPS: i32 = #num_warps;

        /// Number of pipeline stages configured for the first kernel (from `#[kernel(...)]`).
        #[allow(dead_code)]
        const NUM_STAGES: i32 = #num_stages;

        #(#launcher_tokens)*
    };

    expanded.into()
}

// ═══════════════════════════════════════════════════════════════════════
// #[use_triton] helper — reads cached device MLIR from $OUT_DIR
// ═══════════════════════════════════════════════════════════════════════

/// Extract `#[use_triton(crate::path::to::module)]` attributes from the
/// first kernel's attributes (or any function's attributes).
///
/// Returns a list of module path strings and strips the attributes.
fn extract_use_triton_attrs(kernels: &mut [module_parser::KernelFunction]) -> Vec<String> {
    let mut paths = Vec::new();

    for kernel in kernels.iter_mut() {
        let mut to_remove = Vec::new();
        for (i, attr) in kernel.func.attrs.iter().enumerate() {
            if attr.path().is_ident("use_triton") {
                // Parse the attribute argument as a path.
                if let Ok(meta) = attr.meta.require_list() {
                    let path_str = meta.tokens.to_string().replace(' ', "");
                    paths.push(path_str);
                    to_remove.push(i);
                }
            }
        }
        // Remove in reverse order to preserve indices.
        for i in to_remove.into_iter().rev() {
            kernel.func.attrs.remove(i);
        }
    }

    paths
}

/// Read device function MLIR from cached files in `$OUT_DIR` and return
/// the concatenated MLIR text (just the function definitions, no module wrapper).
///
/// Tries three strategies:
/// 1. Module-path-keyed file (e.g. `crate_device_activations.mlir`)
/// 2. Last segment as function name (e.g. `silu.mlir`)
/// 3. Scan all `.mlir` files in the cache directory
fn load_device_mlir(import_paths: &[String]) -> String {
    let out_dir = std::env::var("OUT_DIR").unwrap_or_default();
    let cache_dir = format!("{}/triton_device", out_dir);
    let mut device_mlir = String::new();

    for path in import_paths {
        // Strategy 1: module-path-keyed file
        let cache_path = module_parser::device_mlir_cache_path(path, &out_dir);
        if let Ok(mlir) = std::fs::read_to_string(&cache_path) {
            eprintln!("── use_triton: loaded device MLIR from {} ──", cache_path);
            device_mlir.push_str(&mlir);
            device_mlir.push('\n');
            continue;
        }

        // Strategy 2: last segment as function name
        let last_segment = path.rsplit("::").next().unwrap_or(path);
        let fn_path = format!("{}/{}.mlir", cache_dir, last_segment);
        if let Ok(mlir) = std::fs::read_to_string(&fn_path) {
            eprintln!("── use_triton: loaded device MLIR from {} ──", fn_path);
            device_mlir.push_str(&mlir);
            device_mlir.push('\n');
            continue;
        }

        eprintln!("── use_triton: WARNING — could not find MLIR for '{}' ──", path);
        eprintln!("   Tried: {}", cache_path);
        eprintln!("   Tried: {}", fn_path);
        eprintln!("   Ensure the crate containing `triton_device!` for '{}' is compiled first.", path);
    }

    device_mlir
}

// ═══════════════════════════════════════════════════════════════════════
// triton_device! — device function library macro
// ═══════════════════════════════════════════════════════════════════════

/// Block macro that defines device-only helper functions for Triton.
///
/// These functions are walked through `AstWalker` to generate MLIR,
/// which is cached to `$OUT_DIR/triton_device/` for consumption by
/// `triton_module!` via `#[use_triton(crate::path)]`.
///
/// Optional `#[constants(BLOCK_M = 64)]` attribute injects compile-time
/// constants (available both to Rust type-checking and MLIR generation).
///
/// # Example
///
/// ```rust,ignore
/// use triton_dsl_macro::triton_device;
/// use triton_core::{Tensor, triton};
///
/// triton_device! {
///     fn silu(x: Tensor<f32>) -> Tensor<f32> {
///         x * triton::sigmoid(x)
///     }
/// }
/// ```
#[proc_macro]
pub fn triton_device(input: TokenStream) -> TokenStream {
    let device = parse_macro_input!(input as TritonDevice);

    // ── Debug output at compile time ─────────────────────────────────
    eprintln!("══════════════════════════════════════════════════════");
    eprintln!("  triton_device! — Parsed {} device function(s)",
              device.device_fns.len());
    eprintln!("══════════════════════════════════════════════════════");

    for (i, f) in device.device_fns.iter().enumerate() {
        eprintln!("  [{}] fn {}", i, f.sig.ident);
    }
    if !device.constants.is_empty() {
        eprintln!("  constants: {:?}", device.constants.keys().collect::<Vec<_>>());
    }

    // ── Walk device functions and generate MLIR ──────────────────────
    let mut builder = IRBuilder::new();
    {
        let mut walker = AstWalker::new(&mut builder, device.constants.clone());
        for f in &device.device_fns {
            walker.walk_fn(f, false);
        }
    }
    let mlir_text = builder.finish();

    eprintln!("── Generated device MLIR ────────────────────────────");
    eprintln!("{}", mlir_text);
    eprintln!("════════════════════════════════════════════════════\n");

    // ── Extract just the function bodies (strip module { ... } wrapper) ──
    // The MLIR text looks like:
    //   module {
    //     tt.func private @silu(...) {
    //       ...
    //     }
    //   }
    // We want just the tt.func definitions for inclusion in other modules.
    let device_fn_mlir = extract_func_bodies(&mlir_text);

    // ── Write to $OUT_DIR for consumption by #[use_triton] ────────────
    if let Ok(out_dir) = std::env::var("OUT_DIR") {
        // Compute a cache path. For now we derive from the first fn name.
        // In practice, the consumer uses the Rust module path.
        // We write to multiple paths: one per function name and one for
        // the module (via the source file name from the span, if available).
        let cache_dir = format!("{}/triton_device", out_dir);
        let _ = std::fs::create_dir_all(&cache_dir);

        // Write individual function MLIR files.
        for f in &device.device_fns {
            let fn_name = f.sig.ident.to_string();
            let fn_path = format!("{}/{}.mlir", cache_dir, fn_name);
            eprintln!("  Writing device fn MLIR to: {}", fn_path);
            let _ = std::fs::write(&fn_path, &device_fn_mlir);
        }
    }

    // ── Emit Rust functions with injected constants ──────────────────
    // Reserved meta-only params.
    let meta_only: std::collections::HashSet<&str> =
        ["num_warps", "num_stages"].iter().copied().collect();

    let mut fn_tokens: Vec<syn::ItemFn> = Vec::new();
    for f in &device.device_fns {
        let mut func = f.clone();

        // Inject const definitions for constants.
        let mut const_stmts: Vec<syn::Stmt> = Vec::new();
        for (name, lit) in &device.constants {
            if meta_only.contains(name.as_str()) {
                continue;
            }
            let ident = syn::Ident::new(name, proc_macro2::Span::call_site());
            let stmt: syn::Stmt = match lit {
                syn::Lit::Int(int_lit) => {
                    let val: i32 = int_lit.base10_parse().unwrap_or(0);
                    syn::parse_quote! {
                        #[allow(non_snake_case, dead_code)]
                        const #ident: i32 = #val;
                    }
                }
                syn::Lit::Float(float_lit) => {
                    let val: f32 = float_lit.base10_parse().unwrap_or(0.0);
                    syn::parse_quote! {
                        #[allow(non_snake_case, dead_code)]
                        const #ident: f32 = #val;
                    }
                }
                _ => continue,
            };
            const_stmts.push(stmt);
        }

        if !const_stmts.is_empty() {
            let original_stmts = func.block.stmts.clone();
            func.block.stmts = const_stmts;
            func.block.stmts.extend(original_stmts);
        }

        fn_tokens.push(func);
    }

    let expanded = quote! {
        #(#fn_tokens)*

        /// Auto-generated MLIR text for these device functions.
        #[allow(dead_code)]
        const DEVICE_MLIR: &str = #device_fn_mlir;
    };

    expanded.into()
}

/// Extract function bodies from a complete MLIR module string.
///
/// Strips the `module { ... }\n` wrapper and returns just the
/// indented `tt.func` definitions.
fn extract_func_bodies(mlir_text: &str) -> String {
    let lines: Vec<&str> = mlir_text.lines().collect();
    let mut result = Vec::new();
    let mut inside = false;

    for line in &lines {
        let trimmed = line.trim();
        if trimmed == "module {" {
            inside = true;
            continue;
        }
        if trimmed == "}" && inside {
            // End of module — stop.
            break;
        }
        if inside {
            result.push(*line);
        }
    }

    result.join("\n")
}
