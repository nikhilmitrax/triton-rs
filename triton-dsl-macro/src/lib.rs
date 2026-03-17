//! # triton-dsl-macro
//!
//! Proc-macro crate providing `#[triton_kernel]` and `triton_module!` —
//! the front-end of the Rust-to-Triton DSL.
//!
//! - `#[triton_kernel]` parses a single kernel function (legacy).
//! - `triton_module! { ... }` parses a block of multiple functions with
//!   function composition, identifying the `#[kernel(...)]` entry point.

mod ast_walker;
mod ir_builder;
mod mlir_gen;
mod module_parser;
mod types;

use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, ItemFn};

use ast_walker::AstWalker;
use ir_builder::IRBuilder;
use mlir_gen::MlirGenerator;
use module_parser::TritonModule;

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
    eprintln!("  triton_module! — Parsed module");
    eprintln!("══════════════════════════════════════════════════════");

    eprintln!("\n── Device functions ({}) ────────────────────────────",
              module.device_fns.len());
    for (i, f) in module.device_fns.iter().enumerate() {
        eprintln!("  [{}] fn {}", i, f.sig.ident);
        let sig = &f.sig;
        eprintln!("      sig:  {}", quote!(#sig));
        eprintln!("      body: {:#?}", f.block.stmts);
    }

    eprintln!("\n── Kernel entry point ──────────────────────────────");
    let k = &module.kernel;
    eprintln!("  fn {}", k.func.sig.ident);
    let k_sig = &k.func.sig;
    eprintln!("  sig:  {}", quote!(#k_sig));
    eprintln!("  body: {:#?}", k.func.block.stmts);

    eprintln!("\n── Kernel metadata ─────────────────────────────────");
    for (key, val) in &k.meta.params {
        eprintln!("  {} = {}", key, quote!(#val));
    }
    eprintln!("════════════════════════════════════════════════════\n");

    // ── Walk the module AST and generate MLIR ───────────────────────
    let mut builder = IRBuilder::new();
    {
        let mut walker = AstWalker::new(&mut builder);

        // Walk device (helper) functions as private.
        for f in &module.device_fns {
            walker.walk_fn(f, false);
        }

        // Walk the kernel entry point as public.
        walker.walk_fn(&module.kernel.func, true);
    }

    let mlir_text = builder.finish();

    eprintln!("── Generated MLIR (via AstWalker) ──────────────────");
    eprintln!("{}", mlir_text);
    eprintln!("════════════════════════════════════════════════════\n");

    // ── Emit all functions back unchanged + MLIR constant ────────────
    let device_fns = &module.device_fns;
    let kernel_fn = &module.kernel.func;

    let expanded = quote! {
        #(#device_fns)*
        #kernel_fn

        /// Auto-generated MLIR text for this triton module.
        #[allow(dead_code)]
        const MLIR: &str = #mlir_text;
    };

    expanded.into()
}
