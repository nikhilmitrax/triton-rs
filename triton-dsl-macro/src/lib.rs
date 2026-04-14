//! # triton-dsl-macro
//!
//! Proc-macro crate providing `#[kernel]` and `#[device_fn]` —
//! the front-end of the Rust-to-Triton DSL.
//!
//! - `#[kernel]` marks a function as a GPU kernel entry point and generates
//!   a launcher struct with JIT compilation and launch capabilities.
//! - `#[device_fn]` marks a function as a device-only helper that can be
//!   called from kernels or other device functions.

mod ir_mapper;
mod module_parser;

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{ItemFn, parse_macro_input};

#[proc_macro_attribute]
pub fn device_fn(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let input_fn = parse_macro_input!(item as ItemFn);
    let ast_builder_expr = ir_mapper::map_function_to_ir(&input_fn);
    let fn_name = &input_fn.sig.ident;
    let provider_name = format_ident!("__triton_ir_{}", fn_name);

    let expanded = quote! {
        // Output the original function inside an allow(dead_code) block to
        // retain rustc static typing and borrow checking!
        #[allow(dead_code)]
        #[inline(always)]
        #input_fn

        // Provide the internal AST metadata hook
        #[allow(non_camel_case_types)]
        pub struct #provider_name;

        impl ::triton_core::ir::DeviceFnProvider for #provider_name {
            fn get_triton_ir() -> ::triton_core::ir::FunctionAST {
                #ast_builder_expr
            }
        }
    };

    expanded.into()
}

#[proc_macro_attribute]
pub fn kernel(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let input_fn = parse_macro_input!(item as ItemFn);
    let ast_builder_expr = ir_mapper::map_kernel_to_ir(&input_fn);
    let fn_name = &input_fn.sig.ident;
    let launcher_name = format_ident!("{}Launcher", fn_name);

    // Extract kernel arguments
    let kernel_args = module_parser::extract_kernel_args(&input_fn.sig);
    let num_user_args = kernel_args.len();

    // We assume default grid configuration for this PoC
    let num_warps = 4i32;
    let num_stages = 3i32;

    // ── Extract const generic parameters ────────────────────────────
    let mut const_generic_defs = Vec::new(); // <const BLOCK_SIZE: i32, ...>
    let mut const_generic_uses = Vec::new(); // <BLOCK_SIZE, ...>
    for param in &input_fn.sig.generics.params {
        if let syn::GenericParam::Const(cp) = param {
            let ident = &cp.ident;
            let ty = &cp.ty;
            const_generic_defs.push(quote! { const #ident: #ty });
            const_generic_uses.push(quote! { #ident });
        }
    }

    let mut param_tokens = Vec::new();
    let mut push_tokens = Vec::new();

    for arg in kernel_args {
        match arg {
            module_parser::KernelArg::Tensor {
                name,
                elem_ty,
                is_mut,
            } => {
                if is_mut {
                    param_tokens.push(quote! { #name: &mut ::cudarc::driver::CudaSlice<#elem_ty> });
                } else {
                    param_tokens.push(quote! { #name: &::cudarc::driver::CudaSlice<#elem_ty> });
                }
                push_tokens.push(quote! { builder.arg(#name); });
            }
            module_parser::KernelArg::Scalar { name, ty } => {
                param_tokens.push(quote! { #name: #ty });
                push_tokens.push(quote! { builder.arg(&#name); });
            }
        }
    }

    // ── Build the generic launcher struct and impl ───────────────────
    // When const_generic_defs is empty, this degrades to the non-generic form.
    let expanded = quote! {
        // Output the original function inside an allow(dead_code) block
        #[allow(dead_code)]
        #[inline(always)]
        #input_fn

        // Provide the Launch structure which can be used to JIT compile the payload
        pub struct #launcher_name< #(#const_generic_defs),* >;

        impl< #(#const_generic_defs),* > #launcher_name< #(#const_generic_uses),* > {
            pub const NUM_WARPS: i32 = #num_warps;
            pub const NUM_STAGES: i32 = #num_stages;
            pub const NUM_USER_ARGS: usize = #num_user_args;
            const SCRATCH_BUF_SIZE: usize = 1024 * 1024;

            /// Build the Triton AST dynamically
            pub fn compile() -> ::triton_core::ir::KernelAST {
                #ast_builder_expr
            }

            /// Generates the dynamically compiled PTX
            pub fn compile_ptx() -> ::std::result::Result<::std::string::String, ::triton_backend::TritonError> {
                let ast = Self::compile();
                let compiler = ::triton_backend::ir_compiler::MlirCompiler::new();
                let mlir = compiler.compile(&ast);
                let cc = ::triton_backend::detect_compute_capability();

                let result = ::triton_backend::compile_triton_mlir(
                    &mlir,
                    Self::NUM_WARPS,
                    Self::NUM_STAGES,
                    cc,
                )?;
                ::std::result::Result::Ok(result.ptx)
            }

            fn count_ptx_params(ptx: &str, kernel_name: &str) -> ::std::option::Option<usize> {
                let entry_marker = ::std::format!(".entry {}", kernel_name);
                let entry_pos = ptx.find(&entry_marker)?;
                let params_start = ptx[entry_pos..].find('(')? + entry_pos;
                let params_end = ptx[params_start..].find(')')? + params_start;
                let params_block = &ptx[params_start + 1..params_end];
                ::std::option::Option::Some(params_block.matches(".param").count())
            }
            /// JIT Compiler Launch Hook
            pub fn launch(
                stream: &::std::sync::Arc<::cudarc::driver::CudaStream>,
                grid_x: u32,
                grid_y: u32,
                grid_z: u32,
                #(#param_tokens),*
            ) -> ::std::result::Result<(), ::cudarc::driver::DriverError> {
                use ::cudarc::driver::PushKernelArg as _;

                // 1. Build AST -> Generate MLIR -> Generate PTX
                let ast = Self::compile();
                let compiler = ::triton_backend::ir_compiler::MlirCompiler::new();
                let mlir = compiler.compile(&ast);
                let cc = ::triton_backend::detect_compute_capability();

                // 2. We use compile_or_get to leverage the in-memory cache
                let compiled = ::triton_backend::compile_or_get(
                    &mlir, Self::NUM_WARPS, Self::NUM_STAGES, cc
                ).map_err(|_e| ::cudarc::driver::DriverError(
                    ::cudarc::driver::sys::cudaError_enum::CUDA_ERROR_UNKNOWN
                ))?;

                // 3. Load the PTX module via cudarc
                let ptx = ::cudarc::nvrtc::Ptx::from_src(compiled.ptx.clone());
                let module = stream.context().load_module(ptx)?;
                let func = module.load_function(&compiled.kernel_name)?;

                // 4. Scratch buffer detection
                let total_ptx_params = Self::count_ptx_params(
                    &compiled.ptx, &compiled.kernel_name,
                ).unwrap_or(Self::NUM_USER_ARGS);
                let num_scratch = total_ptx_params.saturating_sub(Self::NUM_USER_ARGS);

                let mut scratch_bufs: ::std::vec::Vec<::cudarc::driver::CudaSlice<u8>> =
                    ::std::vec::Vec::with_capacity(num_scratch);
                for _i in 0..num_scratch {
                    scratch_bufs.push(stream.alloc_zeros::<u8>(Self::SCRATCH_BUF_SIZE)?);
                }

                // 5. Config and Launch
                let config = ::cudarc::driver::LaunchConfig {
                    grid_dim: (grid_x, grid_y, grid_z),
                    block_dim: (Self::NUM_WARPS as u32 * 32, 1, 1),
                    shared_mem_bytes: compiled.shared_mem_bytes,
                };

                unsafe {
                    let mut builder = stream.launch_builder(&func);
                    #(#push_tokens)*
                    for scratch in &scratch_bufs {
                        builder.arg(scratch);
                    }
                    builder.launch(config)?;
                }

                ::std::result::Result::Ok(())
            }

            /// Launch with custom `num_warps` / `num_stages` (used by autotune).
            ///
            /// Identical to [`launch`], but the warp count and pipeline stage
            /// count are provided at runtime instead of using the compiled-in
            /// defaults.
            pub fn launch_with_config(
                stream: &::std::sync::Arc<::cudarc::driver::CudaStream>,
                grid_x: u32,
                grid_y: u32,
                grid_z: u32,
                num_warps: i32,
                num_stages: i32,
                #(#param_tokens),*
            ) -> ::std::result::Result<(), ::cudarc::driver::DriverError> {
                use ::cudarc::driver::PushKernelArg as _;

                // 1. Build AST -> Generate MLIR -> Generate PTX
                let ast = Self::compile();
                let compiler = ::triton_backend::ir_compiler::MlirCompiler::new();
                let mlir = compiler.compile(&ast);
                let cc = ::triton_backend::detect_compute_capability();

                // 2. Use compile_or_get with the provided warps/stages
                let compiled = ::triton_backend::compile_or_get(
                    &mlir, num_warps, num_stages, cc
                ).map_err(|_e| ::cudarc::driver::DriverError(
                    ::cudarc::driver::sys::cudaError_enum::CUDA_ERROR_UNKNOWN
                ))?;

                // 3. Load the PTX module via cudarc
                let ptx = ::cudarc::nvrtc::Ptx::from_src(compiled.ptx.clone());
                let module = stream.context().load_module(ptx)?;
                let func = module.load_function(&compiled.kernel_name)?;

                // 4. Scratch buffer detection
                let total_ptx_params = Self::count_ptx_params(
                    &compiled.ptx, &compiled.kernel_name,
                ).unwrap_or(Self::NUM_USER_ARGS);
                let num_scratch = total_ptx_params.saturating_sub(Self::NUM_USER_ARGS);

                let mut scratch_bufs: ::std::vec::Vec<::cudarc::driver::CudaSlice<u8>> =
                    ::std::vec::Vec::with_capacity(num_scratch);
                for _i in 0..num_scratch {
                    scratch_bufs.push(stream.alloc_zeros::<u8>(Self::SCRATCH_BUF_SIZE)?);
                }

                // 5. Config and Launch — uses provided num_warps for block_dim
                let config = ::cudarc::driver::LaunchConfig {
                    grid_dim: (grid_x, grid_y, grid_z),
                    block_dim: (num_warps as u32 * 32, 1, 1),
                    shared_mem_bytes: compiled.shared_mem_bytes,
                };

                unsafe {
                    let mut builder = stream.launch_builder(&func);
                    #(#push_tokens)*
                    for scratch in &scratch_bufs {
                        builder.arg(scratch);
                    }
                    builder.launch(config)?;
                }

                ::std::result::Result::Ok(())
            }
        }
    };

    expanded.into()
}
