//! # module_parser
//!
//! Parsing support for `triton_module!` — a block of multiple Rust functions
//! where one is annotated `#[kernel(...)]` to mark it as the GPU entry point
//! and the rest are private device-only helper functions.

use std::collections::HashMap;

use syn::parse::{Parse, ParseStream};
use syn::{Attribute, ItemFn, Lit, Result};

// ── Kernel metadata ──────────────────────────────────────────────────

/// Metadata extracted from the `#[kernel(...)]` attribute.
///
/// For example, `#[kernel(BLOCK_SIZE = 128, NUM_WARPS = 4)]` produces
/// a map `{ "BLOCK_SIZE": Lit::Int(128), "NUM_WARPS": Lit::Int(4) }`.
#[derive(Debug)]
pub struct KernelMeta {
    pub params: HashMap<String, Lit>,
}

impl KernelMeta {
    /// Parse the token stream inside `#[kernel(...)]`.
    ///
    /// Expects a comma-separated list of `IDENT = LITERAL` pairs.
    fn from_attr(attr: &Attribute) -> Result<Self> {
        let mut params = HashMap::new();

        // Parse the `(KEY = VALUE, ...)` content from the attribute.
        attr.parse_nested_meta(|meta| {
            let key = meta
                .path
                .get_ident()
                .ok_or_else(|| meta.error("expected identifier"))?
                .to_string();

            // Expect `=` followed by a literal value.
            let value: Lit = meta.value()?.parse()?;
            params.insert(key, value);
            Ok(())
        })?;

        Ok(Self { params })
    }

    /// Number of warps to use for this kernel.
    /// Defaults to 4 if not specified in `#[kernel(...)]`.
    pub fn num_warps(&self) -> i64 {
        self.get_int_param("num_warps", 4)
    }

    /// Number of pipeline stages for software pipelining.
    /// Defaults to 3 if not specified in `#[kernel(...)]`.
    pub fn num_stages(&self) -> i64 {
        self.get_int_param("num_stages", 3)
    }

    /// Look up an integer parameter by name, returning `default` if absent.
    fn get_int_param(&self, key: &str, default: i64) -> i64 {
        match self.params.get(key) {
            Some(Lit::Int(lit)) => lit.base10_parse::<i64>().unwrap_or(default),
            _ => default,
        }
    }
}

// ── Kernel function ──────────────────────────────────────────────────

/// A kernel entry-point function together with its metadata.
#[derive(Debug)]
pub struct KernelFunction {
    /// The parsed function item (with the `#[kernel]` attribute stripped).
    pub func: ItemFn,
    /// Metadata extracted from the `#[kernel(...)]` attribute.
    pub meta: KernelMeta,
}

// ── TritonModule ─────────────────────────────────────────────────────

/// A parsed `triton_module! { ... }` block.
///
/// Contains zero or more device-only helper functions and one or more
/// kernel entry points annotated with `#[kernel(...)]`.
#[derive(Debug)]
pub struct TritonModule {
    /// Helper functions callable from the kernel (device-only, no `#[kernel]`).
    pub device_fns: Vec<ItemFn>,
    /// One or more `#[kernel(...)]` entry points.
    pub kernels: Vec<KernelFunction>,
}

impl Parse for TritonModule {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut device_fns = Vec::new();
        let mut kernels = Vec::new();

        // Parse successive `fn` items until the input stream is exhausted.
        while !input.is_empty() {
            let mut func: ItemFn = input.parse()?;

            // Look for a `#[kernel(...)]` attribute on this function.
            if let Some(pos) = find_kernel_attr(&func.attrs) {
                // Extract metadata from the attribute and strip it.
                let attr = func.attrs.remove(pos);
                let meta = KernelMeta::from_attr(&attr)?;

                kernels.push(KernelFunction { func, meta });
            } else {
                device_fns.push(func);
            }
        }

        if kernels.is_empty() {
            return Err(input.error(
                "triton_module! requires at least one function annotated with \
                 #[kernel(...)]; none found",
            ));
        }

        Ok(TritonModule { device_fns, kernels })
    }
}

// ── Launcher code generation ─────────────────────────────────────────

/// A single parameter in the kernel's launch signature.
#[derive(Debug, Clone)]
pub enum KernelArg {
    /// A tensor parameter: `&Tensor<f32>` or `&mut Tensor<f32>`.
    Tensor {
        name: syn::Ident,
        /// The element type token (e.g. `f32`, `f16`, `i32`).
        elem_ty: syn::Type,
        /// `true` for `&mut Tensor<T>`, `false` for `&Tensor<T>`.
        is_mut: bool,
    },
    /// A scalar parameter passed through unchanged (e.g. `N: i32`).
    Scalar {
        name: syn::Ident,
        ty: syn::Type,
    },
}

/// Extract launch-signature arguments from the kernel's `syn::Signature`.
///
/// Maps `&Tensor<T>` → `KernelArg::Tensor { is_mut: false }`,
///       `&mut Tensor<T>` → `KernelArg::Tensor { is_mut: true }`,
///       everything else → `KernelArg::Scalar`.
pub fn extract_kernel_args(sig: &syn::Signature) -> Vec<KernelArg> {
    let mut args = Vec::new();

    for fn_arg in &sig.inputs {
        let syn::FnArg::Typed(pat_type) = fn_arg else {
            continue;
        };

        // Extract the parameter name.
        let name = match pat_type.pat.as_ref() {
            syn::Pat::Ident(pat_ident) => pat_ident.ident.clone(),
            _ => continue,
        };

        // Try to interpret as `&Tensor<T>` or `&mut Tensor<T>`.
        if let Some(arg) = try_parse_tensor_arg(&name, &pat_type.ty) {
            args.push(arg);
        } else {
            args.push(KernelArg::Scalar {
                name,
                ty: (*pat_type.ty).clone(),
            });
        }
    }

    args
}

/// Attempt to parse a type as `&Tensor<T>` or `&mut Tensor<T>`.
fn try_parse_tensor_arg(name: &syn::Ident, ty: &syn::Type) -> Option<KernelArg> {
    // Must be a reference type.
    let syn::Type::Reference(type_ref) = ty else {
        return None;
    };

    let is_mut = type_ref.mutability.is_some();
    let inner = type_ref.elem.as_ref();

    // Inner must be a path type whose last segment is `Tensor`.
    let syn::Type::Path(type_path) = inner else {
        return None;
    };

    let last_seg = type_path.path.segments.last()?;
    if last_seg.ident != "Tensor" {
        return None;
    }

    // Extract the generic type parameter, default to `f32`.
    let elem_ty: syn::Type = match &last_seg.arguments {
        syn::PathArguments::AngleBracketed(ab) => {
            ab.args.first().and_then(|ga| {
                if let syn::GenericArgument::Type(t) = ga {
                    Some(t.clone())
                } else {
                    None
                }
            }).unwrap_or_else(|| syn::parse_quote!(f32))
        }
        _ => syn::parse_quote!(f32),
    };

    Some(KernelArg::Tensor {
        name: name.clone(),
        elem_ty,
        is_mut,
    })
}

/// Convert a `snake_case` identifier to `PascalCase`.
///
/// `matmul_bias` → `MatmulBias`, `add_vectors` → `AddVectors`.
fn snake_to_pascal(s: &str) -> String {
    s.split('_')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(c) => {
                    let upper: String = c.to_uppercase().collect();
                    upper + chars.as_str()
                }
                None => String::new(),
            }
        })
        .collect()
}

/// Generate the `quote!` token stream for the launcher struct.
///
/// Produces a struct like `pub struct MatmulBiasLauncher;` with
/// associated constants, inspection methods, and the full launch body.
/// Generate the `quote!` token stream for a single launcher struct.
///
/// Called once per `#[kernel]` function. Each kernel gets its own
/// launcher struct sharing the same MLIR module.
pub fn generate_single_launcher_tokens(
    kernel: &KernelFunction,
    mlir_text: &str,
) -> proc_macro2::TokenStream {
    let kernel_fn = &kernel.func;
    let fn_name = &kernel_fn.sig.ident;
    let num_warps = kernel.meta.num_warps() as i32;
    let num_stages = kernel.meta.num_stages() as i32;

    // Struct name: snake_case → PascalCase + "Launcher"
    let struct_name_str = format!("{}Launcher", snake_to_pascal(&fn_name.to_string()));
    let struct_ident = syn::Ident::new(&struct_name_str, fn_name.span());

    // Build launch signature parameters and arg-push lines from the kernel args.
    let kernel_args = extract_kernel_args(&kernel_fn.sig);
    let num_user_args = kernel_args.len();
    let launch_params = build_launch_params(&kernel_args);
    let arg_push_lines = build_arg_push_lines(&kernel_args);

    quote::quote! {
        /// Auto-generated launcher struct for the kernel.
        pub struct #struct_ident;

        impl #struct_ident {
            /// MLIR source text for this kernel module.
            pub const MLIR: &'static str = #mlir_text;

            /// Number of warps configured via `#[kernel(...)]`.
            pub const NUM_WARPS: i32 = #num_warps;

            /// Number of software-pipeline stages configured via `#[kernel(...)]`.
            pub const NUM_STAGES: i32 = #num_stages;

            /// Number of user-visible kernel parameters (excludes compiler-appended scratch buffers).
            pub const NUM_USER_ARGS: usize = #num_user_args;

            /// Scratch buffer size in bytes (1 MiB per buffer).
            const SCRATCH_BUF_SIZE: usize = 1024 * 1024;

            /// Compile (or retrieve from cache) the PTX for this kernel.
            pub fn compile_ptx()
                -> ::std::result::Result<::std::string::String, ::triton_backend::TritonCompileError>
            {
                let cc = ::triton_backend::detect_compute_capability();
                let result = ::triton_backend::compile_or_get(
                    Self::MLIR,
                    Self::NUM_WARPS,
                    Self::NUM_STAGES,
                    cc,
                )?;
                ::std::result::Result::Ok(result.ptx)
            }

            /// Compile (or retrieve from cache) and return the shared memory size in bytes.
            pub fn get_shared_memory_size()
                -> ::std::result::Result<u32, ::triton_backend::TritonCompileError>
            {
                let cc = ::triton_backend::detect_compute_capability();
                let result = ::triton_backend::compile_or_get(
                    Self::MLIR,
                    Self::NUM_WARPS,
                    Self::NUM_STAGES,
                    cc,
                )?;
                ::std::result::Result::Ok(result.shared_mem_bytes)
            }

            /// Count the total number of `.param` entries in the PTX `.entry` block.
            ///
            /// The Triton compiler may append extra "scratch buffer" parameters beyond
            /// the user-visible kernel parameters. This method detects them by parsing
            /// the PTX assembly text.
            fn count_ptx_params(ptx: &str, kernel_name: &str) -> ::std::option::Option<usize> {
                let entry_marker = ::std::format!(".entry {}", kernel_name);
                let entry_pos = ptx.find(&entry_marker)?;
                let params_start = ptx[entry_pos..].find('(')? + entry_pos;
                let params_end = ptx[params_start..].find(')')? + params_start;
                let params_block = &ptx[params_start + 1..params_end];
                ::std::option::Option::Some(params_block.matches(".param").count())
            }

            /// Launch this kernel on the given stream with the specified grid dimensions.
            ///
            /// Performs the full compile → load → scratch-detect → allocate → launch
            /// sequence. Compilation results are cached by `compile_or_get`, but the
            /// PTX module is loaded fresh each call (cudarc does not cache modules).
            ///
            /// # Safety contract
            ///
            /// The `unsafe` block is required by cudarc's launch API. The generated
            /// code ensures type-safe argument ordering at compile time. Scratch
            /// buffers are allocated as zeroed `u8` slices and appended in order.
            ///
            /// # Errors
            ///
            /// Returns `DriverError` if compilation, module loading, memory
            /// allocation, or kernel launch fails.
            pub fn launch(
                stream: &::std::sync::Arc<::cudarc::driver::CudaStream>,
                grid_x: u32,
                grid_y: u32,
                grid_z: u32,
                #(#launch_params),*
            ) -> ::std::result::Result<(), ::cudarc::driver::DriverError> {
                // Bring the PushKernelArg trait into scope so `builder.arg(...)` works.
                use ::cudarc::driver::PushKernelArg as _;
                // ── 1. Compile MLIR → PTX (cached) ──────────────────────────
                let cc = ::triton_backend::detect_compute_capability();
                let compiled = ::triton_backend::compile_or_get(
                    Self::MLIR,
                    Self::NUM_WARPS,
                    Self::NUM_STAGES,
                    cc,
                ).map_err(|_e| ::cudarc::driver::DriverError(
                    ::cudarc::driver::sys::cudaError_enum::CUDA_ERROR_UNKNOWN,
                ))?;

                // ── 2. Load the PTX module and retrieve the kernel function ─
                let ptx = ::cudarc::nvrtc::Ptx::from_src(compiled.ptx.clone());
                let module = stream.context().load_module(ptx)?;
                let func = module.load_function(&compiled.kernel_name)?;

                // ── 3. Detect scratch buffer parameters ─────────────────────
                //
                // The Triton compiler may append extra pointer parameters for
                // scratch memory beyond the user-defined kernel arguments.
                // We detect them by counting `.param` entries in the PTX.
                let total_ptx_params = Self::count_ptx_params(
                    &compiled.ptx, &compiled.kernel_name,
                ).unwrap_or(Self::NUM_USER_ARGS);
                let num_scratch = total_ptx_params.saturating_sub(Self::NUM_USER_ARGS);

                // ── 4. Allocate scratch buffers (1 MiB each, zeroed) ────────
                let mut scratch_bufs: ::std::vec::Vec<::cudarc::driver::CudaSlice<u8>> =
                    ::std::vec::Vec::with_capacity(num_scratch);
                for _i in 0..num_scratch {
                    scratch_bufs.push(stream.alloc_zeros::<u8>(Self::SCRATCH_BUF_SIZE)?);
                }

                // ── 5. Configure launch parameters ──────────────────────────
                let config = ::cudarc::driver::LaunchConfig {
                    grid_dim: (grid_x, grid_y, grid_z),
                    block_dim: (Self::NUM_WARPS as u32 * 32, 1, 1),
                    shared_mem_bytes: compiled.shared_mem_bytes,
                };

                // ── 6. Build arguments and launch ───────────────────────────
                //
                // User arguments are pushed in the exact order they appear in
                // the kernel signature (generated at macro-expansion time).
                // Scratch buffers are appended afterwards in a runtime loop.
                //
                // SAFETY: The argument types and order are guaranteed correct
                // by the macro's type mapping from the kernel signature.
                // Scratch buffers are valid device allocations of sufficient
                // size. The kernel is launched asynchronously on `stream`.
                unsafe {
                    let mut builder = stream.launch_builder(&func);
                    #(#arg_push_lines)*
                    for scratch in &scratch_bufs {
                        builder.arg(scratch);
                    }
                    builder.launch(config)?;
                }

                ::std::result::Result::Ok(())
            }
        }
    }
}

/// Build the `quote!` token list for the launch method's kernel-specific parameters.
fn build_launch_params(args: &[KernelArg]) -> Vec<proc_macro2::TokenStream> {
    args.iter()
        .map(|arg| match arg {
            KernelArg::Tensor {
                name,
                elem_ty,
                is_mut: true,
            } => {
                quote::quote! {
                    #name: &mut ::cudarc::driver::CudaSlice<#elem_ty>
                }
            }
            KernelArg::Tensor {
                name,
                elem_ty,
                is_mut: false,
            } => {
                quote::quote! {
                    #name: &::cudarc::driver::CudaSlice<#elem_ty>
                }
            }
            KernelArg::Scalar { name, ty } => {
                quote::quote! { #name: #ty }
            }
        })
        .collect()
}

/// Build the `quote!` token list for `builder.arg(...)` calls inside the launch body.
///
/// - `&CudaSlice<T>` → `builder.arg(name);`  (PushKernelArg impl for &CudaSlice)
/// - `&mut CudaSlice<T>` → `builder.arg(name);`  (PushKernelArg impl for &mut CudaSlice)
/// - Scalar `T: DeviceRepr` → `builder.arg(&name);`  (PushKernelArg impl for &T)
fn build_arg_push_lines(args: &[KernelArg]) -> Vec<proc_macro2::TokenStream> {
    args.iter()
        .map(|arg| match arg {
            KernelArg::Tensor { name, is_mut: true, .. } => {
                quote::quote! { builder.arg(#name); }
            }
            KernelArg::Tensor { name, is_mut: false, .. } => {
                quote::quote! { builder.arg(#name); }
            }
            KernelArg::Scalar { name, .. } => {
                quote::quote! { builder.arg(&#name); }
            }
        })
        .collect()
}

// ── Helpers ──────────────────────────────────────────────────────────

/// Returns the index of the first `#[kernel(...)]` attribute, if any.
fn find_kernel_attr(attrs: &[Attribute]) -> Option<usize> {
    attrs.iter().position(|attr| attr.path().is_ident("kernel"))
}

/// Returns the index of the first `#[constants(...)]` attribute, if any.
fn find_constants_attr(attrs: &[Attribute]) -> Option<usize> {
    attrs.iter().position(|attr| attr.path().is_ident("constants"))
}

// ── TritonDevice ─────────────────────────────────────────────────────

/// A parsed `triton_device! { ... }` block.
///
/// Contains one or more device-only helper functions with optional
/// compile-time constants declared via `#[constants(...)]`.
#[derive(Debug)]
pub struct TritonDevice {
    /// Device helper functions.
    pub device_fns: Vec<ItemFn>,
    /// Compile-time constants (e.g. `BLOCK_M = 64`).
    pub constants: HashMap<String, Lit>,
}

impl Parse for TritonDevice {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut device_fns = Vec::new();
        let mut constants = HashMap::new();

        // Check for a leading `#[constants(...)]` attribute on the first
        // function, or as a standalone outer attribute.
        // We'll collect it from each function's attributes for simplicity.
        let mut constants_parsed = false;

        while !input.is_empty() {
            let mut func: ItemFn = input.parse()?;

            // Extract `#[constants(...)]` from the first function's attrs
            // (convention: put it on the first fn or any fn).
            if !constants_parsed {
                if let Some(pos) = find_constants_attr(&func.attrs) {
                    let attr = func.attrs.remove(pos);
                    let meta = KernelMeta::from_attr(&attr)?;
                    constants = meta.params;
                    constants_parsed = true;
                }
            }

            // Strip any remaining #[constants] attrs from other functions.
            if let Some(pos) = find_constants_attr(&func.attrs) {
                let attr = func.attrs.remove(pos);
                let extra_meta = KernelMeta::from_attr(&attr)?;
                constants.extend(extra_meta.params);
            }

            device_fns.push(func);
        }

        if device_fns.is_empty() {
            return Err(input.error(
                "triton_device! requires at least one function",
            ));
        }

        Ok(TritonDevice { device_fns, constants })
    }
}

// ── Module path resolution ──────────────────────────────────────────

/// Resolve a Rust module path (e.g. `crate::device::activations`) to a
/// filesystem path relative to `CARGO_MANIFEST_DIR`.
///
/// Tries `src/<segments>.rs` first, then `src/<segments>/mod.rs`.
/// Returns `None` if neither exists.
pub fn resolve_module_path(module_path: &str, manifest_dir: &str) -> Option<String> {
    // Strip leading `crate::` if present.
    let path = module_path
        .strip_prefix("crate::")
        .unwrap_or(module_path);

    // Convert `::` separators to `/`.
    let rel = path.replace("::", "/");

    // Try <manifest_dir>/src/<rel>.rs
    let file_path = format!("{}/src/{}.rs", manifest_dir, rel);
    if std::path::Path::new(&file_path).exists() {
        return Some(file_path);
    }

    // Try <manifest_dir>/src/<rel>/mod.rs
    let mod_path = format!("{}/src/{}/mod.rs", manifest_dir, rel);
    if std::path::Path::new(&mod_path).exists() {
        return Some(mod_path);
    }

    None
}

/// Compute the deterministic `$OUT_DIR` file path for a device function
/// library's MLIR cache.
///
/// Returns `<out_dir>/triton_device/<module_path_underscored>.mlir`.
pub fn device_mlir_cache_path(module_path: &str, out_dir: &str) -> String {
    let sanitized = module_path
        .replace("::", "_")
        .replace('/', "_");
    format!("{}/triton_device/{}.mlir", out_dir, sanitized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_simple_module() {
        let module: TritonModule = syn::parse2(quote::quote! {
            fn helper(x: f32) -> f32 {
                x + 1.0
            }

            #[kernel(BLOCK_SIZE = 128)]
            fn my_kernel(n: usize) {
                let _ = n;
            }
        })
        .expect("failed to parse TritonModule");

        assert_eq!(module.device_fns.len(), 1);
        assert_eq!(module.device_fns[0].sig.ident, "helper");
        assert_eq!(module.kernels.len(), 1);
        assert_eq!(module.kernels[0].func.sig.ident, "my_kernel");
        assert_eq!(
            module.kernels[0].meta.params.len(),
            1,
            "expected 1 kernel meta param"
        );
        assert!(module.kernels[0].meta.params.contains_key("BLOCK_SIZE"));
    }

    #[test]
    fn parse_multiple_meta_params() {
        let module: TritonModule = syn::parse2(quote::quote! {
            #[kernel(BLOCK_SIZE = 256, NUM_WARPS = 4)]
            fn my_kernel(n: usize) {
                let _ = n;
            }
        })
        .expect("failed to parse TritonModule");

        assert!(module.device_fns.is_empty());
        assert_eq!(module.kernels[0].meta.params.len(), 2);
        assert!(module.kernels[0].meta.params.contains_key("BLOCK_SIZE"));
        assert!(module.kernels[0].meta.params.contains_key("NUM_WARPS"));
    }

    #[test]
    fn reject_missing_kernel() {
        let result = syn::parse2::<TritonModule>(quote::quote! {
            fn helper(x: f32) -> f32 {
                x
            }
        });
        assert!(result.is_err(), "should reject module with no #[kernel]");
    }

    #[test]
    fn parse_multiple_kernels() {
        let module: TritonModule = syn::parse2(quote::quote! {
            fn shared_helper(x: f32) -> f32 {
                x + 1.0
            }

            #[kernel(BLOCK_SIZE = 64)]
            fn forward(n: usize) {}

            #[kernel(BLOCK_SIZE = 128)]
            fn backward(n: usize) {}
        })
        .expect("failed to parse TritonModule");

        assert_eq!(module.device_fns.len(), 1);
        assert_eq!(module.kernels.len(), 2);
        assert_eq!(module.kernels[0].func.sig.ident, "forward");
        assert_eq!(module.kernels[1].func.sig.ident, "backward");
    }

    #[test]
    fn num_warps_default_when_absent() {
        let module: TritonModule = syn::parse2(quote::quote! {
            #[kernel(BLOCK_SIZE = 128)]
            fn my_kernel(n: usize) {
                let _ = n;
            }
        })
        .expect("failed to parse TritonModule");

        assert_eq!(module.kernels[0].meta.num_warps(), 4, "default num_warps should be 4");
        assert_eq!(module.kernels[0].meta.num_stages(), 3, "default num_stages should be 3");
    }

    #[test]
    fn num_warps_and_stages_from_attr() {
        let module: TritonModule = syn::parse2(quote::quote! {
            #[kernel(BLOCK_SIZE = 128, num_warps = 8, num_stages = 5)]
            fn my_kernel(n: usize) {
                let _ = n;
            }
        })
        .expect("failed to parse TritonModule");

        assert_eq!(module.kernels[0].meta.num_warps(), 8);
        assert_eq!(module.kernels[0].meta.num_stages(), 5);
    }

    // ── Launcher codegen tests ───────────────────────────────────────

    #[test]
    fn snake_to_pascal_basic() {
        assert_eq!(snake_to_pascal("matmul"), "Matmul");
        assert_eq!(snake_to_pascal("matmul_bias"), "MatmulBias");
        assert_eq!(snake_to_pascal("add_vectors_unaligned"), "AddVectorsUnaligned");
        assert_eq!(snake_to_pascal("my_kernel"), "MyKernel");
    }

    #[test]
    fn extract_kernel_args_tensor_and_scalar() {
        let sig: syn::Signature = syn::parse_quote! {
            fn my_kernel(
                a: &Tensor<f32>,
                b: &Tensor<f32>,
                c: &mut Tensor<f32>,
                N: i32
            )
        };
        let args = extract_kernel_args(&sig);
        assert_eq!(args.len(), 4);

        // a: &Tensor<f32> -> Tensor, is_mut=false
        match &args[0] {
            KernelArg::Tensor { name, is_mut, .. } => {
                assert_eq!(name, "a");
                assert!(!is_mut);
            }
            _ => panic!("expected Tensor for arg 0"),
        }

        // b: &Tensor<f32> -> Tensor, is_mut=false
        match &args[1] {
            KernelArg::Tensor { name, is_mut, .. } => {
                assert_eq!(name, "b");
                assert!(!is_mut);
            }
            _ => panic!("expected Tensor for arg 1"),
        }

        // c: &mut Tensor<f32> -> Tensor, is_mut=true
        match &args[2] {
            KernelArg::Tensor { name, is_mut, .. } => {
                assert_eq!(name, "c");
                assert!(*is_mut);
            }
            _ => panic!("expected Tensor for arg 2"),
        }

        // N: i32 -> Scalar
        match &args[3] {
            KernelArg::Scalar { name, .. } => {
                assert_eq!(name, "N");
            }
            _ => panic!("expected Scalar for arg 3"),
        }
    }

    #[test]
    fn extract_kernel_args_bare_tensor_defaults_f32() {
        let sig: syn::Signature = syn::parse_quote! {
            fn k(a: &Tensor)
        };
        let args = extract_kernel_args(&sig);
        assert_eq!(args.len(), 1);
        match &args[0] {
            KernelArg::Tensor { elem_ty, .. } => {
                // Should default to f32
                let ty_str = quote::quote!(#elem_ty).to_string();
                assert_eq!(ty_str, "f32");
            }
            _ => panic!("expected Tensor"),
        }
    }

    #[test]
    fn generate_launcher_struct_name_and_constants() {
        let module: TritonModule = syn::parse2(quote::quote! {
            #[kernel(BLOCK_SIZE = 128, num_warps = 8, num_stages = 2)]
            fn matmul_bias(
                a: &Tensor<f32>, b: &Tensor<f32>, c: &mut Tensor<f32>, N: i32
            ) {
                let _ = N;
            }
        })
        .expect("failed to parse");

        let tokens = generate_single_launcher_tokens(&module.kernels[0], "fake_mlir");
        let output = tokens.to_string();

        // Struct name should be PascalCase + Launcher
        assert!(
            output.contains("MatmulBiasLauncher"),
            "expected MatmulBiasLauncher in output:\n{output}"
        );

        // Should contain the inspection methods
        assert!(output.contains("compile_ptx"), "expected compile_ptx method");
        assert!(
            output.contains("get_shared_memory_size"),
            "expected get_shared_memory_size method"
        );

        // Should contain NUM_USER_ARGS constant
        assert!(output.contains("NUM_USER_ARGS"), "expected NUM_USER_ARGS constant");

        // Should contain CudaSlice in launch params and CudaStream for the stream arg
        assert!(output.contains("CudaSlice"), "expected CudaSlice in launch params");
        assert!(output.contains("CudaStream"), "expected CudaStream in launch signature");

        // Should contain the launch body elements (no more todo!)
        assert!(output.contains("compile_or_get"), "expected compile_or_get call in launch body");
        assert!(output.contains("launch_builder"), "expected launch_builder call in launch body");
        assert!(output.contains("scratch_bufs"), "expected scratch buffer allocation");
    }

    // ── TritonDevice tests ───────────────────────────────────────────

    #[test]
    fn parse_simple_device_module() {
        let device: TritonDevice = syn::parse2(quote::quote! {
            fn silu(x: f32) -> f32 {
                x + 1.0
            }

            fn gelu(x: f32) -> f32 {
                x * 0.5
            }
        })
        .expect("failed to parse TritonDevice");

        assert_eq!(device.device_fns.len(), 2);
        assert_eq!(device.device_fns[0].sig.ident, "silu");
        assert_eq!(device.device_fns[1].sig.ident, "gelu");
        assert!(device.constants.is_empty());
    }

    #[test]
    fn parse_device_module_with_constants() {
        let device: TritonDevice = syn::parse2(quote::quote! {
            #[constants(BLOCK_M = 64, BLOCK_N = 32)]
            fn load_tile(x: f32) -> f32 {
                x
            }
        })
        .expect("failed to parse TritonDevice");

        assert_eq!(device.device_fns.len(), 1);
        assert_eq!(device.constants.len(), 2);
        assert!(device.constants.contains_key("BLOCK_M"));
        assert!(device.constants.contains_key("BLOCK_N"));
    }

    #[test]
    fn reject_empty_device_module() {
        let result = syn::parse2::<TritonDevice>(quote::quote! {});
        assert!(result.is_err(), "should reject empty triton_device!");
    }

    // ── Path resolution tests ────────────────────────────────────────

    #[test]
    fn device_mlir_cache_path_format() {
        let path = device_mlir_cache_path("crate::device::activations", "/tmp/out");
        assert_eq!(path, "/tmp/out/triton_device/crate_device_activations.mlir");
    }
}
