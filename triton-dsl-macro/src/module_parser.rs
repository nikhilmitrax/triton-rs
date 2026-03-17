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
/// Contains zero or more device-only helper functions and exactly one
/// kernel entry point annotated with `#[kernel(...)]`.
#[derive(Debug)]
pub struct TritonModule {
    /// Helper functions callable from the kernel (device-only, no `#[kernel]`).
    pub device_fns: Vec<ItemFn>,
    /// The single `#[kernel(...)]` entry point.
    pub kernel: KernelFunction,
}

impl Parse for TritonModule {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut device_fns = Vec::new();
        let mut kernel: Option<KernelFunction> = None;

        // Parse successive `fn` items until the input stream is exhausted.
        while !input.is_empty() {
            let mut func: ItemFn = input.parse()?;

            // Look for a `#[kernel(...)]` attribute on this function.
            if let Some(pos) = find_kernel_attr(&func.attrs) {
                if kernel.is_some() {
                    return Err(input.error(
                        "only one function may be annotated with #[kernel(...)]; \
                         found a second #[kernel] on `{}`",
                    ));
                }

                // Extract metadata from the attribute and strip it.
                let attr = func.attrs.remove(pos);
                let meta = KernelMeta::from_attr(&attr)?;

                kernel = Some(KernelFunction { func, meta });
            } else {
                device_fns.push(func);
            }
        }

        let kernel = kernel.ok_or_else(|| {
            input.error(
                "triton_module! requires exactly one function annotated with \
                 #[kernel(...)]; none found",
            )
        })?;

        Ok(TritonModule { device_fns, kernel })
    }
}

// ── Helpers ──────────────────────────────────────────────────────────

/// Returns the index of the first `#[kernel(...)]` attribute, if any.
fn find_kernel_attr(attrs: &[Attribute]) -> Option<usize> {
    attrs.iter().position(|attr| attr.path().is_ident("kernel"))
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
        assert_eq!(module.kernel.func.sig.ident, "my_kernel");
        assert_eq!(
            module.kernel.meta.params.len(),
            1,
            "expected 1 kernel meta param"
        );
        assert!(module.kernel.meta.params.contains_key("BLOCK_SIZE"));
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
        assert_eq!(module.kernel.meta.params.len(), 2);
        assert!(module.kernel.meta.params.contains_key("BLOCK_SIZE"));
        assert!(module.kernel.meta.params.contains_key("NUM_WARPS"));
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
    fn reject_duplicate_kernel() {
        let result = syn::parse2::<TritonModule>(quote::quote! {
            #[kernel(BLOCK_SIZE = 64)]
            fn k1(n: usize) {}

            #[kernel(BLOCK_SIZE = 128)]
            fn k2(n: usize) {}
        });
        assert!(
            result.is_err(),
            "should reject module with two #[kernel] functions"
        );
    }
}
