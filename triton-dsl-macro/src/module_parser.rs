//! # module_parser
//!
//! Parsing support for `#[kernel]` — extracts kernel argument metadata
//! from function signatures to generate type-safe launcher structs.

use syn::Attribute;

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
    Scalar { name: syn::Ident, ty: syn::Type },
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
        syn::PathArguments::AngleBracketed(ab) => ab
            .args
            .first()
            .and_then(|ga| {
                if let syn::GenericArgument::Type(t) = ga {
                    Some(t.clone())
                } else {
                    None
                }
            })
            .unwrap_or_else(|| syn::parse_quote!(f32)),
        _ => syn::parse_quote!(f32),
    };

    Some(KernelArg::Tensor {
        name: name.clone(),
        elem_ty,
        is_mut,
    })
}

// ── Helpers ──────────────────────────────────────────────────────────

/// Returns the index of the first `#[kernel(...)]` attribute, if any.
#[allow(dead_code)]
fn find_kernel_attr(attrs: &[Attribute]) -> Option<usize> {
    attrs.iter().position(|attr| attr.path().is_ident("kernel"))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
