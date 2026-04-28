use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote, quote_spanned};
use syn::spanned::Spanned;
use syn::{Expr, ItemFn, Stmt, Type};

/// Maps a `syn::ItemFn` into a TokenStream that constructs a `triton_core::ir::FunctionAST`
pub fn map_function_to_ir(func: &ItemFn) -> TokenStream {
    let fn_name = func.sig.ident.to_string();

    let args_len = func.sig.inputs.len();
    let mut args = Vec::with_capacity(args_len);
    for arg in &func.sig.inputs {
        if let syn::FnArg::Typed(pat_type) = arg {
            if let syn::Pat::Ident(pat_ident) = &*pat_type.pat {
                let arg_name = pat_ident.ident.to_string();
                let ty_tokens = map_type(&pat_type.ty);
                args.push(quote! {
                    ::triton_core::ir::Arg {
                        name: #arg_name.to_string(),
                        ty: #ty_tokens,
                    }
                });
            }
        }
    }

    let mut stmts = Vec::new();
    let mut deps = Vec::new();
    for stmt in &func.block.stmts {
        let (stmt_tokens, new_deps) = map_stmt(stmt);
        stmts.push(stmt_tokens);
        deps.extend(new_deps);
    }

    // Deduplicate dependencies based on ID
    let mut unique_deps = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for dep in deps {
        if seen.insert(dep.to_string()) {
            unique_deps.push(dep);
        }
    }

    let deps_quotes = unique_deps.iter().map(|d| {
        let dep_ident = format_ident!("__triton_ir_{}", d);
        // Fully qualify the trait call so the user doesn't have to `use` it manually inside the generated code constraints
        quote! { <#dep_ident as ::triton_core::ir::DeviceFnProvider>::get_triton_ir() }
    });

    quote! {
        ::triton_core::ir::FunctionAST {
            name: #fn_name.to_string(),
            args: vec![ #(#args),* ],
            body: vec![ #(#stmts),* ],
            dependencies: vec![ #(#deps_quotes),* ],
        }
    }
}

/// Maps a `syn::ItemFn` into a TokenStream that constructs a `triton_core::ir::KernelAST`
pub fn map_kernel_to_ir(func: &ItemFn) -> TokenStream {
    let fn_name = func.sig.ident.to_string();

    // ── Parse const generic parameters ──────────────────────────────
    let mut constexprs = Vec::new();
    for param in &func.sig.generics.params {
        if let syn::GenericParam::Const(const_param) = param {
            let name = const_param.ident.to_string();
            let ty_tokens = map_type(&const_param.ty);
            constexprs.push(quote! {
                ::triton_core::ir::ConstExpr {
                    name: #name.to_string(),
                    ty: #ty_tokens,
                }
            });
        }
    }

    let args_len = func.sig.inputs.len();
    let mut args = Vec::with_capacity(args_len);
    for arg in &func.sig.inputs {
        if let syn::FnArg::Typed(pat_type) = arg {
            if let syn::Pat::Ident(pat_ident) = &*pat_type.pat {
                let arg_name = pat_ident.ident.to_string();
                let ty_tokens = map_type(&pat_type.ty);
                args.push(quote! {
                    ::triton_core::ir::Arg {
                        name: #arg_name.to_string(),
                        ty: #ty_tokens,
                    }
                });
            }
        }
    }

    let mut stmts = Vec::new();
    let mut deps = Vec::new();
    for stmt in &func.block.stmts {
        let (stmt_tokens, new_deps) = map_stmt(stmt);
        stmts.push(stmt_tokens);
        deps.extend(new_deps);
    }

    let mut unique_deps = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for dep in deps {
        if seen.insert(dep.to_string()) {
            unique_deps.push(dep);
        }
    }

    let deps_quotes = unique_deps.iter().map(|d| {
        let dep_ident = format_ident!("__triton_ir_{}", d);
        // Fully qualify the trait call so the user doesn't have to `use` it manually inside the generated code constraints
        quote! { <#dep_ident as ::triton_core::ir::DeviceFnProvider>::get_triton_ir() }
    });

    quote! {
        ::triton_core::ir::KernelAST {
            name: #fn_name.to_string(),
            constexprs: vec![ #(#constexprs),* ],
            args: vec![ #(#args),* ],
            body: vec![ #(#stmts),* ],
            dependencies: vec![ #(#deps_quotes),* ],
        }
    }
}

fn map_type(ty: &Type) -> TokenStream {
    // A simplified type mapping for the PoC
    match ty {
        Type::Path(type_path) => {
            let last_seg = type_path.path.segments.last().unwrap();
            let ident = &last_seg.ident;

            if ident == "bool" {
                return quote! { ::triton_core::ir::Type::I1 };
            } else if ident == "i32" {
                return quote! { ::triton_core::ir::Type::I32 };
            } else if ident == "i64" {
                return quote! { ::triton_core::ir::Type::I64 };
            } else if ident == "f16" {
                return quote! { ::triton_core::ir::Type::F16 };
            } else if ident == "bf16" {
                return quote! { ::triton_core::ir::Type::BF16 };
            } else if ident == "float8e5" {
                return quote! { ::triton_core::ir::Type::F8E5M2 };
            } else if ident == "float8e5b16" {
                return quote! { ::triton_core::ir::Type::F8E5M2FNUZ };
            } else if ident == "float8e4nv" {
                return quote! { ::triton_core::ir::Type::F8E4M3FN };
            } else if ident == "float8e4b8" {
                return quote! { ::triton_core::ir::Type::F8E4M3FNUZ };
            } else if ident == "float8e4b15" {
                return quote! { ::triton_core::ir::Type::F8E4M3B11FNUZ };
            } else if ident == "f32" {
                return quote! { ::triton_core::ir::Type::F32 };
            } else if ident == "f64" {
                return quote! { ::triton_core::ir::Type::F64 };
            } else if ident == "Tensor" {
                // In Triton MLIR, device arguments are pointers to the underlying element type.
                // Extract the generic type parameter from Tensor<T>, defaulting to f32.
                if let syn::PathArguments::AngleBracketed(ab) = &last_seg.arguments {
                    if let Some(syn::GenericArgument::Type(inner_ty)) = ab.args.first() {
                        let inner_mapped = map_type(inner_ty);
                        return inner_mapped;
                    }
                }
                return quote! { ::triton_core::ir::Type::F32 };
            } else if ident == "TensorDescriptor" {
                // Kernel signatures usually receive raw Tensor<T> pointers and
                // construct descriptors inside the body. This fallback exists
                // for compile-only IR plumbing where a descriptor appears as a
                // typed argument; block shape is unknown at signature mapping.
                let inner_mapped =
                    if let syn::PathArguments::AngleBracketed(ab) = &last_seg.arguments {
                        if let Some(syn::GenericArgument::Type(inner_ty)) = ab.args.first() {
                            map_type(inner_ty)
                        } else {
                            quote! { ::triton_core::ir::Type::F32 }
                        }
                    } else {
                        quote! { ::triton_core::ir::Type::F32 }
                    };
                return quote! {
                    ::triton_core::ir::Type::TensorDesc(vec![], Box::new(#inner_mapped))
                };
            } else if ident == "usize" {
                return quote! { ::triton_core::ir::Type::I32 }; // Simplification
            }
            quote! { ::triton_core::ir::Type::Void }
        }
        Type::Reference(type_ref) => {
            // Unpack references -> map inner type
            let inner = map_type(&type_ref.elem);
            quote! { ::triton_core::ir::Type::Ptr(Box::new(#inner), 1) } // 1 = global addrspace
        }
        _ => quote! { ::triton_core::ir::Type::Void },
    }
}

fn with_source_location(
    stmt_span: Span,
    stmt_tokens: TokenStream,
    deps: Vec<String>,
) -> (TokenStream, Vec<String>) {
    let loc_tokens = quote_spanned! {stmt_span=>
        ::triton_core::ir::SourceLocation {
            file: file!().to_string(),
            line: line!() as usize,
            column: column!() as usize,
        }
    };

    (
        quote! {
            ::triton_core::ir::Statement::WithSourceLocation(
                Box::new(#stmt_tokens),
                #loc_tokens
            )
        },
        deps,
    )
}

fn map_stmt(stmt: &Stmt) -> (TokenStream, Vec<String>) {
    let stmt_span = stmt.span();
    let (stmt_tokens, deps) = match stmt {
        Stmt::Local(local) => {
            let mut var_name = "".to_string();
            if let syn::Pat::Ident(pat_ident) = &local.pat {
                var_name = pat_ident.ident.to_string();
            }

            let mut ty_tokens = quote! { None };
            if let syn::Pat::Type(pat_type) = &local.pat {
                let mapped = map_type(&pat_type.ty);
                ty_tokens = quote! { Some(#mapped) };
                if let syn::Pat::Ident(pat_ident) = &*pat_type.pat {
                    var_name = pat_ident.ident.to_string();
                }
            }

            let (expr_tokens, deps) = if let Some(init) = &local.init {
                map_expr(&init.expr)
            } else {
                (quote! { ::triton_core::ir::Expr::Int(0) }, vec![])
            };

            (
                quote! {
                    ::triton_core::ir::Statement::Let(#var_name.to_string(), #expr_tokens, #ty_tokens)
                },
                deps,
            )
        }
        Stmt::Expr(expr, semi) => {
            if let syn::Expr::Assign(expr_assign) = expr {
                let mut var_name = "".to_string();
                if let syn::Expr::Path(path) = &*expr_assign.left {
                    var_name = path.path.segments.last().unwrap().ident.to_string();
                }
                let (expr_tokens, deps) = map_expr(&expr_assign.right);
                return with_source_location(
                    stmt_span,
                    quote! { ::triton_core::ir::Statement::Assign(#var_name.to_string(), #expr_tokens) },
                    deps,
                );
            }
            if let syn::Expr::ForLoop(expr_for) = expr {
                let mut var_name = "".to_string();
                if let syn::Pat::Ident(pat_ident) = &*expr_for.pat {
                    var_name = pat_ident.ident.to_string();
                }

                let (iter_expr, mut deps) = map_expr(&expr_for.expr);

                let mut body_stmts = Vec::new();
                for s in &expr_for.body.stmts {
                    let (s_tok, s_deps) = map_stmt(s);
                    body_stmts.push(s_tok);
                    deps.extend(s_deps);
                }

                return with_source_location(
                    stmt_span,
                    quote! {
                        ::triton_core::ir::Statement::For(
                            #var_name.to_string(),
                            Box::new(#iter_expr),
                            vec![ #(#body_stmts),* ]
                        )
                    },
                    deps,
                );
            }
            if let syn::Expr::If(expr_if) = expr {
                let (cond_expr, mut deps) = map_expr(&expr_if.cond);

                let mut then_stmts = Vec::new();
                for s in &expr_if.then_branch.stmts {
                    let (s_tok, s_deps) = map_stmt(s);
                    then_stmts.push(s_tok);
                    deps.extend(s_deps);
                }

                let mut else_stmts = Vec::new();
                if let Some((_, else_expr)) = &expr_if.else_branch {
                    // Usually an Expr::Block
                    if let syn::Expr::Block(expr_block) = &**else_expr {
                        for s in &expr_block.block.stmts {
                            let (s_tok, s_deps) = map_stmt(s);
                            else_stmts.push(s_tok);
                            deps.extend(s_deps);
                        }
                    } else {
                        // Else if
                        let (s_tok, s_deps) = map_expr(else_expr); // simplified
                        // In reality rust represents else if as another ExprIf, handle it correctly
                        // We will map it as Expr for now if not a block
                    }
                }

                return with_source_location(
                    stmt_span,
                    quote! {
                        ::triton_core::ir::Statement::If(
                            #cond_expr,
                            vec![ #(#then_stmts),* ],
                            vec![ #(#else_stmts),* ]
                        )
                    },
                    deps,
                );
            }

            let (expr_tokens, deps) = map_expr(expr);
            if semi.is_some() {
                // Standalone expression (e.g. function call with no return used)
                (
                    quote! { ::triton_core::ir::Statement::Expr(#expr_tokens) },
                    deps,
                )
            } else {
                // Implicit return block
                (
                    quote! { ::triton_core::ir::Statement::Return(Some(#expr_tokens)) },
                    deps,
                )
            }
        }
        _ => (
            quote! { ::triton_core::ir::Statement::Expr(::triton_core::ir::Expr::Int(0)) },
            vec![],
        ),
    };

    with_source_location(stmt_span, stmt_tokens, deps)
}

/// Try to extract individual elements from an array literal argument.
///
/// Handles both `&[a, b, c]` (reference to slice) and `[a, b, c]` (array).
/// Returns `Some(elements)` if the expression is an array literal, else `None`.
fn try_extract_array_elements(
    expr: &Expr,
) -> Option<&syn::punctuated::Punctuated<Expr, syn::token::Comma>> {
    match expr {
        Expr::Reference(expr_ref) => {
            // &[a, b, c]
            if let Expr::Array(expr_array) = &*expr_ref.expr {
                return Some(&expr_array.elems);
            }
            None
        }
        Expr::Array(expr_array) => {
            // [a, b, c]
            Some(&expr_array.elems)
        }
        _ => None,
    }
}

fn map_expr(expr: &Expr) -> (TokenStream, Vec<String>) {
    let mut deps = Vec::new();
    let tokens = match expr {
        Expr::Path(path) => {
            let ident = path.path.segments.last().unwrap().ident.clone();
            let ident_str = ident.to_string();
            if path.path.segments.len() >= 2 {
                let mut segments = path
                    .path
                    .segments
                    .iter()
                    .map(|segment| segment.ident.to_string())
                    .rev();
                let variant = segments.next().unwrap_or_default();
                let ty = segments.next().unwrap_or_default();
                if ty == "InputPrecision" {
                    let precision_code = match variant.as_str() {
                        "Tf32" | "TF32" => Some(0_i64),
                        "Tf32x3" | "TF32x3" => Some(1_i64),
                        "Ieee" | "IEEE" => Some(2_i64),
                        "Bf16x3" | "BF16x3" => Some(3_i64),
                        "Bf16x6" | "BF16x6" => Some(4_i64),
                        _ => None,
                    };
                    if let Some(code) = precision_code {
                        return (quote! { ::triton_core::ir::Expr::Int(#code) }, deps);
                    }
                }
            }
            // SCREAMING_SNAKE_CASE indicates an outer constant (e.g. BLOCK_SIZE)
            if ident_str.to_uppercase() == ident_str && ident_str.len() > 1 {
                quote! { ::triton_core::ir::Expr::Int((#ident) as i64) }
            } else {
                quote! { ::triton_core::ir::Expr::Var(#ident_str.to_string()) }
            }
        }
        Expr::Lit(expr_lit) => {
            if let syn::Lit::Int(int_lit) = &expr_lit.lit {
                let val: i64 = int_lit.base10_parse().unwrap_or(0);
                quote! { ::triton_core::ir::Expr::Int(#val) }
            } else if let syn::Lit::Float(float_lit) = &expr_lit.lit {
                let val: f64 = float_lit.base10_parse().unwrap_or(0.0);
                quote! { ::triton_core::ir::Expr::Float(#val) }
            } else if let syn::Lit::Bool(bool_lit) = &expr_lit.lit {
                let val = bool_lit.value;
                quote! { ::triton_core::ir::Expr::Bool(#val) }
            } else {
                quote! { ::triton_core::ir::Expr::Int(0) }
            }
        }
        Expr::Binary(expr_bin) => {
            let (left_tokens, l_deps) = map_expr(&expr_bin.left);
            let (right_tokens, r_deps) = map_expr(&expr_bin.right);
            deps.extend(l_deps);
            deps.extend(r_deps);

            let op = match expr_bin.op {
                syn::BinOp::Add(_) | syn::BinOp::AddAssign(_) => {
                    quote! { ::triton_core::ir::Op::Add }
                }
                syn::BinOp::Sub(_) | syn::BinOp::SubAssign(_) => {
                    quote! { ::triton_core::ir::Op::Sub }
                }
                syn::BinOp::Mul(_) | syn::BinOp::MulAssign(_) => {
                    quote! { ::triton_core::ir::Op::Mul }
                }
                syn::BinOp::Div(_) | syn::BinOp::DivAssign(_) => {
                    quote! { ::triton_core::ir::Op::Div }
                }
                syn::BinOp::Rem(_) | syn::BinOp::RemAssign(_) => {
                    quote! { ::triton_core::ir::Op::Rem }
                }
                syn::BinOp::BitAnd(_) | syn::BinOp::BitAndAssign(_) => {
                    quote! { ::triton_core::ir::Op::BitAnd }
                }
                syn::BinOp::BitOr(_) | syn::BinOp::BitOrAssign(_) => {
                    quote! { ::triton_core::ir::Op::BitOr }
                }
                syn::BinOp::BitXor(_) | syn::BinOp::BitXorAssign(_) => {
                    quote! { ::triton_core::ir::Op::BitXor }
                }
                syn::BinOp::Shl(_) | syn::BinOp::ShlAssign(_) => {
                    quote! { ::triton_core::ir::Op::Shl }
                }
                syn::BinOp::Shr(_) | syn::BinOp::ShrAssign(_) => {
                    quote! { ::triton_core::ir::Op::Shr }
                }
                syn::BinOp::Eq(_) => quote! { ::triton_core::ir::Op::Eq },
                syn::BinOp::Ne(_) => quote! { ::triton_core::ir::Op::Neq },
                syn::BinOp::Lt(_) => quote! { ::triton_core::ir::Op::Lt },
                syn::BinOp::Le(_) => quote! { ::triton_core::ir::Op::Lte },
                syn::BinOp::Gt(_) => quote! { ::triton_core::ir::Op::Gt },
                syn::BinOp::Ge(_) => quote! { ::triton_core::ir::Op::Gte },
                _ => quote! { ::triton_core::ir::Op::Add },
            };

            quote! {
                ::triton_core::ir::Expr::BinaryOp(
                    #op,
                    Box::new(#left_tokens),
                    Box::new(#right_tokens)
                )
            }
        }
        Expr::Call(expr_call) => {
            // Function call processing! Important for dependencies.
            let mut arg_tokens = Vec::new();
            for arg in &expr_call.args {
                let (tok, a_deps) = map_expr(arg);
                arg_tokens.push(tok);
                deps.extend(a_deps);
            }

            // Extract function path
            let mut fn_name = "unknown".to_string();
            if let syn::Expr::Path(path) = &*expr_call.func {
                fn_name = path.path.segments.last().unwrap().ident.to_string();
                if path.path.segments.len() > 1 && path.path.segments[0].ident == "triton" {
                    // It's a triton intrinsic request, not a user device function.
                    return (
                        quote! {
                            ::triton_core::ir::Expr::Call(
                                format!("triton::{}", #fn_name),
                                vec![ #(#arg_tokens),* ]
                            )
                        },
                        deps,
                    );
                }
                // User device function dependency
                deps.push(fn_name.clone());
            }

            quote! {
                ::triton_core::ir::Expr::Call(#fn_name.to_string(), vec![ #(#arg_tokens),* ])
            }
        }
        Expr::Range(expr_range) => {
            let start = expr_range
                .start
                .as_deref()
                .map(|s| map_expr(s))
                .unwrap_or((quote! { ::triton_core::ir::Expr::Int(0) }, vec![]));
            let end = expr_range
                .end
                .as_deref()
                .map(|e| map_expr(e))
                .unwrap_or((quote! { ::triton_core::ir::Expr::Int(0) }, vec![]));

            let mut all_deps = start.1;
            all_deps.extend(end.1);

            let s_tok = start.0;
            let e_tok = end.0;

            deps.extend(all_deps);

            quote! {
                ::triton_core::ir::Expr::Call(
                    "triton::arange".to_string(),
                    vec![#s_tok, #e_tok]
                )
            }
        }
        Expr::MethodCall(expr_method) => {
            let (receiver_tokens, r_deps) = map_expr(&expr_method.receiver);
            deps.extend(r_deps);
            let method_name = expr_method.method.to_string();
            let mut arg_tokens = Vec::new();
            for arg in &expr_method.args {
                // Flatten array literal arguments: &[1, 2, 3] → individual Int args.
                // This handles .reshape(&[16, 16]) and .permute(&[1, 0]).
                if let Some(elems) = try_extract_array_elements(arg) {
                    for elem in elems {
                        let (tok, a_deps) = map_expr(elem);
                        arg_tokens.push(tok);
                        deps.extend(a_deps);
                    }
                } else {
                    let (tok, a_deps) = map_expr(arg);
                    arg_tokens.push(tok);
                    deps.extend(a_deps);
                }
            }
            // Encode turbofish type params as extra Int args.
            // e.g. .cast::<f16>() → MethodCall(recv, "cast", [Int(16)])
            if let Some(turbo) = &expr_method.turbofish {
                for arg in &turbo.args {
                    if let syn::GenericArgument::Type(ty) = arg {
                        let ty_str = quote::quote!(#ty).to_string().replace(' ', "");
                        let type_code: i64 = match ty_str.as_str() {
                            "f16" => 16,
                            "f32" => 32,
                            "f64" => 64,
                            "bf16" => 17,
                            "float8e5" => 852,
                            "float8e5b16" => 853,
                            "float8e4nv" => 843,
                            "float8e4b8" => 844,
                            "float8e4b15" => 845,
                            "i32" => 320,
                            "i64" => 640,
                            _ => 32, // default to f32
                        };
                        arg_tokens.push(quote! { ::triton_core::ir::Expr::Int(#type_code) });
                    }
                }
            }
            quote! {
                ::triton_core::ir::Expr::MethodCall(
                    Box::new(#receiver_tokens),
                    #method_name.to_string(),
                    vec![ #(#arg_tokens),* ]
                )
            }
        }
        Expr::Reference(expr_ref) => {
            // Triton has no reference semantics — unwrap &expr to expr
            let (t, d) = map_expr(&expr_ref.expr);
            deps.extend(d);
            t
        }
        Expr::Unary(expr_unary) => {
            match expr_unary.op {
                syn::UnOp::Neg(_) => {
                    // Negation: emit BinaryOp(Sub, 0, expr) or handle negative literals
                    if let Expr::Lit(lit_expr) = &*expr_unary.expr {
                        if let syn::Lit::Int(int_lit) = &lit_expr.lit {
                            let val: i64 = -(int_lit.base10_parse::<i64>().unwrap_or(0));
                            return (quote! { ::triton_core::ir::Expr::Int(#val) }, deps);
                        } else if let syn::Lit::Float(float_lit) = &lit_expr.lit {
                            let val: f64 = -(float_lit.base10_parse::<f64>().unwrap_or(0.0));
                            return (quote! { ::triton_core::ir::Expr::Float(#val) }, deps);
                        }
                    }
                    let (t, d) = map_expr(&expr_unary.expr);
                    deps.extend(d);
                    // Emit as 0 - expr
                    quote! {
                        ::triton_core::ir::Expr::BinaryOp(
                            ::triton_core::ir::Op::Sub,
                            Box::new(::triton_core::ir::Expr::Int(0)),
                            Box::new(#t)
                        )
                    }
                }
                _ => {
                    let (t, d) = map_expr(&expr_unary.expr);
                    deps.extend(d);
                    t
                }
            }
        }
        Expr::Paren(expr_paren) => {
            let (t, d) = map_expr(&expr_paren.expr);
            deps.extend(d);
            t
        }
        Expr::Array(expr_array) => {
            // Array literals [a, b, c] — map each element.
            // This is the inner expression when &[...] is unwrapped by the
            // Expr::Reference handler above.
            let mut elem_tokens = Vec::new();
            for elem in &expr_array.elems {
                let (tok, e_deps) = map_expr(elem);
                elem_tokens.push(tok);
                deps.extend(e_deps);
            }
            // Encode as a Call("__array", [elem0, elem1, ...]) so the
            // IR compiler can distinguish array args from regular ones.
            quote! {
                ::triton_core::ir::Expr::Call(
                    "__array".to_string(),
                    vec![ #(#elem_tokens),* ]
                )
            }
        }
        _ => quote! { ::triton_core::ir::Expr::Int(0) },
    };

    (tokens, deps)
}
