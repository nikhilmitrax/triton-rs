//! # ast_walker
//!
//! Walks a `syn` AST (from `triton_module!` or `#[triton_kernel]`) and
//! drives the [`IRBuilder`] to emit structured MLIR.
//!
//! This replaces the legacy string-based `MlirGenerator` with a proper
//! AST visitor that uses the typed builder API.

use quote::quote;
use syn::{BinOp, Expr, Lit, Stmt};

use std::collections::HashMap;

use crate::ir_builder::IRBuilder;
use crate::types::TritonType;

use std::collections::HashSet;

// ═════════════════════════════════════════════════════════════════════
// AstWalker
// ═════════════════════════════════════════════════════════════════════

/// Walks `syn` ASTs and translates them to MLIR via an [`IRBuilder`].
///
/// Holds a mutable reference to an `IRBuilder`, into which it pushes
/// operations as it traverses the Rust function bodies.
pub struct AstWalker<'a> {
    /// The builder used to construct MLIR operations.
    pub builder: &'a mut IRBuilder,
    /// Compile-time constants from `#[kernel(BLOCK_SIZE = 64, ...)]`.
    /// Maps constant names to their literal values.
    pub constants: HashMap<String, Lit>,
}

impl<'a> AstWalker<'a> {
    /// Create a new walker targeting the given builder.
    ///
    /// `constants` is the map of compile-time constants from the
    /// `#[kernel(...)]` attribute (e.g. `BLOCK_SIZE → 64`).
    pub fn new(builder: &'a mut IRBuilder, constants: HashMap<String, Lit>) -> Self {
        Self { builder, constants }
    }

    // ── Function-level walk ──────────────────────────────────────────

    /// Walk an entire `syn::ItemFn`, emitting a complete MLIR function.
    ///
    /// 1. Extracts the signature and maps Rust types → `TritonType`.
    /// 2. Calls `builder.begin_function()` to open a new MLIR function.
    /// 3. Registers argument names in the symbol table so that
    ///    `Expr::Path` lookups resolve them.
    /// 4. Walks every statement in the function body.
    /// 5. Calls `builder.end_function(None)` to emit `tt.return`.
    pub fn walk_fn(&mut self, func: &syn::ItemFn, is_public: bool) {
        let fn_name = func.sig.ident.to_string();

        // ── Build the parameter list ─────────────────────────────────
        let mut args: Vec<(String, TritonType)> = Vec::new();
        let mut param_names: Vec<String> = Vec::new();

        for (i, arg) in func.sig.inputs.iter().enumerate() {
            if let syn::FnArg::Typed(pat_type) = arg {
                let pat = &pat_type.pat;
                let rust_name = quote!(#pat).to_string().trim().to_string();
                let ty = rust_type_to_triton(&pat_type.ty);
                let ssa_id = format!("%arg{}", i);

                args.push((ssa_id, ty));
                param_names.push(rust_name);
            }
        }

        // ── Map return type ──────────────────────────────────────────
        let ret_type = match &func.sig.output {
            syn::ReturnType::Default => TritonType::Void,
            syn::ReturnType::Type(_, ty) => rust_type_to_triton(ty),
        };

        // ── Open the function in the builder ─────────────────────────
        self.builder
            .begin_function(&fn_name, args.clone(), ret_type, is_public);

        // ── Register argument names in symbol table ──────────────────
        // `begin_function` already inserts the SSA ids, but we also
        // need the *Rust* parameter names to resolve `Expr::Path`.
        for (i, name) in param_names.iter().enumerate() {
            let (ssa_id, ty) = &args[i];
            self.builder
                .symbols
                .insert_var(name, ssa_id.clone(), ty.clone());
        }

        // ── Walk body statements ─────────────────────────────────────
        for stmt in &func.block.stmts {
            self.walk_stmt(stmt);
        }

        // ── Close the function ───────────────────────────────────────
        self.builder.end_function(None);
    }

    // ── Statement-level walk ─────────────────────────────────────────

    /// Walk a single statement.
    ///
    /// - `let x = <expr>;` → evaluate the expression and bind `x` in
    ///   the symbol table.
    /// - Expression statements → evaluate for side effects (e.g.
    ///   `triton::store(...);`).
    pub fn walk_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Local(local) => {
                if let Some(init) = &local.init {
                    let pat = &local.pat;
                    let var_name = quote!(#pat).to_string().trim().to_string();
                    // Strip leading `mut ` or `_` (e.g. `let mut x = ...`, `let _x = ...`).
                    let var_name = var_name
                        .strip_prefix("mut ")
                        .unwrap_or(&var_name)
                        .trim_start_matches('_')
                        .to_string();

                    let (ssa_id, ty) = self.walk_expr(&init.expr);

                    // Register the new variable in the symbol table.
                    self.builder
                        .symbols
                        .insert_var(&var_name, ssa_id, ty);
                }
            }
            Stmt::Expr(expr, _semi) => {
                // Handle assignments: `acc = acc + val;`
                if let Expr::Assign(assign) = expr {
                    let lhs_name = expr_to_var_name(&assign.left);
                    let (rhs_id, rhs_ty) = self.walk_expr(&assign.right);
                    if let Some(name) = lhs_name {
                        self.builder
                            .symbols
                            .insert_var(&name, rhs_id, rhs_ty);
                    }
                } else {
                    self.walk_expr(expr);
                }
            }
            _ => {
                // Items, macros, etc. — silently skip.
            }
        }
    }

    // ── Expression-level walk ────────────────────────────────────────

    /// Walk an expression, emitting MLIR operations and returning the
    /// SSA id and type of the result.
    pub fn walk_expr(&mut self, expr: &Expr) -> (String, TritonType) {
        match expr {
            // ── Variable reference ───────────────────────────────────
            Expr::Path(path) => {
                let name = path_to_string(path);
                if let Some(var) = self.builder.symbols.lookup_var(&name) {
                    (var.id, var.ty)
                } else if let Some(lit) = self.constants.get(&name).cloned() {
                    // Resolve compile-time constant from #[kernel(...)]
                    self.walk_literal(&lit)
                } else {
                    // Try the full path as a fallback (for qualified names).
                    let full = path_to_full_string(path);
                    if let Some(var) = self.builder.symbols.lookup_var(&full) {
                        (var.id, var.ty)
                    } else {
                        (format!("/* unresolved: {} */", name), TritonType::Void)
                    }
                }
            }

            // ── Binary operations (+, -, *, <) ───────────────────────
            Expr::Binary(bin) => self.walk_binary(bin),

            // ── Function calls ───────────────────────────────────────
            Expr::Call(call) => self.walk_call(call),

            // ── Literals (42, 3.14) ──────────────────────────────────
            Expr::Lit(expr_lit) => self.walk_literal(&expr_lit.lit),

            // ── Reference expressions (&x, &mut x) ──────────────────
            Expr::Reference(ref_expr) => self.walk_expr(&ref_expr.expr),

            // ── Method calls (e.g. x.expand_dims(1), x.splat()) ──────
            Expr::MethodCall(method) => self.walk_method_call(method),

            // ── For loops ────────────────────────────────────────────
            Expr::ForLoop(for_loop) => self.walk_for_loop(for_loop),

            // ── Parenthesized expressions ((a * b)) ──────────────────
            Expr::Paren(paren) => self.walk_expr(&paren.expr),

            // ── Unary expressions (-x) ───────────────────────────────
            Expr::Unary(unary) => self.walk_unary(unary),

            // ── Fallback ─────────────────────────────────────────────
            other => {
                let s = quote!(#other).to_string();
                (
                    format!("/* unsupported expr: {} */", s),
                    TritonType::Void,
                )
            }
        }
    }

    // ── Binary expression handling ───────────────────────────────────

    fn walk_binary(&mut self, bin: &syn::ExprBinary) -> (String, TritonType) {
        let (mut lhs_id, mut lhs_ty) = self.walk_expr(&bin.left);
        let (mut rhs_id, mut rhs_ty) = self.walk_expr(&bin.right);

        // ── Pointer arithmetic: ptr + offset → tt.addptr ─────────────
        if matches!(bin.op, BinOp::Add(_)) && lhs_ty.is_ptr() {
            return self.emit_addptr(&lhs_id, &lhs_ty, &rhs_id, &rhs_ty);
        }

        // ── Auto-splat / auto-broadcast to make types match ──────────
        let result_ty = self.coerce_binary_operands(
            &mut lhs_id, &mut lhs_ty,
            &mut rhs_id, &mut rhs_ty,
        );

        // ── Determine float vs int from the element type ─────────────
        let is_float = result_ty.is_float_elem();

        match bin.op {
            BinOp::Add(_) => {
                let r = if is_float {
                    self.builder.build_addf(&lhs_id, &rhs_id, result_ty.clone())
                } else {
                    self.builder.build_addi(&lhs_id, &rhs_id, result_ty.clone())
                };
                (r, result_ty)
            }
            BinOp::Sub(_) => {
                let r = if is_float {
                    self.builder.build_subf(&lhs_id, &rhs_id, result_ty.clone())
                } else {
                    self.builder.build_subi(&lhs_id, &rhs_id, result_ty.clone())
                };
                (r, result_ty)
            }
            BinOp::Mul(_) => {
                let r = if is_float {
                    self.builder.build_mulf(&lhs_id, &rhs_id, result_ty.clone())
                } else {
                    self.builder.build_muli(&lhs_id, &rhs_id, result_ty.clone())
                };
                (r, result_ty)
            }
            BinOp::Div(_) => {
                let r = if is_float {
                    self.builder.build_divf(&lhs_id, &rhs_id, result_ty.clone())
                } else {
                    self.builder.build_divsi(&lhs_id, &rhs_id, result_ty.clone())
                };
                (r, result_ty)
            }
            BinOp::Lt(_) => {
                self.builder.build_cmpi("slt", &lhs_id, &rhs_id, result_ty)
            }
            BinOp::Gt(_) => {
                self.builder.build_cmpi("sgt", &lhs_id, &rhs_id, result_ty)
            }
            BinOp::Le(_) => {
                self.builder.build_cmpi("sle", &lhs_id, &rhs_id, result_ty)
            }
            BinOp::Ge(_) => {
                self.builder.build_cmpi("sge", &lhs_id, &rhs_id, result_ty)
            }
            BinOp::Eq(_) => {
                self.builder.build_cmpi("eq", &lhs_id, &rhs_id, result_ty)
            }
            BinOp::Ne(_) => {
                self.builder.build_cmpi("ne", &lhs_id, &rhs_id, result_ty)
            }
            BinOp::Rem(_) => {
                let r = if is_float {
                    self.builder.build_remf(&lhs_id, &rhs_id, result_ty.clone())
                } else {
                    self.builder.build_remsi(&lhs_id, &rhs_id, result_ty.clone())
                };
                (r, result_ty)
            }
            BinOp::BitAnd(_) => {
                let r = self.builder.build_andi(&lhs_id, &rhs_id, result_ty.clone());
                (r, result_ty)
            }
            BinOp::BitOr(_) => {
                let r = self.builder.build_ori(&lhs_id, &rhs_id, result_ty.clone());
                (r, result_ty)
            }
            BinOp::BitXor(_) => {
                let r = self.builder.build_xori(&lhs_id, &rhs_id, result_ty.clone());
                (r, result_ty)
            }
            BinOp::Shl(_) => {
                let r = self.builder.build_shli(&lhs_id, &rhs_id, result_ty.clone());
                (r, result_ty)
            }
            BinOp::Shr(_) => {
                let r = self.builder.build_shrsi(&lhs_id, &rhs_id, result_ty.clone());
                (r, result_ty)
            }
            _ => {
                let op = &bin.op;
                let op_str = quote!(#op).to_string();
                (
                    format!("/* unsupported op: {} */", op_str),
                    TritonType::Void,
                )
            }
        }
    }

    /// Coerce binary operands to matching types via splat/broadcast.
    ///
    /// Handles three cases:
    /// 1. Both same type → no-op
    /// 2. One scalar, one tensor → splat the scalar
    /// 3. Both tensors with broadcastable shapes → broadcast both
    fn coerce_binary_operands(
        &mut self,
        lhs_id: &mut String,
        lhs_ty: &mut TritonType,
        rhs_id: &mut String,
        rhs_ty: &mut TritonType,
    ) -> TritonType {
        use crate::types::broadcast_shapes;

        match (lhs_ty.clone(), rhs_ty.clone()) {
            // Same type — nothing to do
            (ref a, ref b) if a == b => a.clone(),

            // Scalar + Tensor → splat the scalar to match tensor shape
            (ref scalar, TritonType::Tensor(ref shape, _)) if scalar.is_scalar() => {
                let (new_id, new_ty) = self.builder.build_splat(
                    lhs_id, scalar.clone(), shape.clone(),
                );
                *lhs_id = new_id;
                *lhs_ty = new_ty;
                rhs_ty.clone()
            }

            // Tensor + Scalar → splat the scalar to match tensor shape
            (TritonType::Tensor(ref shape, _), ref scalar) if scalar.is_scalar() => {
                let (new_id, new_ty) = self.builder.build_splat(
                    rhs_id, scalar.clone(), shape.clone(),
                );
                *rhs_id = new_id;
                *rhs_ty = new_ty;
                lhs_ty.clone()
            }

            // Both tensors — try broadcasting
            (TritonType::Tensor(ref sa, ref ea), TritonType::Tensor(ref sb, ref eb)) => {
                // ── Type mismatch check ───────────────────────────────
                if ea != eb {
                    panic!(
                        "Type mismatch in binary operation: cannot combine {} and {}",
                        lhs_ty, rhs_ty
                    );
                }

                if sa == sb {
                    return lhs_ty.clone(); // Already matching
                }
                if let Some(target_shape) = broadcast_shapes(sa, sb) {
                    // Broadcast LHS if needed
                    if sa != &target_shape {
                        let (new_id, new_ty) = self.builder.build_broadcast(
                            lhs_id, lhs_ty.clone(), target_shape.clone(),
                        );
                        *lhs_id = new_id;
                        *lhs_ty = new_ty;
                    }
                    // Broadcast RHS if needed
                    if sb != &target_shape {
                        let (new_id, new_ty) = self.builder.build_broadcast(
                            rhs_id, rhs_ty.clone(), target_shape.clone(),
                        );
                        *rhs_id = new_id;
                        *rhs_ty = new_ty;
                    }
                    lhs_ty.clone()
                } else {
                    // Incompatible shapes — fallback to LHS type
                    lhs_ty.clone()
                }
            }

            // Fallback
            _ => lhs_ty.clone(),
        }
    }

    /// Emit pointer + offset arithmetic.
    ///
    /// When offset is a tensor, splats the pointer to a tensor of pointers,
    /// then calls `tt.addptr`. Returns `Tensor(shape, Ptr(elem))`.
    fn emit_addptr(
        &mut self,
        ptr_id: &str,
        ptr_ty: &TritonType,
        offset_id: &str,
        offset_ty: &TritonType,
    ) -> (String, TritonType) {
        let elem_ty = ptr_ty.unwrap_ptr_elem();

        match offset_ty {
            // Tensor offset → splat ptr to tensor of ptrs, then addptr
            TritonType::Tensor(shape, _) => {
                let ptr_tensor_ty = TritonType::Tensor(
                    shape.clone(),
                    Box::new(TritonType::Ptr(Box::new(elem_ty.clone()))),
                );
                let (splat_id, _) = self.builder.build_splat(
                    ptr_id,
                    ptr_ty.clone(),
                    shape.clone(),
                );
                let res = self.builder.build_addptr(
                    &splat_id, offset_id, ptr_tensor_ty.clone(), offset_ty.clone(),
                );
                (res, ptr_tensor_ty)
            }
            // Scalar offset → regular addptr
            _ => {
                let scalar_ptr_ty = TritonType::Ptr(Box::new(elem_ty.clone()));
                let res = self.builder.build_addptr(
                    ptr_id, offset_id, scalar_ptr_ty.clone(), offset_ty.clone(),
                );
                (res, scalar_ptr_ty)
            }
        }
    }

    // ── Function call handling ───────────────────────────────────────

    fn walk_call(&mut self, call: &syn::ExprCall) -> (String, TritonType) {
        let func_expr = &call.func;
        let func_str = quote!(#func_expr).to_string();
        // Normalize whitespace for reliable matching.
        let func_str = func_str.replace(' ', "");

        if func_str.contains("program_id") {
            self.walk_program_id(call)
        } else if func_str.contains("arange") {
            self.walk_arange(call)
        } else if func_str.contains("zeros") {
            self.walk_zeros(call, func_expr)
        } else if func_str.contains("dot") {
            self.walk_dot(call)
        } else if func_str.contains("load") {
            self.walk_load(call)
        } else if func_str.contains("store") {
            self.walk_store(call);
            (String::new(), TritonType::Void)
        } else if func_str.contains("range") {
            // triton::range(start, end, step) — used in for loops but
            // also valid standalone as tt.make_range.
            self.walk_arange(call)
        } else if func_str.contains("sigmoid") {
            self.walk_sigmoid(call)
        } else if func_str.contains("sin") {
            self.walk_unary_math(call, "sin")
        } else if func_str.contains("cos") {
            self.walk_unary_math(call, "cos")
        } else if func_str.contains("tanh") {
            self.walk_unary_math(call, "tanh")
        } else if func_str.contains("exp") {
            self.walk_unary_math(call, "exp")
        } else if func_str.contains("log") {
            self.walk_unary_math(call, "log")
        } else if func_str.contains("sqrt") {
            self.walk_unary_math(call, "sqrt")
        } else if func_str.contains("atomic_add") {
            self.walk_atomic(call, "add")
        } else if func_str.contains("atomic_max") {
            self.walk_atomic(call, "max")
        } else if func_str.contains("maximum") {
            self.walk_maximum(call)
        } else if func_str.contains("relu") {
            self.walk_relu(call)
        } else if func_str.contains("where") {
            self.walk_where(call)
        } else if func_str.contains("sum") {
            self.walk_reduce(call, "sum")
        } else if func_str.contains("max") {
            self.walk_reduce(call, "max")
        } else {
            // Generic device function call.
            self.walk_generic_call(call, &func_str)
        }
    }

    fn walk_program_id(&mut self, call: &syn::ExprCall) -> (String, TritonType) {
        let axis = if let Some(arg) = call.args.first() {
            if let Expr::Lit(lit) = arg {
                if let Lit::Int(int_lit) = &lit.lit {
                    match int_lit.base10_digits() {
                        "0" => "x",
                        "1" => "y",
                        "2" => "z",
                        _ => "x",
                    }
                } else {
                    "x"
                }
            } else {
                "x"
            }
        } else {
            "x"
        };

        let res = self.builder.build_get_program_id(axis);
        (res, TritonType::I32)
    }

    fn walk_load(&mut self, call: &syn::ExprCall) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.is_empty() {
            return ("/* load: no args */".to_string(), TritonType::Void);
        }

        let (ptr_ssa, ptr_ty) = self.walk_expr(args[0]);

        // Optional mask (2nd arg)
        let mask = if args.len() >= 2 {
            let (mask_ssa, _mask_ty) = self.walk_expr(args[1]);
            Some(mask_ssa)
        } else {
            None
        };

        // Derive result type from pointer type:
        //   Tensor(shape, Ptr(elem)) → load returns Tensor(shape, elem)
        //   Ptr(elem) → load returns elem
        let result_ty = match &ptr_ty {
            TritonType::Tensor(shape, inner) => {
                let elem = inner.unwrap_ptr_elem();
                TritonType::Tensor(shape.clone(), Box::new(elem))
            }
            TritonType::Ptr(inner) => {
                *inner.clone()
            }
            _ => TritonType::F32, // fallback
        };

        let res = self.builder.build_load(
            &ptr_ssa,
            mask.as_deref(),
            ptr_ty,  // pass actual ptr type for the type annotation
        );
        (res, result_ty)
    }

    fn walk_store(&mut self, call: &syn::ExprCall) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.len() < 2 {
            return;
        }

        let (ptr_ssa, ptr_ty) = self.walk_expr(args[0]);
        let (val_ssa, _val_ty) = self.walk_expr(args[1]);

        // Optional mask (3rd arg)
        let mask = if args.len() >= 3 {
            let (mask_ssa, _mask_ty) = self.walk_expr(args[2]);
            Some(mask_ssa)
        } else {
            None
        };

        self.builder
            .build_store(&ptr_ssa, &val_ssa, mask.as_deref(), ptr_ty);
    }

    /// Handle `triton::atomic_add(ptr, val, mask)` or `triton::atomic_max(ptr, val, mask)`.
    ///
    /// Maps to `tt.atomic_rmw <op>, %ptr, %val, %mask`.
    /// The `kind` argument is `"add"` or `"max"`.
    fn walk_atomic(
        &mut self,
        call: &syn::ExprCall,
        kind: &str,
    ) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.len() < 2 {
            return (
                format!("/* atomic_{}: too few args */", kind),
                TritonType::Void,
            );
        }

        let (ptr_ssa, ptr_ty) = self.walk_expr(args[0]);
        let (val_ssa, _val_ty) = self.walk_expr(args[1]);

        // Optional mask (3rd arg)
        let mask = if args.len() >= 3 {
            let (mask_ssa, _mask_ty) = self.walk_expr(args[2]);
            Some(mask_ssa)
        } else {
            None
        };

        // Derive the value type from the pointer type:
        //   Tensor(shape, Ptr(elem)) → val_ty = Tensor(shape, elem)
        //   Ptr(elem) → val_ty = elem
        let val_ty = match &ptr_ty {
            TritonType::Tensor(shape, inner) => {
                let elem = inner.unwrap_ptr_elem();
                TritonType::Tensor(shape.clone(), Box::new(elem))
            }
            TritonType::Ptr(inner) => *inner.clone(),
            _ => TritonType::F32, // fallback
        };

        // Select the RMW operation name based on kind + float/int.
        let is_float = val_ty.is_float_elem();
        let rmw_op = match kind {
            "add" => if is_float { "fadd" } else { "add" },
            "max" => if is_float { "maximumf" } else { "maxsi" },
            _ => "add",
        };

        let res = self.builder.build_atomic_rmw(
            rmw_op,
            &ptr_ssa,
            &val_ssa,
            mask.as_deref(),
            ptr_ty,
            val_ty.clone(),
        );
        (res, val_ty)
    }

    fn walk_generic_call(
        &mut self,
        call: &syn::ExprCall,
        func_name: &str,
    ) -> (String, TritonType) {
        // Walk all call arguments.
        let mut arg_ids = Vec::new();
        let mut arg_types = Vec::new();

        for arg in &call.args {
            let (id, ty) = self.walk_expr(arg);
            arg_ids.push(id);
            arg_types.push(ty);
        }

        let arg_refs: Vec<&str> = arg_ids.iter().map(|s| s.as_str()).collect();

        // For now, assume device functions return F32.
        // TODO: look up the function signature for the actual return type.
        let ret_ty = TritonType::F32;

        let res = self.builder.build_call(
            func_name,
            &arg_refs,
            &arg_types,
            ret_ty.clone(),
        );
        (res, ret_ty)
    }

    // ── Matmul intrinsic call handlers ────────────────────────────────

    /// Handle `triton::arange(start, end)` → `tt.make_range`.
    fn walk_arange(&mut self, call: &syn::ExprCall) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();

        // Try to extract literal or constant start/end values.
        let start = args.first().and_then(|e| self.resolve_int_expr(e)).unwrap_or(0);
        let end = args.get(1).and_then(|e| self.resolve_int_expr(e)).unwrap_or(64);

        self.builder.build_make_range(start, end)
    }

    /// Handle `triton::zeros(M, N)` or `triton::zeros::<f16>(M, N)`.
    ///
    /// Extracts element type from turbofish generics if present,
    /// otherwise defaults to `F32`.
    fn walk_zeros(
        &mut self,
        call: &syn::ExprCall,
        func_expr: &Expr,
    ) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();

        let mut shape = Vec::new();
        for arg in &args {
            if let Some(val) = self.resolve_int_expr(arg) {
                shape.push(val as usize);
            } else {
                shape.push(64); // fallback
            }
        }
        if shape.is_empty() {
            shape = vec![64, 64];
        }

        // Extract element type from turbofish: triton::zeros::<f16>(...)
        let elem_ty = extract_turbofish_type(func_expr).unwrap_or(TritonType::F32);

        // Choose appropriate zero literal for the element type.
        let zero_literal = if elem_ty.is_float_elem() {
            "0.000000e+00"
        } else {
            "0"
        };

        self.builder
            .build_constant_dense(zero_literal, shape, elem_ty)
    }

    /// Handle `triton::dot(a, b, c)` → `tt.dot`.
    fn walk_dot(&mut self, call: &syn::ExprCall) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.len() < 3 {
            return ("/* dot: too few args */".to_string(), TritonType::Void);
        }

        let (a_id, a_ty) = self.walk_expr(args[0]);
        let (b_id, b_ty) = self.walk_expr(args[1]);
        let (c_id, c_ty) = self.walk_expr(args[2]);

        self.builder.build_dot(&a_id, &b_id, &c_id, a_ty, b_ty, c_ty)
    }

    // ── Math intrinsic call handlers ──────────────────────────────────

    /// Handle `triton::exp(x)`, `triton::log(x)`, `triton::sqrt(x)`.
    ///
    /// Walks the single argument, dispatches to the appropriate builder
    /// method, and preserves the input type for the result.
    fn walk_unary_math(&mut self, call: &syn::ExprCall, op: &str) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.is_empty() {
            return (format!("/* {}: no args */", op), TritonType::Void);
        }

        let (val_id, val_ty) = self.walk_expr(args[0]);

        let res = match op {
            "exp" => self.builder.build_exp(&val_id, val_ty.clone()),
            "log" => self.builder.build_log(&val_id, val_ty.clone()),
            "sqrt" => self.builder.build_sqrt(&val_id, val_ty.clone()),
            "sin" => self.builder.build_sin(&val_id, val_ty.clone()),
            "cos" => self.builder.build_cos(&val_id, val_ty.clone()),
            "tanh" => self.builder.build_tanh(&val_id, val_ty.clone()),
            _ => format!("/* unknown math op: {} */", op),
        };
        (res, val_ty)
    }

    /// Handle `triton::maximum(a, b)` → `arith.maximumf` or `arith.maxsi`.
    ///
    /// Walks both arguments, coerces types if needed (splat/broadcast),
    /// and dispatches to `build_maximum`.
    fn walk_maximum(&mut self, call: &syn::ExprCall) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.len() < 2 {
            return ("/* maximum: too few args */".to_string(), TritonType::Void);
        }

        let (mut lhs_id, mut lhs_ty) = self.walk_expr(args[0]);
        let (mut rhs_id, mut rhs_ty) = self.walk_expr(args[1]);

        // Coerce types to match (handles scalar-tensor splat, broadcasting)
        let result_ty = self.coerce_binary_operands(
            &mut lhs_id, &mut lhs_ty,
            &mut rhs_id, &mut rhs_ty,
        );

        let res = self.builder.build_maximum(&lhs_id, &rhs_id, result_ty.clone());
        (res, result_ty)
    }

    /// Handle `triton::relu(x)` → inline expansion to `maximum(x, 0.0)`.
    fn walk_relu(&mut self, call: &syn::ExprCall) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.is_empty() {
            return ("/* relu: no args */".to_string(), TritonType::Void);
        }

        let (val_id, val_ty) = self.walk_expr(args[0]);
        let res = self.builder.build_relu(&val_id, val_ty.clone());
        (res, val_ty)
    }

    /// Handle `triton::sigmoid(x)` → inline expansion to `1.0 / (1.0 + exp(-x))`.
    fn walk_sigmoid(&mut self, call: &syn::ExprCall) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.is_empty() {
            return ("/* sigmoid: no args */".to_string(), TritonType::Void);
        }

        let (val_id, val_ty) = self.walk_expr(args[0]);
        let res = self.builder.build_sigmoid(&val_id, val_ty.clone());
        (res, val_ty)
    }

    /// Handle `triton::where_(cond, true_val, false_val)` → `arith.select`.
    ///
    /// - Validates the condition is `I1` or `Tensor(_, I1)`.
    /// - Auto-splats if one of true_val/false_val is scalar and the other
    ///   is tensor.
    fn walk_where(&mut self, call: &syn::ExprCall) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.len() < 3 {
            return ("/* where: too few args */".to_string(), TritonType::Void);
        }

        let (cond_id, cond_ty) = self.walk_expr(args[0]);
        let (mut true_id, mut true_ty) = self.walk_expr(args[1]);
        let (mut false_id, mut false_ty) = self.walk_expr(args[2]);

        // ── Validate condition type: must be i1 or tensor<…xi1> ──────
        let is_i1 = match &cond_ty {
            TritonType::I1 => true,
            TritonType::Tensor(_, elem) => **elem == TritonType::I1,
            _ => false,
        };
        if !is_i1 {
            panic!(
                "triton::where condition must be I1 or tensor<…xi1>, got: {}",
                cond_ty
            );
        }

        // ── Auto-splat: coerce scalar vs tensor ─────────────────────
        let result_ty = self.coerce_binary_operands(
            &mut true_id, &mut true_ty,
            &mut false_id, &mut false_ty,
        );

        let res = self.builder.build_select(
            &cond_id, &true_id, &false_id, cond_ty, result_ty.clone(),
        );
        (res, result_ty)
    }

    /// Handle unary expressions like `-x` or `-10000.0`.
    ///
    /// For negated literals, directly emits a negative constant.
    /// For negated variables, emits `arith.negf` (float) or `0 - x` (int).
    fn walk_unary(&mut self, unary: &syn::ExprUnary) -> (String, TritonType) {
        match unary.op {
            syn::UnOp::Neg(_) => {
                // Special case: -literal → emit as a negative constant directly
                if let Expr::Lit(expr_lit) = &*unary.expr {
                    match &expr_lit.lit {
                        Lit::Float(f) => {
                            let neg_value = format!("-{}", f.base10_digits());
                            let res = self.builder.build_constant(&neg_value, TritonType::F32);
                            return (res, TritonType::F32);
                        }
                        Lit::Int(i) => {
                            let neg_value = format!("-{}", i.base10_digits());
                            let res = self.builder.build_constant(&neg_value, TritonType::I32);
                            return (res, TritonType::I32);
                        }
                        _ => {}
                    }
                }

                // General case: walk the inner expression, then negate
                let (val_id, val_ty) = self.walk_expr(&unary.expr);
                if val_ty.is_float_elem() {
                    let res = self.builder.build_negf(&val_id, val_ty.clone());
                    (res, val_ty)
                } else {
                    // Integer negation: 0 - x
                    let zero = self.builder.build_constant("0", TritonType::I32);
                    let res = self.builder.build_subi(&zero, &val_id, val_ty.clone());
                    (res, val_ty)
                }
            }
            _ => {
                let s = quote!(#unary).to_string();
                (format!("/* unsupported unary: {} */", s), TritonType::Void)
            }
        }
    }

    /// Handle `triton::sum(tensor, axis)` or `triton::max(tensor, axis)` → `tt.reduce`.
    ///
    /// Walks the tensor argument, resolves the axis as a compile-time
    /// integer (literal or constant), and emits a `tt.reduce` region.
    fn walk_reduce(
        &mut self,
        call: &syn::ExprCall,
        reduce_type: &str,
    ) -> (String, TritonType) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.len() < 2 {
            return (
                format!("/* {}: too few args */", reduce_type),
                TritonType::Void,
            );
        }

        // Walk the tensor operand.
        let (operand_id, operand_ty) = self.walk_expr(args[0]);

        // Resolve axis as a compile-time integer literal or constant.
        let axis = self
            .resolve_int_expr(args[1])
            .unwrap_or_else(|| {
                panic!(
                    "triton::{}: axis must be a compile-time integer literal or constant",
                    reduce_type
                )
            });

        let res = self.builder.build_reduce(&operand_id, axis, reduce_type, operand_ty);

        // Look up the result type that build_reduce registered.
        let result_ty = self
            .builder
            .symbols
            .lookup_var(&res)
            .map(|v| v.ty.clone())
            .unwrap_or(TritonType::Void);

        (res, result_ty)
    }

    // ── Method call handling ──────────────────────────────────────────

    /// Handle method calls like `expr.expand_dims(axis)` and `expr.splat()`.
    fn walk_method_call(&mut self, method: &syn::ExprMethodCall) -> (String, TritonType) {
        let method_name = method.method.to_string();

        // Walk the receiver expression first.
        let (src_id, src_ty) = self.walk_expr(&method.receiver);

        match method_name.as_str() {
            "expand_dims" => {
                let axis = method
                    .args
                    .first()
                    .and_then(extract_int_literal)
                    .unwrap_or(0) as usize;

                self.builder.build_expand_dims(&src_id, src_ty, axis)
            }
            "splat" => {
                // splat() broadcasts a scalar to a tensor.
                // Default shape if not specified, typically inferred from context.
                // We'll use a 64-element default or extract from args.
                let shape = if let Some(first_arg) = method.args.first() {
                    if let Some(val) = extract_int_literal(first_arg) {
                        vec![val as usize]
                    } else {
                        vec![64]
                    }
                } else {
                    vec![64]
                };

                self.builder.build_splat(&src_id, src_ty, shape)
            }
            "trans" => {
                // trans() transposes a 2-D tensor → tt.trans with reversed dims.
                self.builder.build_trans(&src_id, src_ty)
            }
            "cast" => {
                // .cast::<T>() — extract the target element type from the turbofish.
                let target_elem = method
                    .turbofish
                    .as_ref()
                    .and_then(|tf| {
                        tf.args.iter().find_map(|arg| {
                            if let syn::GenericArgument::Type(inner_ty) = arg {
                                Some(rust_type_to_triton(inner_ty))
                            } else {
                                None
                            }
                        })
                    })
                    .unwrap_or_else(|| {
                        panic!("cast requires a turbofish type parameter, e.g. .cast::<f16>()")
                    });

                // Build the full target type — if the source is a tensor,
                // keep the shape and replace only the element type.
                let target_ty = match &src_ty {
                    TritonType::Tensor(shape, _) => {
                        TritonType::Tensor(shape.clone(), Box::new(target_elem))
                    }
                    _ => target_elem,
                };

                self.builder.build_cast(&src_id, src_ty, target_ty)
            }
            _ => {
                // Unknown method — pass through as a comment.
                (
                    format!("/* unsupported method: {} */", method_name),
                    TritonType::Void,
                )
            }
        }
    }

    // ── Literal handling ─────────────────────────────────────────────

    fn walk_literal(&mut self, lit: &Lit) -> (String, TritonType) {
        match lit {
            Lit::Int(int_lit) => {
                let value = int_lit.base10_digits();
                let res = self.builder.build_constant(value, TritonType::I32);
                (res, TritonType::I32)
            }
            Lit::Float(float_lit) => {
                let value = float_lit.base10_digits();
                let res = self.builder.build_constant(value, TritonType::F32);
                (res, TritonType::F32)
            }
            _ => (
                "/* unsupported literal */".to_string(),
                TritonType::Void,
            ),
        }
    }

    // ── For loop handling ────────────────────────────────────────────

    /// Walk a `for k in triton::range(start, end, step) { ... }` loop,
    /// emitting an `scf.for` with iter_args for any variables mutated
    /// inside the loop body.
    fn walk_for_loop(&mut self, for_loop: &syn::ExprForLoop) -> (String, TritonType) {
        // ── 1. Extract the induction variable name ───────────────────
        let iv_pat = &for_loop.pat;
        let iv_name = quote!(#iv_pat).to_string().trim().to_string();

        // ── 2. Parse the iterator: triton::range(start, end, step) ──
        let (lb_id, ub_id, step_id) = self.extract_range_args(&for_loop.expr);

        // ── 2b. Cast i32 bounds to index (scf.for requires index type) ─
        let lb_idx = self.builder.build_index_cast(&lb_id, TritonType::I32, TritonType::Index);
        let ub_idx = self.builder.build_index_cast(&ub_id, TritonType::I32, TritonType::Index);
        let step_idx = self.builder.build_index_cast(&step_id, TritonType::I32, TritonType::Index);

        // ── 3. Detect mutations inside the loop body ────────────────
        let mutated_vars = detect_mutations(&for_loop.body);

        // ── 4. Collect iter_args: (block_arg_ssa, init_ssa, type) ────
        let mut iter_args: Vec<(String, String, TritonType)> = Vec::new();
        let mut mutated_info: Vec<(String, TritonType)> = Vec::new(); // (rust_name, ty)

        for var_name in &mutated_vars {
            if let Some(var) = self.builder.symbols.lookup_var(var_name) {
                let block_arg = self.builder.symbols.next_ssa();
                iter_args.push((block_arg, var.id.clone(), var.ty.clone()));
                mutated_info.push((var_name.clone(), var.ty.clone()));
            }
        }

        // ── 5. Begin building the loop body region ───────────────────
        self.builder.begin_region();
        self.builder.symbols.push_scope();

        // Register the induction variable as index type.
        let iv_ssa = self.builder.symbols.next_ssa();
        self.builder
            .symbols
            .insert_var(&format!("__iv_{}", iv_name), iv_ssa.clone(), TritonType::Index);

        // Cast the index IV back to i32 for use in the loop body.
        let iv_i32 = self.builder.build_index_cast(&iv_ssa, TritonType::Index, TritonType::I32);
        self.builder
            .symbols
            .insert_var(&iv_name, iv_i32.clone(), TritonType::I32);

        // Register iter_arg block arguments inside the loop scope.
        for (i, (block_arg, _init, ty)) in iter_args.iter().enumerate() {
            let (rust_name, _) = &mutated_info[i];
            self.builder
                .symbols
                .insert_var(rust_name, block_arg.clone(), ty.clone());
        }

        // ── 6. Walk the loop body ────────────────────────────────────
        for stmt in &for_loop.body.stmts {
            self.walk_stmt(stmt);
        }

        // ── 7. Emit scf.yield with final SSA ids of mutated vars ────
        let yield_ids: Vec<String> = mutated_info
            .iter()
            .map(|(name, _)| {
                self.builder
                    .symbols
                    .lookup_var(name)
                    .map(|v| v.id)
                    .unwrap_or_default()
            })
            .collect();
        let yield_types: Vec<TritonType> = mutated_info
            .iter()
            .map(|(_, ty)| ty.clone())
            .collect();

        let yield_refs: Vec<&str> = yield_ids.iter().map(|s| s.as_str()).collect();
        self.builder.build_scf_yield(&yield_refs, &yield_types);

        // ── 8. End region and scope ──────────────────────────────────
        self.builder.symbols.pop_scope();
        let body = self.builder.end_region();

        // ── 9. Build the scf.for operation ───────────────────────────
        let result_ids = self.builder.build_scf_for(
            &iv_ssa, &lb_idx, &ub_idx, &step_idx, &iter_args, body,
        );

        // ── 10. Update parent scope bindings to scf.for results ─────
        for (i, (rust_name, ty)) in mutated_info.iter().enumerate() {
            if let Some(res_id) = result_ids.get(i) {
                self.builder
                    .symbols
                    .insert_var(rust_name, res_id.clone(), ty.clone());
            }
        }

        // scf.for itself doesn't produce a single "result" in the
        // expression sense; return the first result id or empty.
        if let Some(first) = result_ids.first() {
            let ty = mutated_info
                .first()
                .map(|(_, t)| t.clone())
                .unwrap_or(TritonType::Void);
            (first.clone(), ty)
        } else {
            (String::new(), TritonType::Void)
        }
    }

    /// Extract `(lb, ub, step)` SSA ids from a `triton::range(start, end, step)` call.
    /// Falls back to reasonable defaults if the pattern doesn't match.
    fn extract_range_args(&mut self, iter_expr: &Expr) -> (String, String, String) {
        if let Expr::Call(call) = iter_expr {
            let args: Vec<&Expr> = call.args.iter().collect();
            match args.len() {
                3 => {
                    let (lb, _) = self.walk_expr(args[0]);
                    let (ub, _) = self.walk_expr(args[1]);
                    let (step, _) = self.walk_expr(args[2]);
                    (lb, ub, step)
                }
                2 => {
                    // range(start, end) — default step = 1
                    let (lb, _) = self.walk_expr(args[0]);
                    let (ub, _) = self.walk_expr(args[1]);
                    let step = self.builder.build_constant("1", TritonType::I32);
                    (lb, ub, step)
                }
                _ => {
                    let c0 = self.builder.build_constant("0", TritonType::I32);
                    let c1 = self.builder.build_constant("1", TritonType::I32);
                    (c0.clone(), c1.clone(), c0)
                }
            }
        } else {
            let c0 = self.builder.build_constant("0", TritonType::I32);
            let c1 = self.builder.build_constant("1", TritonType::I32);
            (c0.clone(), c1.clone(), c0)
        }
    }

    // ── Compile-time constant resolution ─────────────────────────────

    /// Try to resolve an expression to a compile-time integer value.
    ///
    /// Handles two cases:
    /// 1. Integer literals (e.g. `0`, `64`)
    /// 2. Identifiers that map to constants from `#[kernel(BLOCK_SIZE = 64)]`
    ///
    /// This is a constant-aware replacement for `extract_int_literal`.
    fn resolve_int_expr(&self, expr: &Expr) -> Option<i32> {
        // Case 1: direct integer literal
        if let Some(val) = extract_int_literal(expr) {
            return Some(val);
        }
        // Case 2: identifier referencing a compile-time constant
        if let Expr::Path(path) = expr {
            let name = path_to_string(path);
            if let Some(lit) = self.constants.get(&name) {
                if let Lit::Int(int_lit) = lit {
                    return int_lit.base10_digits().parse().ok();
                }
            }
        }
        None
    }
}

// ═════════════════════════════════════════════════════════════════════
// Utility functions
// ═════════════════════════════════════════════════════════════════════

/// Convert a `syn::Type` to the corresponding [`TritonType`].
///
/// Uses `syn` AST inspection (not string matching) for reliable
/// extraction of generic type parameters.
///
/// Handles the common Rust types used in Triton DSL kernels:
/// - `&Tensor<f32>` / `&mut Tensor<f32>` → `Ptr(F32)`
/// - `&Tensor<f16>` → `Ptr(F16)`
/// - `&Tensor<i32>` → `Ptr(I32)`
/// - `&Tensor` (bare, no generic) → `Ptr(F32)` (backward compat)
/// - `usize`, `u32`, `i32` → `I32`
/// - `f32` → `F32`
/// - `f16` → `F16`
/// - `bool` → `I1`
pub fn rust_type_to_triton(ty: &syn::Type) -> TritonType {
    match ty {
        // Peel off references: &T, &mut T → recurse on inner type
        syn::Type::Reference(ref_ty) => rust_type_to_triton(&ref_ty.elem),

        // Path types: Tensor<T>, f32, i32, etc.
        syn::Type::Path(type_path) => {
            if let Some(segment) = type_path.path.segments.last() {
                let ident = segment.ident.to_string();
                match ident.as_str() {
                    "Tensor" => {
                        // Extract generic type parameter if present
                        let elem_ty = extract_generic_type_arg(segment)
                            .unwrap_or(TritonType::F32);
                        TritonType::Ptr(Box::new(elem_ty))
                    }
                    "f32" => TritonType::F32,
                    "f16" => TritonType::F16,
                    "i32" => TritonType::I32,
                    "u32" | "usize" => TritonType::I32,
                    "bool" => TritonType::I1,
                    _ => TritonType::I32, // conservative default
                }
            } else {
                TritonType::I32 // conservative default
            }
        }

        // Fallback for other type forms
        _ => {
            // Fall back to string matching for unusual type syntax
            let ty_str = quote!(#ty).to_string();
            if ty_str.contains("Tensor") {
                TritonType::Ptr(Box::new(TritonType::F32))
            } else if ty_str.contains("f32") {
                TritonType::F32
            } else if ty_str.contains("f16") {
                TritonType::F16
            } else {
                TritonType::I32
            }
        }
    }
}

/// Extract the first generic type argument from a path segment.
///
/// For `Tensor<f16>`, returns `Some(TritonType::F16)`.
/// For `Tensor` (no generics), returns `None`.
fn extract_generic_type_arg(segment: &syn::PathSegment) -> Option<TritonType> {
    if let syn::PathArguments::AngleBracketed(ref args) = segment.arguments {
        for arg in &args.args {
            if let syn::GenericArgument::Type(inner_ty) = arg {
                return Some(rust_type_to_triton(inner_ty));
            }
        }
    }
    None
}

/// Extract a turbofish type parameter from a function call expression.
///
/// For `triton::zeros::<f16>(...)`, returns `Some(TritonType::F16)`.
/// For `triton::zeros(...)` (no turbofish), returns `None`.
fn extract_turbofish_type(func_expr: &Expr) -> Option<TritonType> {
    if let Expr::Path(expr_path) = func_expr {
        // The turbofish is on the last segment: `zeros::<f16>`
        if let Some(segment) = expr_path.path.segments.last() {
            return extract_generic_type_arg(segment);
        }
    }
    None
}

/// Extracts the last segment of a path expression as a string.
/// E.g. `triton::program_id` → `"program_id"`, `pid` → `"pid"`.
fn path_to_string(path: &syn::ExprPath) -> String {
    path.path
        .segments
        .last()
        .map(|s| s.ident.to_string())
        .unwrap_or_default()
}

/// Extracts the full qualified path as a string.
/// E.g. `triton::load` → `"triton::load"`.
fn path_to_full_string(path: &syn::ExprPath) -> String {
    path.path
        .segments
        .iter()
        .map(|s| s.ident.to_string())
        .collect::<Vec<_>>()
        .join("::")
}

/// Check whether a `TritonType` is a pointer type.
fn is_ptr_type(ty: &TritonType) -> bool {
    matches!(ty, TritonType::Ptr(_))
}

/// Check whether a `TritonType` is a float type (F32 or F16).
fn is_float_type(ty: &TritonType) -> bool {
    matches!(ty, TritonType::F32 | TritonType::F16)
}

/// Unwrap the element type from a `Ptr(elem)` type.
/// Returns I32 as a fallback if the type is not a pointer.
fn unwrap_ptr_elem(ty: &TritonType) -> TritonType {
    match ty {
        TritonType::Ptr(inner) => *inner.clone(),
        _ => TritonType::I32,
    }
}

/// Extract a variable name from an expression (for assignment LHS).
fn expr_to_var_name(expr: &Expr) -> Option<String> {
    if let Expr::Path(path) = expr {
        Some(path_to_string(path))
    } else {
        None
    }
}

/// Try to extract a compile-time integer literal from a syn expression.
fn extract_int_literal(expr: &Expr) -> Option<i32> {
    if let Expr::Lit(expr_lit) = expr {
        if let Lit::Int(int_lit) = &expr_lit.lit {
            return int_lit.base10_digits().parse().ok();
        }
    }
    None
}

/// Scan a block for assignment statements (`x = expr;`) and collect
/// the names of variables being assigned to.
///
/// These are the "mutated" variables that need to be carried as
/// `iter_args` in an `scf.for` loop.
pub fn detect_mutations(block: &syn::Block) -> Vec<String> {
    let mut mutated = HashSet::new();
    for stmt in &block.stmts {
        collect_assigns_in_stmt(stmt, &mut mutated);
    }
    let mut result: Vec<String> = mutated.into_iter().collect();
    result.sort(); // deterministic ordering
    result
}

/// Recursively collect assignment target names from a statement.
fn collect_assigns_in_stmt(stmt: &Stmt, out: &mut HashSet<String>) {
    match stmt {
        Stmt::Expr(expr, _) => collect_assigns_in_expr(expr, out),
        Stmt::Local(local) => {
            if let Some(init) = &local.init {
                collect_assigns_in_expr(&init.expr, out);
            }
        }
        _ => {}
    }
}

/// Recursively collect assignment target names from an expression.
fn collect_assigns_in_expr(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Assign(assign) => {
            if let Some(name) = expr_to_var_name(&assign.left) {
                out.insert(name);
            }
            collect_assigns_in_expr(&assign.right, out);
        }
        Expr::Binary(bin) => {
            collect_assigns_in_expr(&bin.left, out);
            collect_assigns_in_expr(&bin.right, out);
        }
        Expr::Call(call) => {
            for arg in &call.args {
                collect_assigns_in_expr(arg, out);
            }
        }
        Expr::Block(block) => {
            for stmt in &block.block.stmts {
                collect_assigns_in_stmt(stmt, out);
            }
        }
        _ => {}
    }
}

// ═════════════════════════════════════════════════════════════════════
// Tests
// ═════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use syn::Lit;

    /// Helper: parse a `quote!`-d function, walk it, return the MLIR text.
    fn walk_and_finish(tokens: proc_macro2::TokenStream, is_public: bool) -> String {
        let func: syn::ItemFn = syn::parse2(tokens).expect("failed to parse test function");
        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, is_public);
        }
        builder.finish()
    }

    /// Helper: parse with constants, walk, return MLIR text.
    fn walk_and_finish_with_constants(
        tokens: proc_macro2::TokenStream,
        is_public: bool,
        constants: HashMap<String, Lit>,
    ) -> String {
        let func: syn::ItemFn = syn::parse2(tokens).expect("failed to parse test function");
        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, constants);
            walker.walk_fn(&func, is_public);
        }
        builder.finish()
    }

    // ── Full kernel walk ─────────────────────────────────────────────

    #[test]
    fn walk_simple_add_kernel() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn add_kernel(a: &Tensor, b: &Tensor, c: &Tensor, N: usize) {
                    let pid = triton::program_id(0);
                    let offset = pid * 128;
                    let mask = offset < N;
                    let a_ptr = a + offset;
                    let a_val = triton::load(a_ptr, mask);
                    let b_ptr = b + offset;
                    let b_val = triton::load(b_ptr, mask);
                    let res = a_val + b_val;
                    let c_ptr = c + offset;
                    triton::store(c_ptr, res, mask);
                }
            },
            true,
        );

        eprintln!("--- Generated MLIR ---\n{}", mlir);

        assert!(mlir.contains("module {"));
        assert!(mlir.contains("tt.func public @add_kernel"));
        assert!(mlir.contains("tt.get_program_id x"));
        assert!(mlir.contains("arith.constant 128"));
        assert!(mlir.contains("arith.muli"));
        assert!(mlir.contains("arith.cmpi slt,"));
        assert!(mlir.contains("tt.addptr"));
        assert!(mlir.contains("tt.load"));
        assert!(mlir.contains("arith.addf")); // float add from loaded values
        assert!(mlir.contains("tt.store"));
        assert!(mlir.contains("tt.return"));
    }

    // ── Let bindings ─────────────────────────────────────────────────

    #[test]
    fn walk_let_bindings() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn test_fn(x: i32, y: i32) {
                let z = x + y;
            }
        })
        .unwrap();

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, false);
        }

        // `z` should be registered in the symbol table.
        let var = builder.symbols.lookup_var("z");
        assert!(var.is_some(), "z should be in the symbol table");
        let var = var.unwrap();
        assert_eq!(var.ty, TritonType::I32);

        let mlir = builder.finish();
        assert!(mlir.contains("arith.addi"));
    }

    // ── Binary type dispatch ─────────────────────────────────────────

    #[test]
    fn walk_expr_binary_type_dispatch() {
        // Float addition
        let float_mlir = walk_and_finish(
            quote::quote! {
                fn test_fn(a: f32, b: f32) {
                    let c = a + b;
                }
            },
            false,
        );
        assert!(
            float_mlir.contains("arith.addf"),
            "f32 + f32 should use addf"
        );

        // Integer addition
        let int_mlir = walk_and_finish(
            quote::quote! {
                fn test_fn(a: i32, b: i32) {
                    let c = a + b;
                }
            },
            false,
        );
        assert!(
            int_mlir.contains("arith.addi"),
            "i32 + i32 should use addi"
        );
    }

    // ── program_id call ──────────────────────────────────────────────

    #[test]
    fn walk_expr_call_program_id() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let pid = triton::program_id(0);
                }
            },
            false,
        );
        assert!(
            mlir.contains("tt.get_program_id x"),
            "triton::program_id(0) should emit tt.get_program_id x"
        );
    }

    // ── Literal emission ─────────────────────────────────────────────

    #[test]
    fn walk_expr_literal() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let x = 42;
                    let y = 3.14;
                }
            },
            false,
        );
        assert!(mlir.contains("arith.constant 42 : i32"));
        assert!(mlir.contains("arith.constant 3.14 : f32"));
    }

    // ── Mutation detection ───────────────────────────────────────────

    #[test]
    fn detect_mutations_basic() {
        let block: syn::Block = syn::parse2(quote::quote! {
            {
                let x = a + b;
                acc = acc + x;
                other = other * 2;
            }
        })
        .unwrap();

        let mutations = detect_mutations(&block);
        assert!(mutations.contains(&"acc".to_string()));
        assert!(mutations.contains(&"other".to_string()));
        assert!(!mutations.contains(&"x".to_string())); // let binding, not assignment
    }

    // ── For loop walk ────────────────────────────────────────────────

    #[test]
    fn walk_for_loop_simple() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn(N: i32) {
                    let acc = 0;
                    for k in triton::range(0, N, 1) {
                        acc = acc + k;
                    }
                }
            },
            false,
        );

        eprintln!("--- For loop MLIR ---\n{}", mlir);

        assert!(mlir.contains("scf.for"), "should contain scf.for");
        assert!(mlir.contains("iter_args"), "should contain iter_args");
        assert!(mlir.contains("scf.yield"), "should contain scf.yield");
    }

    #[test]
    fn walk_for_loop_post_binding() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn test_fn(N: i32) {
                let acc = 0;
                for k in triton::range(0, N, 1) {
                    acc = acc + k;
                }
                let result = acc + 1;
            }
        })
        .unwrap();

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, false);
        }

        // After the loop, `acc` should point to the scf.for result,
        // not the initial constant.
        let var = builder.symbols.lookup_var("acc");
        assert!(var.is_some(), "acc should still be in scope after loop");
        let acc = var.unwrap();
        // The scf.for result id should NOT be the initial `%0` constant.
        assert_ne!(acc.id, "%0", "acc should be updated to scf.for result");

        let mlir = builder.finish();
        eprintln!("--- Post-binding MLIR ---\n{}", mlir);
        // Verify that the post-loop `acc + 1` reference uses the scf.for result.
        assert!(mlir.contains("arith.addi"));
    }

    // ── Matmul op tests ──────────────────────────────────────────────

    #[test]
    fn walk_arange() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let r = triton::arange(0, 64);
                }
            },
            false,
        );
        eprintln!("--- arange MLIR ---\n{}", mlir);
        assert!(mlir.contains("tt.make_range"), "should emit tt.make_range");
        assert!(mlir.contains("tensor<64xi32>"), "should have 64-element range type");
    }

    #[test]
    fn walk_zeros() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let z = triton::zeros(64, 64);
                }
            },
            false,
        );
        eprintln!("--- zeros MLIR ---\n{}", mlir);
        assert!(mlir.contains("arith.constant"), "should emit arith.constant");
        assert!(mlir.contains("dense<0.000000e+00>"), "should have dense zeros");
        assert!(mlir.contains("tensor<64x64xf32>"), "should have 64x64 tensor type");
    }

    #[test]
    fn walk_expand_dims() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let r = triton::arange(0, 64);
                    let r_col = r.expand_dims(1);
                }
            },
            false,
        );
        eprintln!("--- expand_dims MLIR ---\n{}", mlir);
        assert!(mlir.contains("tt.expand_dims"), "should emit tt.expand_dims");
        assert!(mlir.contains("tensor<64x1xi32>"), "should have expanded dims type");
    }

    #[test]
    fn walk_dot() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let a = triton::zeros(64, 32);
                    let b = triton::zeros(32, 64);
                    let c = triton::zeros(64, 64);
                    let result = triton::dot(a, b, c);
                }
            },
            false,
        );
        eprintln!("--- dot MLIR ---\n{}", mlir);
        assert!(mlir.contains("tt.dot"), "should emit tt.dot");
    }

    // ── Full matmul kernel ───────────────────────────────────────────

    #[test]
    fn walk_matmul_kernel() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn matmul(
                    a: &Tensor, b: &Tensor, c: &Tensor,
                    M: i32, N: i32, K: i32
                ) {
                    // Block tile indices
                    let pid_m = triton::program_id(0);
                    let pid_n = triton::program_id(1);

                    // Offsets for this tile
                    let offs_m = triton::arange(0, 64);
                    let offs_n = triton::arange(0, 64);
                    let offs_k = triton::arange(0, 32);

                    // Row/col pointers: expand_dims for broadcasting
                    let offs_m_col = offs_m.expand_dims(1);
                    let offs_n_row = offs_n.expand_dims(0);

                    // Initialize accumulator
                    let acc = triton::zeros(64, 64);

                    // Main loop over K dimension
                    for k in triton::range(0, K, 32) {
                        // Load A and B tiles
                        let a_ptr = a + offs_m;
                        let a_tile = triton::load(a_ptr, offs_m);
                        let b_ptr = b + offs_n;
                        let b_tile = triton::load(b_ptr, offs_n);

                        // Accumulate
                        acc = triton::dot(a_tile, b_tile, acc);
                    }

                    // Store result
                    let c_ptr = c + offs_m;
                    triton::store(c_ptr, acc, offs_m);
                }
            },
            true,
        );

        eprintln!("═══ Generated Matmul MLIR ═══\n{}", mlir);

        // Structural checks
        assert!(mlir.contains("module {"), "should have module wrapper");
        assert!(mlir.contains("tt.func public @matmul"), "should have public matmul func");

        // Program IDs
        assert!(mlir.contains("tt.get_program_id x"), "should have program_id x");
        assert!(mlir.contains("tt.get_program_id y"), "should have program_id y");

        // Range creation
        assert!(mlir.contains("tt.make_range"), "should have tt.make_range");

        // Expand dims
        assert!(mlir.contains("tt.expand_dims"), "should have tt.expand_dims");

        // Zeros / dense constant
        assert!(mlir.contains("dense<0.000000e+00>"), "should have zeros constant");
        assert!(mlir.contains("tensor<64x64xf32>"), "should have 64x64 tensor");

        // Loop
        assert!(mlir.contains("scf.for"), "should have scf.for loop");
        assert!(mlir.contains("iter_args"), "should have iter_args for acc");
        assert!(mlir.contains("scf.yield"), "should have scf.yield");

        // Dot product
        assert!(mlir.contains("tt.dot"), "should have tt.dot");

        // Memory ops
        assert!(mlir.contains("tt.load"), "should have tt.load");
        assert!(mlir.contains("tt.store"), "should have tt.store");
        assert!(mlir.contains("tt.addptr"), "should have tt.addptr");

        // Return
        assert!(mlir.contains("tt.return"), "should have tt.return");
    }

    // ── Comparison operator tests ─────────────────────────────────────

    #[test]
    fn walk_all_comparison_ops() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn(a: i32, b: i32) {
                    let lt = a < b;
                    let gt = a > b;
                    let le = a <= b;
                    let ge = a >= b;
                    let eq = a == b;
                    let ne = a != b;
                }
            },
            false,
        );

        eprintln!("--- Comparison ops MLIR ---\n{}", mlir);

        assert!(mlir.contains("arith.cmpi slt,"), "should emit slt for <");
        assert!(mlir.contains("arith.cmpi sgt,"), "should emit sgt for >");
        assert!(mlir.contains("arith.cmpi sle,"), "should emit sle for <=");
        assert!(mlir.contains("arith.cmpi sge,"), "should emit sge for >=");
        assert!(mlir.contains("arith.cmpi eq,"), "should emit eq for ==");
        assert!(mlir.contains("arith.cmpi ne,"), "should emit ne for !=");
    }

    #[test]
    fn walk_comparison_result_i1_type() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn test_fn(a: i32, b: i32) {
                let mask = a < b;
            }
        })
        .unwrap();

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, false);
        }

        let var = builder.symbols.lookup_var("mask");
        assert!(var.is_some(), "mask should be in the symbol table");
        let var = var.unwrap();
        assert_eq!(
            var.ty,
            TritonType::I1,
            "comparison result should have I1 type"
        );
    }

    #[test]
    fn walk_masked_load_with_comparison() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn(ptr: &Tensor, N: usize) {
                    let pid = triton::program_id(0);
                    let offset = pid * 64;
                    let mask = offset < N;
                    let val = triton::load(ptr + offset, mask);
                }
            },
            true,
        );

        eprintln!("--- Masked load MLIR ---\n{}", mlir);

        assert!(mlir.contains("arith.cmpi slt,"), "should have comparison");
        assert!(mlir.contains("tt.load"), "should have load");
    }

    #[test]
    fn walk_masked_store_with_comparison() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn(ptr: &Tensor, val: &Tensor, N: usize) {
                    let pid = triton::program_id(0);
                    let offset = pid * 64;
                    let mask = offset < N;
                    let out_ptr = ptr + offset;
                    triton::store(out_ptr, val + offset, mask);
                }
            },
            true,
        );

        eprintln!("--- Masked store MLIR ---\n{}", mlir);

        assert!(mlir.contains("arith.cmpi slt,"), "should have comparison");
        assert!(mlir.contains("tt.store"), "should have store");
    }

    // ── Type propagation tests ────────────────────────────────────────

    #[test]
    fn parse_tensor_f32_generic() {
        let ty: syn::Type = syn::parse_str("&Tensor<f32>").unwrap();
        assert_eq!(
            rust_type_to_triton(&ty),
            TritonType::Ptr(Box::new(TritonType::F32)),
        );
    }

    #[test]
    fn parse_tensor_f16_generic() {
        let ty: syn::Type = syn::parse_str("&Tensor<f16>").unwrap();
        assert_eq!(
            rust_type_to_triton(&ty),
            TritonType::Ptr(Box::new(TritonType::F16)),
        );
    }

    #[test]
    fn parse_tensor_i32_generic() {
        let ty: syn::Type = syn::parse_str("&Tensor<i32>").unwrap();
        assert_eq!(
            rust_type_to_triton(&ty),
            TritonType::Ptr(Box::new(TritonType::I32)),
        );
    }

    #[test]
    fn parse_tensor_bare_backward_compat() {
        let ty: syn::Type = syn::parse_str("&Tensor").unwrap();
        assert_eq!(
            rust_type_to_triton(&ty),
            TritonType::Ptr(Box::new(TritonType::F32)),
            "bare &Tensor should default to Ptr(F32)"
        );
    }

    #[test]
    fn parse_mut_tensor_f16() {
        let ty: syn::Type = syn::parse_str("&mut Tensor<f16>").unwrap();
        assert_eq!(
            rust_type_to_triton(&ty),
            TritonType::Ptr(Box::new(TritonType::F16)),
        );
    }

    #[test]
    fn parse_scalar_types() {
        assert_eq!(rust_type_to_triton(&syn::parse_str("f32").unwrap()), TritonType::F32);
        assert_eq!(rust_type_to_triton(&syn::parse_str("f16").unwrap()), TritonType::F16);
        assert_eq!(rust_type_to_triton(&syn::parse_str("i32").unwrap()), TritonType::I32);
        assert_eq!(rust_type_to_triton(&syn::parse_str("usize").unwrap()), TritonType::I32);
        assert_eq!(rust_type_to_triton(&syn::parse_str("bool").unwrap()), TritonType::I1);
    }

    #[test]
    fn walk_kernel_f16_signature() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn kernel(a: &Tensor<f16>, b: &Tensor<f16>) {
                    let _ = triton::program_id(0);
                }
            },
            true,
        );

        eprintln!("--- f16 kernel MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("!tt.ptr<f16>"),
            "f16 tensor should produce !tt.ptr<f16> in signature"
        );
    }

    #[test]
    fn walk_kernel_i32_tensor_signature() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn kernel(a: &Tensor<i32>) {
                    let _ = triton::program_id(0);
                }
            },
            true,
        );

        eprintln!("--- i32 tensor kernel MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("!tt.ptr<i32>"),
            "i32 tensor should produce !tt.ptr<i32> in signature"
        );
    }

    #[test]
    fn walk_zeros_with_turbofish_f16() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let z = triton::zeros::<f16>(64, 64);
                }
            },
            false,
        );

        eprintln!("--- zeros f16 MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("tensor<64x64xf16>"),
            "zeros::<f16> should produce tensor<64x64xf16>"
        );
    }

    #[test]
    fn walk_zeros_default_f32() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let z = triton::zeros(64, 64);
                }
            },
            false,
        );

        assert!(
            mlir.contains("tensor<64x64xf32>"),
            "zeros without turbofish should default to f32"
        );
    }

    #[test]
    fn walk_zeros_i32_turbofish() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let z = triton::zeros::<i32>(64, 64);
                }
            },
            false,
        );

        eprintln!("--- zeros i32 MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("tensor<64x64xi32>"),
            "zeros::<i32> should produce tensor<64x64xi32>"
        );
        // Integer zeros should use "0" not "0.000000e+00"
        assert!(
            mlir.contains("dense<0>"),
            "integer zeros should use dense<0>"
        );
    }

    #[test]
    #[should_panic(expected = "Type mismatch")]
    fn type_mismatch_panics() {
        // This should panic because we're trying to add f32 and i32 tensors
        walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let a = triton::zeros(64, 64);           // f32 by default
                    let b = triton::zeros::<i32>(64, 64);    // i32
                    let c = a + b;                           // type mismatch!
                }
            },
            false,
        );
    }

    // ── Constant resolution tests ─────────────────────────────────────

    #[test]
    fn walk_arange_with_constant() {
        let mut constants = HashMap::new();
        constants.insert(
            "BLOCK_SIZE".to_string(),
            Lit::Int(syn::LitInt::new("64", proc_macro2::Span::call_site())),
        );

        let mlir = walk_and_finish_with_constants(
            quote::quote! {
                fn test_fn() {
                    let r = triton::arange(0, BLOCK_SIZE);
                }
            },
            false,
            constants,
        );

        eprintln!("--- arange with constant MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("tensor<64xi32>"),
            "BLOCK_SIZE should resolve to 64 in make_range"
        );
    }

    #[test]
    fn walk_constant_resolves_to_arith_constant() {
        let mut constants = HashMap::new();
        constants.insert(
            "BLOCK_SIZE".to_string(),
            Lit::Int(syn::LitInt::new("64", proc_macro2::Span::call_site())),
        );

        let mlir = walk_and_finish_with_constants(
            quote::quote! {
                fn test_fn(pid: i32) {
                    let offset = pid * BLOCK_SIZE;
                }
            },
            false,
            constants,
        );

        eprintln!("--- constant in expr MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("arith.constant 64 : i32"),
            "BLOCK_SIZE in expression should emit arith.constant 64"
        );
    }

    // ── Integration test: masked vector add ───────────────────────────

    #[test]
    fn walk_masked_vector_add_with_constants() {
        let mut constants = HashMap::new();
        constants.insert(
            "BLOCK_SIZE".to_string(),
            Lit::Int(syn::LitInt::new("64", proc_macro2::Span::call_site())),
        );

        let mlir = walk_and_finish_with_constants(
            quote::quote! {
                fn add_vectors_safe(
                    a: &Tensor<f32>,
                    b: &Tensor<f32>,
                    c: &mut Tensor<f32>,
                    N: i32,
                ) {
                    let pid = triton::program_id(0);
                    let offset = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);

                    // cmpi: offset < N → tensor<64xi1>
                    let mask = offset < N;

                    // masked loads
                    let a_val = triton::load(a + offset, mask);
                    let b_val = triton::load(b + offset, mask);

                    let res = a_val + b_val;
                    triton::store(c + offset, res, mask);
                }
            },
            true,
            constants,
        );

        eprintln!("═══ Masked Vector Add MLIR ═══\n{}", mlir);

        // BLOCK_SIZE constant resolved → tensor<64xi32>
        assert!(
            mlir.contains("tensor<64xi32>"),
            "make_range should produce tensor<64xi32> from BLOCK_SIZE=64"
        );

        // Comparison on tensor<64xi32> operands (result type tensor<64xi1>
        // is tracked internally but arith.cmpi prints the operand type)
        assert!(
            mlir.contains("arith.cmpi slt,"),
            "offset < N should produce arith.cmpi slt"
        );
        assert!(
            mlir.contains("arith.cmpi slt,") && mlir.contains("tensor<64xi32>"),
            "comparison should operate on tensor<64xi32> operands"
        );

        // Masked loads
        assert!(
            mlir.contains("tt.load"),
            "should emit tt.load for masked vector loads"
        );

        // Masked store
        assert!(
            mlir.contains("tt.store"),
            "should emit tt.store for masked vector store"
        );

        // Pointer arithmetic
        assert!(
            mlir.contains("tt.addptr"),
            "ptr + offset should produce tt.addptr"
        );

        // Return
        assert!(mlir.contains("tt.return"), "should have tt.return");

        // Public function
        assert!(
            mlir.contains("tt.func public @add_vectors_safe"),
            "should be a public kernel function"
        );
    }

    // ── Math dialect integration tests ─────────────────────────────────

    #[test]
    fn walk_exp_call() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn(ptr: &Tensor) {
                    let pid = triton::program_id(0);
                    let offset = triton::arange(0, 64);
                    let val = triton::load(ptr + offset);
                    let result = triton::exp(val);
                }
            },
            false,
        );

        eprintln!("--- exp MLIR ---\n{}", mlir);

        assert!(mlir.contains("math.exp"), "triton::exp should emit math.exp");
        assert!(
            mlir.contains("tensor<64xf32>"),
            "exp result should preserve tensor type"
        );
    }

    #[test]
    fn walk_maximum_call() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn test_fn() {
                let a = triton::zeros(64, 64);
                let b = triton::zeros(64, 64);
                let result = triton::maximum(a, b);
            }
        })
        .unwrap();

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, false);
        }

        // Verify type propagation: result should be tensor<64x64xf32>
        let var = builder.symbols.lookup_var("result");
        assert!(var.is_some(), "result should be in scope");
        let var = var.unwrap();
        assert_eq!(
            var.ty,
            TritonType::Tensor(vec![64, 64], Box::new(TritonType::F32)),
            "maximum result should preserve tensor<64x64xf32> type"
        );

        let mlir = builder.finish();
        eprintln!("--- maximum MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("arith.maximumf"),
            "triton::maximum with f32 should emit arith.maximumf"
        );
    }

    // ── Comprehensive math ops integration tests ──────────────────────

    /// Exercises `exp`, `log`, `sqrt`, and `maximum` in a softmax-style kernel
    /// and verifies: correct MLIR op names, type preservation, and
    /// consistent SSA structure.
    #[test]
    fn walk_softmax_pattern() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn softmax_kernel(
                    input: &Tensor<f32>,
                    output: &mut Tensor<f32>,
                    N: i32
                ) {
                    let pid = triton::program_id(0);
                    let offsets = pid * 64 + triton::arange(0, 64);
                    let mask = offsets < N;

                    let x = triton::load(input + offsets, mask);

                    // Softmax step 1: find max for numerical stability
                    // Use a scalar 0.0 — auto-splatted to tensor<64xf32>
                    let x_max = triton::maximum(x, 0.0);

                    // Softmax step 2: exp(x - x_max)
                    let x_shifted = x - x_max;
                    let exp_x = triton::exp(x_shifted);

                    // Softmax step 3: log of sum (for log-softmax)
                    let log_sum = triton::log(exp_x);

                    // Softmax step 4: sqrt for normalization (illustrative)
                    let norm = triton::sqrt(exp_x);

                    triton::store(output + offsets, norm, mask);
                }
            },
            true,
        );

        eprintln!("═══ Softmax Pattern MLIR ═══\n{}", mlir);

        // ── Structural assertions ────────────────────────────────────
        assert!(mlir.contains("tt.func public @softmax_kernel"),
            "should be a public kernel");

        // ── Math dialect ops ─────────────────────────────────────────
        assert!(mlir.contains("math.exp"),
            "triton::exp should emit math.exp");
        assert!(mlir.contains("math.log"),
            "triton::log should emit math.log");
        assert!(mlir.contains("math.sqrt"),
            "triton::sqrt should emit math.sqrt");

        // ── Arith maximum ────────────────────────────────────────────
        assert!(mlir.contains("arith.maximumf"),
            "triton::maximum with f32 should emit arith.maximumf");

        // ── Type consistency: math ops should operate on f32 tensors ─
        assert!(mlir.contains("tensor<64xf32>"),
            "math ops should operate on tensor<64xf32>");

        // ── Subtraction for numerical stability ──────────────────────
        assert!(mlir.contains("arith.subf"),
            "x - x_max should emit arith.subf");

        // ── Memory ops present ───────────────────────────────────────
        assert!(mlir.contains("tt.load"), "should have tt.load");
        assert!(mlir.contains("tt.store"), "should have tt.store");
        assert!(mlir.contains("tt.return"), "should have tt.return");
    }

    /// Exercises `exp`, `maximum`, and `sqrt` in a Swish activation kernel.
    /// Verifies that the ops chain correctly and types propagate through
    /// the symbol table.
    #[test]
    fn walk_swish_pattern() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn swish_kernel(
                input: &Tensor<f32>,
                output: &mut Tensor<f32>,
                N: i32
            ) {
                let pid = triton::program_id(0);
                let offsets = pid * 64 + triton::arange(0, 64);
                let mask = offsets < N;

                let x = triton::load(input + offsets, mask);

                // exp(x) for sigmoid approximation
                let exp_x = triton::exp(x);

                // max(exp_x, 0.0) — clamping via scalar splat
                let clamped = triton::maximum(exp_x, 0.0);

                // sqrt for a normalization factor
                let root = triton::sqrt(clamped);

                triton::store(output + offsets, root, mask);
            }
        })
        .unwrap();

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, true);
        }

        // ── Type propagation checks via symbol table ─────────────────
        let exp_x = builder.symbols.lookup_var("exp_x").expect("exp_x should exist");
        assert_eq!(
            exp_x.ty,
            TritonType::Tensor(vec![64], Box::new(TritonType::F32)),
            "exp(x) should preserve tensor<64xf32>"
        );

        let clamped = builder.symbols.lookup_var("clamped").expect("clamped should exist");
        assert_eq!(
            clamped.ty,
            TritonType::Tensor(vec![64], Box::new(TritonType::F32)),
            "maximum should preserve tensor<64xf32>"
        );

        let root = builder.symbols.lookup_var("root").expect("root should exist");
        assert_eq!(
            root.ty,
            TritonType::Tensor(vec![64], Box::new(TritonType::F32)),
            "sqrt should preserve tensor<64xf32>"
        );

        let mlir = builder.finish();
        eprintln!("═══ Swish Pattern MLIR ═══\n{}", mlir);

        // Verify all three math ops appear in correct order
        let exp_pos = mlir.find("math.exp").expect("should contain math.exp");
        let max_pos = mlir.find("arith.maximumf").expect("should contain arith.maximumf");
        let sqrt_pos = mlir.find("math.sqrt").expect("should contain math.sqrt");

        assert!(exp_pos < max_pos, "exp should come before maximum");
        assert!(max_pos < sqrt_pos, "maximum should come before sqrt");
    }

    // ── triton::where (select) tests ──────────────────────────────────

    /// `let relu = triton::where_(val > 0.0, val, 0.0);`
    ///
    /// Should emit:
    /// - `arith.cmpi sgt` (comparison)
    /// - `arith.constant 0.0` via `tt.splat` (scalar → tensor)
    /// - `arith.select` (the where itself)
    #[test]
    fn walk_where_relu_pattern() {
        let mut constants = HashMap::new();
        constants.insert(
            "BLOCK_SIZE".to_string(),
            Lit::Int(syn::LitInt::new("64", proc_macro2::Span::call_site())),
        );

        let mlir = walk_and_finish_with_constants(
            quote::quote! {
                fn relu_kernel(x: &Tensor<f32>, out: &mut Tensor<f32>, N: i32) {
                    let pid = triton::program_id(0);
                    let offsets = pid * BLOCK_SIZE + triton::arange(0, BLOCK_SIZE);
                    let mask = offsets < N;
                    let val = triton::load(x + offsets, mask);

                    let relu = triton::where_(val > 0.0, val, 0.0);

                    triton::store(out + offsets, relu, mask);
                }
            },
            true,
            constants,
        );

        eprintln!("═══ ReLU where MLIR ═══\n{}", mlir);

        // Comparison: val > 0.0 → arith.cmpi sgt
        assert!(
            mlir.contains("arith.cmpi sgt,"),
            "val > 0.0 should emit arith.cmpi sgt"
        );

        // Scalar 0.0 splatted to tensor
        assert!(
            mlir.contains("arith.constant 0.0"),
            "0.0 literal should emit arith.constant"
        );
        assert!(
            mlir.contains("tt.splat"),
            "scalar 0.0 should be splatted to match tensor shape"
        );

        // The select itself
        assert!(
            mlir.contains("arith.select"),
            "triton::where_ should emit arith.select"
        );
    }

    #[test]
    fn walk_where_preserves_tensor_type() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn test_fn() {
                let a = triton::zeros(64, 64);
                let b = triton::zeros(64, 64);
                // Create a mask from a comparison (tensor<64x64xi1>)
                let mask = a > 0;
                let result = triton::where_(mask, a, b);
            }
        })
        .unwrap();

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, false);
        }

        let var = builder.symbols.lookup_var("result");
        assert!(var.is_some(), "result should be in the symbol table");
        let var = var.unwrap();
        assert_eq!(
            var.ty,
            TritonType::Tensor(vec![64, 64], Box::new(TritonType::F32)),
            "where result should preserve tensor<64x64xf32> type"
        );

        let mlir = builder.finish();
        assert!(
            mlir.contains("arith.select"),
            "should emit arith.select for triton::where_"
        );
    }

    #[test]
    #[should_panic(expected = "triton::where condition must be I1")]
    fn walk_where_panics_on_non_i1_condition() {
        walk_and_finish(
            quote::quote! {
                fn test_fn(x: i32) {
                    let a = 1;
                    let b = 2;
                    // x is i32, not i1 → should panic
                    let result = triton::where_(x, a, b);
                }
            },
            false,
        );
    }

    // ── triton::trans (transpose) tests ────────────────────────────────

    #[test]
    fn walk_trans_flips_shape() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn test_fn() {
                let a = triton::zeros(64, 32);
                let transposed = a.trans();
            }
        })
        .unwrap();

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, false);
        }

        // Symbol table should reflect the flipped shape.
        let var = builder.symbols.lookup_var("transposed");
        assert!(var.is_some(), "transposed should be in the symbol table");
        let var = var.unwrap();
        assert_eq!(
            var.ty,
            TritonType::Tensor(vec![32, 64], Box::new(TritonType::F32)),
            "trans() should flip [64, 32] to [32, 64]"
        );

        let mlir = builder.finish();
        eprintln!("--- trans MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("tt.trans"),
            "a.trans() should emit tt.trans"
        );
        assert!(
            mlir.contains("tensor<64x32xf32> -> tensor<32x64xf32>"),
            "tt.trans should show source -> transposed type"
        );
    }

    #[test]
    fn walk_dot_with_transposed_operand() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let a = triton::zeros(32, 64);
                    let b_raw = triton::zeros(32, 64);
                    let b = b_raw.trans();
                    let c = triton::zeros(32, 32);
                    let result = triton::dot(a, b, c);
                }
            },
            false,
        );

        eprintln!("--- dot with trans MLIR ---\n{}", mlir);

        // tt.trans should appear before tt.dot
        let trans_pos = mlir.find("tt.trans").expect("should contain tt.trans");
        let dot_pos = mlir.find("tt.dot").expect("should contain tt.dot");
        assert!(trans_pos < dot_pos, "trans should come before dot");

        // The dot signature should reference the transposed type
        assert!(
            mlir.contains("tensor<64x32xf32>"),
            "transposed b should have tensor<64x32xf32> type in dot"
        );
    }

    // ── Reduce (sum / max) tests ──────────────────────────────────────

    #[test]
    fn walk_reduce_sum_2d() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn test_fn() {
                let matrix = triton::zeros(64, 32);
                let row_sums = triton::sum(matrix, 1);
            }
        })
        .unwrap();

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, false);
        }

        // Check that the result has the correct reduced type.
        let var = builder.symbols.lookup_var("row_sums");
        assert!(var.is_some(), "row_sums should be in the symbol table");
        let var = var.unwrap();
        assert_eq!(
            var.ty,
            TritonType::Tensor(vec![64], Box::new(TritonType::F32)),
            "sum(matrix, 1) should drop axis 1: tensor<64x32xf32> -> tensor<64xf32>"
        );

        let mlir = builder.finish();
        eprintln!("--- reduce sum 2D MLIR ---\n{}", mlir);

        // Structural checks on the emitted MLIR.
        assert!(mlir.contains("tt.reduce"), "should contain tt.reduce");
        assert!(mlir.contains("axis = 1 : i32"), "should have axis=1");
        assert!(
            mlir.contains("(tensor<64x32xf32>) -> tensor<64xf32>"),
            "should show correct type transformation"
        );
        assert!(mlir.contains("^bb0("), "should have bb0 block");
        assert!(mlir.contains("arith.addf"), "sum on float should use arith.addf");
        assert!(mlir.contains("tt.reduce.return"), "should have tt.reduce.return");
    }

    #[test]
    fn walk_reduce_max_2d() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn() {
                    let matrix = triton::zeros::<i32>(64, 32);
                    let col_maxes = triton::max(matrix, 0);
                }
            },
            false,
        );

        eprintln!("--- reduce max 2D MLIR ---\n{}", mlir);

        assert!(mlir.contains("tt.reduce"), "should contain tt.reduce");
        assert!(mlir.contains("axis = 0 : i32"), "should have axis=0");
        assert!(mlir.contains("arith.maxsi"), "max on int should use arith.maxsi");
        assert!(mlir.contains("tt.reduce.return"), "should have tt.reduce.return");
    }

    #[test]
    fn walk_reduce_sum_1d_to_scalar() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn test_fn() {
                let vec = triton::zeros(64, 1);
                let total = triton::sum(vec, 0);
            }
        })
        .unwrap();

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, false);
        }

        // Reducing a 2D tensor<64x1> along axis 0 gives tensor<1>.
        // But reducing a 1D tensor<64> along axis 0 gives scalar.
        // Here we test with zeros(64, 1) -> tensor<64x1xf32>, axis 0 -> tensor<1xf32>.
        let var = builder.symbols.lookup_var("total");
        assert!(var.is_some(), "total should be in the symbol table");
        let var = var.unwrap();
        assert_eq!(
            var.ty,
            TritonType::Tensor(vec![1], Box::new(TritonType::F32)),
            "sum(tensor<64x1xf32>, 0) should give tensor<1xf32>"
        );
    }

    // ── Bitwise & modulo operators ───────────────────────────────────

    #[test]
    fn walk_bitwise_and_or_xor_combined() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_fn(a: i32, b: i32, c: i32, d: i32) {
                    let mask = (a & b) | (c ^ d);
                }
            },
            false,
        );

        eprintln!("--- Bitwise combined MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("arith.andi"),
            "a & b should emit arith.andi"
        );
        assert!(
            mlir.contains("arith.xori"),
            "c ^ d should emit arith.xori"
        );
        assert!(
            mlir.contains("arith.ori"),
            "(a & b) | (c ^ d) should emit arith.ori"
        );
    }

    // ── Cast integration tests ────────────────────────────────────────

    #[test]
    fn walk_cast_i32_to_f32_emits_sitofp() {
        let func: syn::ItemFn = syn::parse2(quote::quote! {
            fn test_cast(x: &Tensor<i32>) {
                let offsets = triton::arange(0, 64);
                let int_tensor = triton::load(x + offsets);
                let float_tensor = int_tensor.cast::<f32>();
            }
        })
        .expect("failed to parse cast test function");

        let mut builder = IRBuilder::new();
        {
            let mut walker = AstWalker::new(&mut builder, HashMap::new());
            walker.walk_fn(&func, true);
        }

        // Verify symbol table: float_tensor should be tensor<64xf32>.
        let var = builder.symbols.lookup_var("float_tensor");
        assert!(var.is_some(), "float_tensor should be in the symbol table");
        assert_eq!(
            var.unwrap().ty,
            TritonType::Tensor(vec![64], Box::new(TritonType::F32)),
            "cast::<f32>() should produce tensor<64xf32>"
        );

        let mlir = builder.finish();
        eprintln!("--- cast i32→f32 MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("arith.sitofp"),
            "cast::<f32>() on i32 tensor should emit arith.sitofp, got:\n{}",
            mlir
        );
    }

    // ── Composite activation integration tests ────────────────────────

    #[test]
    fn walk_sigmoid_emits_negf_exp_addf_divf() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_sigmoid(x: &Tensor<f32>) {
                    let offsets = triton::arange(0, 64);
                    let vals = triton::load(x + offsets);
                    let result = triton::sigmoid(vals);
                }
            },
            true,
        );

        eprintln!("--- sigmoid walker MLIR ---\n{}", mlir);

        assert!(mlir.contains("arith.negf"), "sigmoid should emit arith.negf");
        assert!(mlir.contains("math.exp"), "sigmoid should emit math.exp");
        assert!(mlir.contains("arith.addf"), "sigmoid should emit arith.addf");
        assert!(mlir.contains("arith.divf"), "sigmoid should emit arith.divf");
    }

    #[test]
    fn walk_relu_emits_maximumf() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_relu(x: &Tensor<f32>) {
                    let offsets = triton::arange(0, 64);
                    let vals = triton::load(x + offsets);
                    let result = triton::relu(vals);
                }
            },
            true,
        );

        eprintln!("--- relu walker MLIR ---\n{}", mlir);

        assert!(mlir.contains("arith.maximumf"), "relu should emit arith.maximumf");
        assert!(
            mlir.contains("arith.constant 0.000000e+00"),
            "relu should emit zero constant"
        );
    }

    // ── Atomic RMW integration tests ──────────────────────────────────

    #[test]
    fn walk_atomic_add_emits_tt_atomic_rmw_fadd() {
        let mlir = walk_and_finish(
            quote::quote! {
                fn test_atomic(out: &mut Tensor<f32>, vals: &Tensor<f32>, N: i32) {
                    let pid = triton::program_id(0);
                    let offsets = triton::arange(0, 64);
                    let mask = offsets < N;
                    let data = triton::load(vals + offsets, mask);
                    let out_ptrs = out + offsets;
                    triton::atomic_add(out_ptrs, data, mask);
                }
            },
            true,
        );

        eprintln!("--- atomic_add walker MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("tt.atomic_rmw"),
            "atomic_add should emit tt.atomic_rmw"
        );
        assert!(
            mlir.contains("fadd"),
            "atomic_add on f32 should use fadd"
        );
        assert!(
            mlir.contains("tensor<64x!tt.ptr<f32>>"),
            "should have tensor of pointer types: {}",
            mlir
        );
        assert!(
            mlir.contains("tensor<64xf32>"),
            "should have tensor<64xf32> value type"
        );
        assert!(
            mlir.contains("tensor<64xi1>"),
            "should have tensor<64xi1> mask type"
        );
    }
}
