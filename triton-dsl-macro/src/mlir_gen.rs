//! # mlir_gen
//!
//! Translates a parsed `syn::ItemFn` (from a `#[triton_kernel]`-annotated
//! function) into an MLIR text string, bypassing C++ MLIR bindings entirely.

use std::collections::HashMap;
use quote::quote;
use syn::{Expr, ItemFn, Lit, Stmt};

/// Generates MLIR text from a parsed Rust kernel function.
///
/// Walks the `syn` AST and emits Triton-dialect MLIR (tt.func, tt.load,
/// tt.store, etc.) along with `arith` dialect ops for math.
pub struct MlirGenerator<'a> {
    /// The parsed function to translate.
    func: &'a ItemFn,
    /// Accumulated MLIR text output.
    buf: String,
    /// Running counter for anonymous SSA values (%0, %1, …).
    ssa_counter: usize,
    /// Maps Rust variable names → MLIR SSA names (e.g. "pid" → "%0").
    var_map: HashMap<String, String>,
    /// Maps function parameter names → MLIR arg names (e.g. "a" → "%arg0").
    arg_map: HashMap<String, String>,
}

impl<'a> MlirGenerator<'a> {
    pub fn new(func: &'a ItemFn) -> Self {
        Self {
            func,
            buf: String::with_capacity(1024),
            ssa_counter: 0,
            var_map: HashMap::new(),
            arg_map: HashMap::new(),
        }
    }

    /// Consume the generator and produce the complete MLIR module string.
    pub fn generate(mut self) -> String {
        self.buf.push_str("module {\n");
        self.emit_func();
        self.buf.push_str("}\n");
        self.buf
    }

    // ── Function-level emission ──────────────────────────────────────

    fn emit_func(&mut self) {
        let fn_name = self.func.sig.ident.to_string();

        // Build the parameter list and populate arg_map.
        let mut params = Vec::new();
        for (i, arg) in self.func.sig.inputs.iter().enumerate() {
            if let syn::FnArg::Typed(pat_type) = arg {
                let name = quote!(#pat_type.pat).to_string();
                let pat_str = pat_type.pat.as_ref();
                let param_name = quote!(#pat_str).to_string();
                let arg_ssa = format!("%arg{}", i);
                let mlir_ty = self.rust_type_to_mlir(&pat_type.ty);

                params.push(format!("{}: {}", arg_ssa, mlir_ty));
                // Store the Rust param name dropping any leading `_`.
                let clean_name = param_name.trim().to_string();
                self.arg_map.insert(clean_name.clone(), arg_ssa.clone());
                self.var_map.insert(clean_name, arg_ssa);
            }
        }

        self.buf.push_str(&format!(
            "  tt.func @{}({}) {{\n",
            fn_name,
            params.join(", ")
        ));

        // Emit body statements.
        let stmts: Vec<Stmt> = self.func.block.stmts.clone();
        for stmt in &stmts {
            self.emit_stmt(stmt);
        }

        self.buf.push_str("    tt.return\n");
        self.buf.push_str("  }\n");
    }

    // ── Type mapping ─────────────────────────────────────────────────

    fn rust_type_to_mlir(&self, ty: &syn::Type) -> String {
        let ty_str = quote!(#ty).to_string();
        // `& Tensor` or `& mut Tensor` → pointer type
        if ty_str.contains("Tensor") {
            "!tt.ptr<f32>".to_string()
        } else if ty_str.contains("usize") || ty_str.contains("u32") || ty_str.contains("i32") {
            "i32".to_string()
        } else if ty_str.contains("f32") {
            "f32".to_string()
        } else if ty_str.contains("bool") {
            "i1".to_string()
        } else {
            format!("/* unknown: {} */", ty_str)
        }
    }

    // ── Statement emission ───────────────────────────────────────────

    fn emit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            // `let x = <expr>;`
            Stmt::Local(local) => {
                if let Some(init) = &local.init {
                    let var_name = quote!(#local.pat).to_string().trim().to_string();
                    let pat = &local.pat;
                    let var_name = quote!(#pat).to_string().trim().to_string();
                    let ssa = self.emit_expr(&init.expr);
                    self.var_map.insert(var_name, ssa);
                }
            }
            // Expression with semicolon (e.g. `triton::store(…);`)
            Stmt::Expr(expr, _semi) => {
                self.emit_expr(expr);
            }
            _ => {}
        }
    }

    // ── Expression emission ──────────────────────────────────────────
    //
    // Returns the SSA name of the result (e.g. "%3").

    fn emit_expr(&mut self, expr: &Expr) -> String {
        match expr {
            // ── Function / method calls ──────────────────────────────
            Expr::Call(call) => self.emit_call(call),

            // ── Binary operations (+, *, <) ──────────────────────────
            Expr::Binary(bin) => self.emit_binary(bin),

            // ── Variable references ──────────────────────────────────
            Expr::Path(path) => {
                let name = path_to_string(path);
                // Look up in var_map first, then arg_map.
                if let Some(ssa) = self.var_map.get(&name) {
                    ssa.clone()
                } else {
                    format!("/* unresolved: {} */", name)
                }
            }

            // ── Integer literals ─────────────────────────────────────
            Expr::Lit(expr_lit) => self.emit_literal(&expr_lit.lit),

            // ── Reference expressions (`&x`, `&mut x`) ──────────────
            Expr::Reference(ref_expr) => self.emit_expr(&ref_expr.expr),

            other => {
                let s = quote!(#other).to_string();
                format!("/* unsupported expr: {} */", s)
            }
        }
    }

    // ── Call handling ─────────────────────────────────────────────────

    fn emit_call(&mut self, call: &syn::ExprCall) -> String {
        let func_path = quote!(#call.func).to_string();
        let func_str = {
            let f = &call.func;
            quote!(#f).to_string()
        };

        if func_str.contains("program_id") {
            self.emit_program_id(call)
        } else if func_str.contains("load") {
            self.emit_load(call)
        } else if func_str.contains("store") {
            self.emit_store(call);
            String::new() // store has no result
        } else {
            format!("/* unknown call: {} */", func_path)
        }
    }

    fn emit_program_id(&mut self, call: &syn::ExprCall) -> String {
        // Extract the axis argument (0 → x, 1 → y, 2 → z).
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

        let ssa = self.next_ssa();
        self.buf.push_str(&format!(
            "    {} = tt.get_program_id {} : i32\n",
            ssa, axis
        ));
        ssa
    }

    fn emit_load(&mut self, call: &syn::ExprCall) -> String {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.len() < 2 {
            return "/* load: too few args */".to_string();
        }

        let ptr_ssa = self.emit_expr(args[0]);
        let mask_ssa = self.emit_expr(args[1]);

        let ssa = self.next_ssa();
        self.buf.push_str(&format!(
            "    {} = tt.load {}, {} : !tt.ptr<f32>\n",
            ssa, ptr_ssa, mask_ssa
        ));
        ssa
    }

    fn emit_store(&mut self, call: &syn::ExprCall) {
        let args: Vec<&Expr> = call.args.iter().collect();
        if args.len() < 3 {
            self.buf
                .push_str("    /* store: too few args */\n");
            return;
        }

        let ptr_ssa = self.emit_expr(args[0]);
        let val_ssa = self.emit_expr(args[1]);
        let mask_ssa = self.emit_expr(args[2]);

        self.buf.push_str(&format!(
            "    tt.store {}, {}, {} : !tt.ptr<f32>\n",
            ptr_ssa, val_ssa, mask_ssa
        ));
    }

    // ── Binary operation handling ─────────────────────────────────────

    fn emit_binary(&mut self, bin: &syn::ExprBinary) -> String {
        // Detect pointer arithmetic: `tensor_ref + offset`
        // In the AST this appears as `a + offset` where `a` is an arg
        // that maps to !tt.ptr<f32>.
        if self.is_ptr_arithmetic(bin) {
            return self.emit_ptr_add(bin);
        }

        let lhs_ssa = self.emit_expr(&bin.left);
        let rhs_ssa = self.emit_expr(&bin.right);

        let ssa = self.next_ssa();

        match bin.op {
            syn::BinOp::Add(_) => {
                // Determine whether this is integer or float add.
                // Heuristic: if either operand came from a tt.load, it's f32.
                if self.is_float_ssa(&lhs_ssa) || self.is_float_ssa(&rhs_ssa) {
                    self.buf.push_str(&format!(
                        "    {} = arith.addf {}, {} : f32\n",
                        ssa, lhs_ssa, rhs_ssa
                    ));
                } else {
                    self.buf.push_str(&format!(
                        "    {} = arith.addi {}, {} : i32\n",
                        ssa, lhs_ssa, rhs_ssa
                    ));
                }
            }
            syn::BinOp::Mul(_) => {
                self.buf.push_str(&format!(
                    "    {} = arith.muli {}, {} : i32\n",
                    ssa, lhs_ssa, rhs_ssa
                ));
            }
            syn::BinOp::Lt(_) => {
                self.buf.push_str(&format!(
                    "    {} = arith.cmpi slt, {}, {} : i32\n",
                    ssa, lhs_ssa, rhs_ssa
                ));
            }
            _ => {
                let op_str = quote!(#bin.op).to_string();
                let op = &bin.op;
                let op_str = quote!(#op).to_string();
                self.buf.push_str(&format!(
                    "    {} = /* unsupported op: {} */ {}, {} : i32\n",
                    ssa, op_str, lhs_ssa, rhs_ssa
                ));
            }
        }

        ssa
    }

    /// Checks if a binary `+` is pointer arithmetic (one side is a ptr arg).
    fn is_ptr_arithmetic(&self, bin: &syn::ExprBinary) -> bool {
        if !matches!(bin.op, syn::BinOp::Add(_)) {
            return false;
        }
        // Check if the left side is a path that resolves to a ptr arg.
        if let Expr::Path(path) = bin.left.as_ref() {
            let name = path_to_string(path);
            if let Some(ssa) = self.var_map.get(&name) {
                if ssa.starts_with("%arg") {
                    // Check if it's a Tensor param (ptr type).
                    return self.is_arg_ptr(&name);
                }
            }
        }
        false
    }

    /// Checks if a function argument is a pointer type (Tensor).
    fn is_arg_ptr(&self, name: &str) -> bool {
        for arg in &self.func.sig.inputs {
            if let syn::FnArg::Typed(pat_type) = arg {
                let pat = &pat_type.pat;
                let param_name = quote!(#pat).to_string().trim().to_string();
                if param_name == name {
                    let ty_str = quote!(#pat_type.ty).to_string();
                    let ty = &pat_type.ty;
                    let ty_str = quote!(#ty).to_string();
                    return ty_str.contains("Tensor");
                }
            }
        }
        false
    }

    fn emit_ptr_add(&mut self, bin: &syn::ExprBinary) -> String {
        let ptr_ssa = self.emit_expr(&bin.left);
        let offset_ssa = self.emit_expr(&bin.right);

        let ssa = self.next_ssa();
        self.buf.push_str(&format!(
            "    {} = tt.addptr {}, {} : !tt.ptr<f32>, i32\n",
            ssa, ptr_ssa, offset_ssa
        ));
        ssa
    }

    // ── Literal handling ─────────────────────────────────────────────

    fn emit_literal(&mut self, lit: &Lit) -> String {
        match lit {
            Lit::Int(int_lit) => {
                let value = int_lit.base10_digits();
                let ssa = format!("%c{}_i32", value);
                // Only emit the constant if we haven't already.
                if !self.buf.contains(&format!("{} = arith.constant", ssa)) {
                    self.buf.push_str(&format!(
                        "    {} = arith.constant {} : i32\n",
                        ssa, value
                    ));
                }
                ssa
            }
            Lit::Float(float_lit) => {
                let value = float_lit.base10_digits();
                let ssa = self.next_ssa();
                self.buf.push_str(&format!(
                    "    {} = arith.constant {} : f32\n",
                    ssa, value
                ));
                ssa
            }
            _ => "/* unsupported literal */".to_string(),
        }
    }

    // ── Helpers ──────────────────────────────────────────────────────

    fn next_ssa(&mut self) -> String {
        let s = format!("%{}", self.ssa_counter);
        self.ssa_counter += 1;
        s
    }

    /// Heuristic: SSA values produced by tt.load are f32.
    /// We track this by checking if the definition line in `buf` was tt.load
    /// or arith.addf (propagation).
    fn is_float_ssa(&self, ssa: &str) -> bool {
        // Search backwards for the line defining this SSA.
        for line in self.buf.lines().rev() {
            if line.contains(&format!("{} = ", ssa)) {
                return line.contains("tt.load")
                    || line.contains("arith.addf")
                    || line.contains(": f32");
            }
        }
        false
    }
}

// ── Utility ──────────────────────────────────────────────────────────

/// Extracts the last segment of a path expression as a string.
/// E.g. `triton::program_id` → `"program_id"`, `pid` → `"pid"`.
fn path_to_string(path: &syn::ExprPath) -> String {
    path.path
        .segments
        .last()
        .map(|s| s.ident.to_string())
        .unwrap_or_default()
}
