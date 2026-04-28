//! MLIR Generation from TritonIR AST
//!
//! This compiler transforms the runtime IR AST (produced by `#[kernel]` via
//! `ir_mapper`) into Triton MLIR text suitable for the native compiler.
//!
//! Key design: every `emit_expr` call returns `(ssa_id, Type)` so we can
//! propagate tensor shapes through operations and emit correctly-typed MLIR.
use std::collections::HashMap;
use triton_core::ir::{Arg, Expr, KernelAST, Op, SourceLocation, Statement, Type};

pub struct MlirCompiler {
    buf: String,
    ssa_counter: usize,
    var_map: HashMap<String, (String, Type)>, // name -> (ssa, type)
    /// Indentation prefix for the current scope (e.g. "    " or "      ").
    indent: String,
}

impl MlirCompiler {
    pub fn new() -> Self {
        Self {
            buf: String::with_capacity(4096),
            ssa_counter: 0,
            var_map: HashMap::new(),
            indent: "    ".to_string(),
        }
    }

    pub fn compile(mut self, kernel: &KernelAST) -> String {
        self.buf.push_str("module {\n");

        // Compile dependencies first
        for dep in &kernel.dependencies {
            self.emit_function(&dep.name, &dep.args, &dep.body, false);
        }

        // Compile the kernel body
        self.emit_function(&kernel.name, &kernel.args, &kernel.body, true);

        self.buf.push_str("}\n");
        println!("==== MLIR START ====\n{}\n==== MLIR END ====", self.buf);
        self.buf
    }

    fn emit_function(&mut self, name: &str, args: &[Arg], body: &[Statement], is_public: bool) {
        let visibility = if is_public { "public " } else { "private " };
        let mut params = Vec::new();
        self.var_map.clear();
        self.ssa_counter = 0; // reset per function

        for (i, arg) in args.iter().enumerate() {
            let arg_ssa = format!("%arg{}", i);
            let mlir_ty = self.type_to_mlir(&arg.ty);
            params.push(format!("{}: {}", arg_ssa, mlir_ty));
            self.var_map
                .insert(arg.name.clone(), (arg_ssa, arg.ty.clone()));
        }

        self.buf.push_str(&format!(
            "  tt.func {}@{}({}) {{\n",
            visibility,
            name,
            params.join(", ")
        ));

        for stmt in body {
            self.emit_stmt(stmt);
        }

        self.buf.push_str("    tt.return\n  }\n");
    }

    // ── Type rendering ──────────────────────────────────────────────────

    fn type_to_mlir(&self, ty: &Type) -> String {
        match ty {
            Type::I1 => "i1".into(),
            Type::I32 => "i32".into(),
            Type::I64 => "i64".into(),
            Type::F16 => "f16".into(),
            Type::BF16 => "bf16".into(),
            Type::F8E5M2 => "f8E5M2".into(),
            Type::F8E5M2FNUZ => "f8E5M2FNUZ".into(),
            Type::F8E4M3FN => "f8E4M3FN".into(),
            Type::F8E4M3FNUZ => "f8E4M3FNUZ".into(),
            Type::F8E4M3B11FNUZ => "f8E4M3B11FNUZ".into(),
            Type::F32 => "f32".into(),
            Type::F64 => "f64".into(),
            Type::Ptr(inner, addrspace) => {
                format!("!tt.ptr<{}, {}>", self.type_to_mlir(inner), addrspace)
            }
            Type::Tensor(shape, inner) => {
                let shape_str = shape
                    .iter()
                    .map(|s: &usize| s.to_string())
                    .collect::<Vec<_>>()
                    .join("x");
                let shape_prefix = if shape_str.is_empty() {
                    String::new()
                } else {
                    format!("{}x", shape_str)
                };
                format!("tensor<{}{}>", shape_prefix, self.type_to_mlir(inner))
            }
            Type::TensorDesc(shape, inner) => {
                let block_ty = self.type_to_mlir(&Type::Tensor(shape.clone(), inner.clone()));
                format!("!tt.tensordesc<{}>", block_ty)
            }
            Type::Void => "void".into(),
        }
    }

    /// Get the element type from a type — for tensors, the inner type; otherwise itself.
    fn elem_type(ty: &Type) -> &Type {
        match ty {
            Type::Tensor(_, inner) => inner,
            Type::TensorDesc(_, inner) => inner,
            other => other,
        }
    }

    /// Get tensor shape, or empty for scalars.
    fn tensor_shape(ty: &Type) -> &[usize] {
        match ty {
            Type::Tensor(shape, _) => shape,
            Type::TensorDesc(shape, _) => shape,
            _ => &[],
        }
    }

    /// Check if a type is float (or tensor of float).
    fn is_float_type(ty: &Type) -> bool {
        match ty {
            Type::F32
            | Type::F16
            | Type::BF16
            | Type::F8E5M2
            | Type::F8E5M2FNUZ
            | Type::F8E4M3FN
            | Type::F8E4M3FNUZ
            | Type::F8E4M3B11FNUZ
            | Type::F64 => true,
            Type::Tensor(_, inner) => Self::is_float_type(inner),
            _ => false,
        }
    }

    fn is_fp8_type(ty: &Type) -> bool {
        match ty {
            Type::F8E5M2
            | Type::F8E5M2FNUZ
            | Type::F8E4M3FN
            | Type::F8E4M3FNUZ
            | Type::F8E4M3B11FNUZ => true,
            Type::Tensor(_, inner) => Self::is_fp8_type(inner),
            _ => false,
        }
    }

    fn op_symbol(op: &Op) -> &'static str {
        match op {
            Op::Add => "+",
            Op::Sub => "-",
            Op::Mul => "*",
            Op::Div => "/",
            Op::Rem => "%",
            Op::BitAnd => "&",
            Op::BitOr => "|",
            Op::BitXor => "^",
            Op::Shl => "<<",
            Op::Shr => ">>",
            Op::Eq => "==",
            Op::Neq => "!=",
            Op::Lt => "<",
            Op::Lte => "<=",
            Op::Gt => ">",
            Op::Gte => ">=",
        }
    }

    /// Return the storage width for scalar floating-point types.
    fn scalar_float_width(ty: &Type) -> Option<usize> {
        match ty {
            Type::F8E5M2
            | Type::F8E5M2FNUZ
            | Type::F8E4M3FN
            | Type::F8E4M3FNUZ
            | Type::F8E4M3B11FNUZ => Some(8),
            Type::F16 | Type::BF16 => Some(16),
            Type::F32 => Some(32),
            Type::F64 => Some(64),
            _ => None,
        }
    }

    fn is_integer_type(ty: &Type) -> bool {
        matches!(ty, Type::I1 | Type::I32 | Type::I64)
    }

    fn cast_op_name(src_elem: &Type, target_elem: &Type) -> &'static str {
        if Self::is_integer_type(src_elem) && Self::scalar_float_width(target_elem).is_some() {
            return "arith.sitofp";
        }
        if Self::scalar_float_width(src_elem).is_some() && Self::is_integer_type(target_elem) {
            return "arith.fptosi";
        }

        match (
            Self::scalar_float_width(src_elem),
            Self::scalar_float_width(target_elem),
        ) {
            (Some(src_width), Some(target_width)) if target_width < src_width => "arith.truncf",
            (Some(src_width), Some(target_width)) if target_width > src_width => "arith.extf",
            _ => "arith.bitcast",
        }
    }

    /// Reduce a tensor type along an axis: tensor<MxNxT> with axis=1 → tensor<MxT>
    fn reduce_type(ty: &Type, axis: usize) -> Type {
        match ty {
            Type::Tensor(shape, inner) => {
                let mut new_shape: Vec<usize> = shape
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != axis)
                    .map(|(_, &s)| s)
                    .collect();
                if new_shape.is_empty() {
                    // Reducing a 1-D tensor yields a scalar
                    *inner.clone()
                } else {
                    Type::Tensor(new_shape, inner.clone())
                }
            }
            other => other.clone(),
        }
    }

    /// Expand dims: insert a size-1 dimension at the given axis.
    fn expand_dims_type(ty: &Type, axis: usize) -> Type {
        match ty {
            Type::Tensor(shape, inner) => {
                let mut new_shape = shape.clone();
                new_shape.insert(axis, 1);
                Type::Tensor(new_shape, inner.clone())
            }
            // Scalar → tensor<1xT>
            other => Type::Tensor(vec![1], Box::new(other.clone())),
        }
    }

    /// Transpose: reverse dimensions.
    fn trans_type(ty: &Type) -> Type {
        match ty {
            Type::Tensor(shape, inner) => {
                let mut rev = shape.clone();
                rev.reverse();
                Type::Tensor(rev, inner.clone())
            }
            other => other.clone(),
        }
    }

    /// Reshape: reinterpret the tensor with new dimensions.
    /// Validates that the product of old dimensions equals the product of new dimensions.
    fn reshape_type(ty: &Type, new_shape: &[usize]) -> Type {
        match ty {
            Type::Tensor(old_shape, inner) => {
                let old_prod: usize = old_shape.iter().product();
                let new_prod: usize = new_shape.iter().product();
                if old_prod != new_prod {
                    panic!(
                        ".reshape(): element count mismatch.\n\
                         Old shape {:?} has {} elements, new shape {:?} has {} elements.\n\
                         The product of dimensions must be equal.",
                        old_shape, old_prod, new_shape, new_prod
                    );
                }
                Type::Tensor(new_shape.to_vec(), inner.clone())
            }
            other => panic!(
                ".reshape() called on non-tensor type: {:?}.\n\
                 Reshape is only valid on tensor values.",
                other
            ),
        }
    }

    /// Permute: reorder dimensions according to the given permutation.
    /// Validates that the permutation is a valid reordering of 0..ndim.
    fn permute_type(ty: &Type, order: &[usize]) -> Type {
        match ty {
            Type::Tensor(shape, inner) => {
                let ndim = shape.len();
                if order.len() != ndim {
                    panic!(
                        ".permute(): permutation length {} does not match tensor rank {}.\n\
                         Tensor has shape {:?}, permutation must have exactly {} elements.",
                        order.len(),
                        ndim,
                        shape,
                        ndim
                    );
                }
                // Validate it's a valid permutation (contains each index exactly once)
                let mut sorted = order.to_vec();
                sorted.sort();
                let expected: Vec<usize> = (0..ndim).collect();
                if sorted != expected {
                    panic!(
                        ".permute(): invalid permutation {:?}.\n\
                         Must be a reordering of {:?}.",
                        order, expected
                    );
                }
                let new_shape: Vec<usize> = order.iter().map(|&i| shape[i]).collect();
                Type::Tensor(new_shape, inner.clone())
            }
            other => panic!(
                ".permute() called on non-tensor type: {:?}.\n\
                 Permute is only valid on tensor values.",
                other
            ),
        }
    }

    /// Try to resolve a compile-time constant integer from an expression.
    ///
    /// Handles:
    /// - `Expr::Int(v)` — literal integers
    /// - `Expr::BinaryOp(op, a, b)` — arithmetic on constants (e.g. `BLOCK_M * 2`)
    /// - `Expr::Bool(v)` — booleans as 0/1
    ///
    /// Returns `None` for runtime SSA values (kernel arguments, `program_id`, etc.).
    fn resolve_const_int(expr: &Expr) -> Option<i64> {
        match expr {
            Expr::Int(v) => Some(*v),
            Expr::Bool(v) => Some(if *v { 1 } else { 0 }),
            Expr::BinaryOp(op, lhs, rhs) => {
                let l = Self::resolve_const_int(lhs)?;
                let r = Self::resolve_const_int(rhs)?;
                Some(match op {
                    Op::Add => l + r,
                    Op::Sub => l - r,
                    Op::Mul => l * r,
                    Op::Div => l.checked_div(r).unwrap_or(0),
                    Op::Rem => l.checked_rem(r).unwrap_or(0),
                    Op::BitAnd => l & r,
                    Op::BitOr => l | r,
                    Op::BitXor => l ^ r,
                    Op::Shl => l << (r as u32),
                    Op::Shr => l >> (r as u32),
                    Op::Eq => {
                        if l == r {
                            1
                        } else {
                            0
                        }
                    }
                    Op::Neq => {
                        if l != r {
                            1
                        } else {
                            0
                        }
                    }
                    Op::Lt => {
                        if l < r {
                            1
                        } else {
                            0
                        }
                    }
                    Op::Lte => {
                        if l <= r {
                            1
                        } else {
                            0
                        }
                    }
                    Op::Gt => {
                        if l > r {
                            1
                        } else {
                            0
                        }
                    }
                    Op::Gte => {
                        if l >= r {
                            1
                        } else {
                            0
                        }
                    }
                })
            }
            _ => None,
        }
    }

    /// Backward-compat alias — delegates to [`resolve_const_int`].
    fn resolve_int(expr: &Expr) -> Option<i64> {
        Self::resolve_const_int(expr)
    }

    fn program_id_axis_char(axis: i64) -> &'static str {
        match axis {
            0 => "x",
            1 => "y",
            2 => "z",
            _ => panic!(
                "triton::program_id axis must be 0, 1, or 2 for x/y/z grid dimensions; got {}",
                axis
            ),
        }
    }

    fn dot_input_precision_attr(code: i64) -> Option<&'static str> {
        match code {
            0 => Some("tf32"),
            1 => Some("tf32x3"),
            2 => Some("ieee"),
            3 => Some("bf16x3"),
            4 => Some("bf16x6"),
            _ => None,
        }
    }

    fn supported_triton_intrinsics() -> &'static [&'static str] {
        &[
            "triton::program_id",
            "triton::arange",
            "triton::range",
            "triton::zeros",
            "triton::load",
            "triton::load_masked",
            "triton::store",
            "triton::store_masked",
            "triton::make_tensor_descriptor",
            "triton::descriptor_load",
            "triton::descriptor_store",
            "triton::dot",
            "triton::dot_with_input_precision",
            "triton::exp",
            "triton::log",
            "triton::sqrt",
            "triton::sin",
            "triton::cos",
            "triton::tanh",
            "triton::relu",
            "triton::sigmoid",
            "triton::maximum",
            "triton::minimum",
            "triton::abs",
            "triton::floor_div",
            "triton::where_",
            "triton::where",
            "triton::atomic_add",
            "triton::atomic_max",
            "triton::max",
            "triton::sum",
            "triton::debug_barrier",
        ]
    }

    fn supported_tensor_methods() -> &'static [&'static str] {
        &[
            "expand_dims",
            "trans",
            "cast",
            "splat",
            "reshape",
            "reshape_to_1d",
            "reshape_to_2d",
            "reshape_to_3d",
            "permute",
            "permute_2d",
            "permute_3d",
        ]
    }

    /// Broadcast two shapes: numpy-style broadcasting.
    /// Returns the broadcast result shape, or None if incompatible.
    fn broadcast_shapes(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
        let max_ndim = a.len().max(b.len());
        let mut result = Vec::with_capacity(max_ndim);
        for i in 0..max_ndim {
            let da = if i < max_ndim - a.len() {
                1
            } else {
                a[i - (max_ndim - a.len())]
            };
            let db = if i < max_ndim - b.len() {
                1
            } else {
                b[i - (max_ndim - b.len())]
            };
            if da == db {
                result.push(da);
            } else if da == 1 {
                result.push(db);
            } else if db == 1 {
                result.push(da);
            } else {
                return None; // incompatible
            }
        }
        Some(result)
    }

    // ── Statement emission ──────────────────────────────────────────────

    fn emit_stmt(&mut self, stmt: &Statement) {
        match stmt {
            Statement::WithSourceLocation(inner, loc) => {
                self.emit_source_location(loc);
                self.emit_stmt(inner);
            }
            Statement::Let(name, expr, _ty_opt) => {
                let (ssa, ty) = self.emit_expr(expr);
                self.var_map.insert(name.clone(), (ssa, ty));
            }
            Statement::Assign(name, expr) => {
                let (ssa, ty) = self.emit_expr(expr);
                self.var_map.insert(name.clone(), (ssa, ty));
            }
            Statement::Expr(expr) => {
                self.emit_expr(expr);
            }
            Statement::Return(opt_expr) => {
                if let Some(expr) = opt_expr {
                    let (ssa, _) = self.emit_expr(expr);
                    self.push_line(&format!("tt.return {}", ssa));
                }
            }
            Statement::For(var_name, expr_iter, body) => {
                self.emit_for_loop(var_name, expr_iter, body);
            }
            Statement::If(cond, then_body, else_body) => {
                self.emit_if(cond, then_body, else_body);
            }
            _ => {
                self.push_line("/* unsupported stmt */");
            }
        }
    }

    // ── For loop ────────────────────────────────────────────────────────

    fn emit_for_loop(&mut self, var_name: &str, expr_iter: &Expr, body: &[Statement]) {
        // 1. Detect mutations
        let mut mutated = std::collections::HashSet::new();
        fn find_stmt_mutations(stmt: &Statement, mutated: &mut std::collections::HashSet<String>) {
            match stmt {
                Statement::Assign(name, _) => {
                    mutated.insert(name.clone());
                }
                Statement::WithSourceLocation(inner, _) => {
                    find_stmt_mutations(inner, mutated);
                }
                Statement::If(_, t, f) => {
                    find_mutations(t, mutated);
                    find_mutations(f, mutated);
                }
                Statement::For(_, _, b) | Statement::While(_, b) => {
                    find_mutations(b, mutated);
                }
                _ => {}
            }
        }
        fn find_mutations(stmts: &[Statement], mutated: &mut std::collections::HashSet<String>) {
            for stmt in stmts {
                find_stmt_mutations(stmt, mutated);
            }
        }
        find_mutations(body, &mut mutated);

        let mut iter_vars: Vec<String> = mutated
            .into_iter()
            .filter(|k| self.var_map.contains_key(k))
            .collect();
        iter_vars.sort();

        // 2. Parse iterator bounds from triton::range / triton::arange
        let mut start_ssa_i32 = self.next_ssa();
        self.push_line(&format!("{} = arith.constant 0 : i32", start_ssa_i32));
        let mut end_ssa_i32 = self.next_ssa();
        self.push_line(&format!("{} = arith.constant 10 : i32", end_ssa_i32));
        let mut step_ssa_i32 = self.next_ssa();
        self.push_line(&format!("{} = arith.constant 1 : i32", step_ssa_i32));

        if let Expr::Call(func, args) = expr_iter {
            match (func.as_str(), args.len()) {
                ("triton::arange", 2) | ("triton::range", 2) => {
                    start_ssa_i32 = self.emit_expr(&args[0]).0;
                    end_ssa_i32 = self.emit_expr(&args[1]).0;
                }
                ("triton::range", 3) => {
                    start_ssa_i32 = self.emit_expr(&args[0]).0;
                    end_ssa_i32 = self.emit_expr(&args[1]).0;
                    step_ssa_i32 = self.emit_expr(&args[2]).0;
                }
                _ => {}
            }
        }

        // 3. Cast to index
        let start_ssa = self.next_ssa();
        self.push_line(&format!(
            "{} = arith.index_cast {} : i32 to index",
            start_ssa, start_ssa_i32
        ));
        let end_ssa = self.next_ssa();
        self.push_line(&format!(
            "{} = arith.index_cast {} : i32 to index",
            end_ssa, end_ssa_i32
        ));
        let step_ssa = self.next_ssa();
        self.push_line(&format!(
            "{} = arith.index_cast {} : i32 to index",
            step_ssa, step_ssa_i32
        ));

        // 4. Build iter_args
        let mut iter_args_str = String::new();
        let mut iter_yield_types = String::new();
        let mut iter_ssa_names = Vec::new();

        if !iter_vars.is_empty() {
            let mut parts = Vec::new();
            let mut types = Vec::new();
            for var in &iter_vars {
                let iter_ssa = self.next_ssa();
                iter_ssa_names.push(iter_ssa.clone());
                let (prev_ssa, prev_ty) = self.var_map.get(var).unwrap().clone();
                parts.push(format!("{} = {}", iter_ssa, prev_ssa));
                types.push(self.type_to_mlir(&prev_ty));
            }
            iter_args_str = format!(" iter_args({}) -> ({})", parts.join(", "), types.join(", "));
            iter_yield_types = format!(" : {}", types.join(", "));
        }

        // 5. Emit scf.for header
        let loop_results = if !iter_vars.is_empty() {
            let res: Vec<String> = iter_vars.iter().map(|_| self.next_ssa()).collect();
            format!("{} = ", res.join(", "))
        } else {
            String::new()
        };

        let loop_iv_ssa = self.next_ssa();
        let loop_iv_i32 = self.next_ssa();
        self.push_line(&format!(
            "{}scf.for {} = {} to {} step {}{} {{",
            loop_results, loop_iv_ssa, start_ssa, end_ssa, step_ssa, iter_args_str
        ));

        // 6. Inside loop body
        let old_indent = self.indent.clone();
        self.indent = format!("{}  ", old_indent);
        self.push_line(&format!(
            "{} = arith.index_cast {} : index to i32",
            loop_iv_i32, loop_iv_ssa
        ));

        let old_var_map = self.var_map.clone();
        self.var_map
            .insert(var_name.to_string(), (loop_iv_i32, Type::I32));
        for (i, var) in iter_vars.iter().enumerate() {
            let iter_ty = old_var_map.get(var).unwrap().1.clone();
            self.var_map
                .insert(var.clone(), (iter_ssa_names[i].clone(), iter_ty));
        }

        for b_stmt in body {
            self.emit_stmt(b_stmt);
        }

        // 7. scf.yield
        if !iter_vars.is_empty() {
            let yield_ssas: Vec<String> = iter_vars
                .iter()
                .map(|v| self.var_map.get(v).unwrap().0.clone())
                .collect();
            self.push_line(&format!(
                "scf.yield {}{}",
                yield_ssas.join(", "),
                iter_yield_types
            ));
        }

        self.indent = old_indent;
        self.push_line("}");

        // 8. Update parent scope
        self.var_map = old_var_map;
        if !iter_vars.is_empty() {
            let res_splits: Vec<&str> = loop_results
                .split(" =")
                .next()
                .unwrap()
                .split(", ")
                .collect();
            for (i, var) in iter_vars.iter().enumerate() {
                let ty = self.var_map.get(var).unwrap().1.clone();
                self.var_map
                    .insert(var.clone(), (res_splits[i].to_string(), ty));
            }
        }
    }

    // ── If/else ─────────────────────────────────────────────────────────

    fn emit_if(&mut self, cond: &Expr, then_body: &[Statement], else_body: &[Statement]) {
        let cond_ssa = self.emit_expr(cond).0;

        let mut mutated = std::collections::HashSet::new();
        fn find_stmt_mutations(stmt: &Statement, mutated: &mut std::collections::HashSet<String>) {
            match stmt {
                Statement::Assign(name, _) => {
                    mutated.insert(name.clone());
                }
                Statement::WithSourceLocation(inner, _) => {
                    find_stmt_mutations(inner, mutated);
                }
                Statement::If(_, t, f) => {
                    find_mutations(t, mutated);
                    find_mutations(f, mutated);
                }
                Statement::For(_, _, b) | Statement::While(_, b) => {
                    find_mutations(b, mutated);
                }
                _ => {}
            }
        }
        fn find_mutations(stmts: &[Statement], mutated: &mut std::collections::HashSet<String>) {
            for stmt in stmts {
                find_stmt_mutations(stmt, mutated);
            }
        }
        find_mutations(then_body, &mut mutated);
        find_mutations(else_body, &mut mutated);

        let mut if_vars: Vec<String> = mutated
            .into_iter()
            .filter(|k| self.var_map.contains_key(k))
            .collect();
        if_vars.sort();

        let if_yield_types = if !if_vars.is_empty() {
            let types: Vec<String> = if_vars
                .iter()
                .map(|v| {
                    let ty = self.var_map.get(v).unwrap().1.clone();
                    self.type_to_mlir(&ty)
                })
                .collect();
            format!(" -> ({})", types.join(", "))
        } else {
            String::new()
        };

        let if_results = if !if_vars.is_empty() {
            let res: Vec<String> = if_vars.iter().map(|_| self.next_ssa()).collect();
            format!("{} = ", res.join(", "))
        } else {
            String::new()
        };

        self.push_line(&format!(
            "{}scf.if {}{} {{",
            if_results, cond_ssa, if_yield_types
        ));

        // Then block
        let old_indent = self.indent.clone();
        self.indent = format!("{}  ", old_indent);
        let var_map_pre_if = self.var_map.clone();
        for stmt in then_body {
            self.emit_stmt(stmt);
        }
        if !if_vars.is_empty() {
            let yield_ssas: Vec<String> = if_vars
                .iter()
                .map(|v| self.var_map.get(v).unwrap().0.clone())
                .collect();
            self.push_line(&format!("scf.yield {}", yield_ssas.join(", ")));
        }
        self.indent = old_indent.clone();
        self.push_line("} else {");

        // Else block
        self.indent = format!("{}  ", old_indent);
        self.var_map = var_map_pre_if.clone();
        for stmt in else_body {
            self.emit_stmt(stmt);
        }
        if !if_vars.is_empty() {
            let yield_ssas: Vec<String> = if_vars
                .iter()
                .map(|v| self.var_map.get(v).unwrap().0.clone())
                .collect();
            self.push_line(&format!("scf.yield {}", yield_ssas.join(", ")));
        }
        self.indent = old_indent;
        self.push_line("}");

        self.var_map = var_map_pre_if;
        if !if_vars.is_empty() {
            let res_splits: Vec<&str> =
                if_results.split(" =").next().unwrap().split(", ").collect();
            for (i, var) in if_vars.iter().enumerate() {
                let ty = self.var_map.get(var).unwrap().1.clone();
                self.var_map
                    .insert(var.clone(), (res_splits[i].to_string(), ty));
            }
        }
    }

    // ── Expression emission (the core type-tracking engine) ─────────────

    fn emit_expr(&mut self, expr: &Expr) -> (String, Type) {
        match expr {
            Expr::Var(name) => self
                .var_map
                .get(name)
                .cloned()
                .unwrap_or_else(|| (format!("/* undefined: {} */", name), Type::Void)),
            Expr::Int(val) => {
                let ssa = self.next_ssa();
                self.push_line(&format!("{} = arith.constant {} : i32", ssa, val));
                (ssa, Type::I32)
            }
            Expr::Float(val) => {
                let ssa = self.next_ssa();
                self.push_line(&format!("{} = arith.constant {:.6e} : f32", ssa, val));
                (ssa, Type::F32)
            }
            Expr::Bool(val) => {
                let ssa = self.next_ssa();
                let bval = if *val { 1 } else { 0 };
                self.push_line(&format!("{} = arith.constant {} : i1", ssa, bval));
                (ssa, Type::I1)
            }
            Expr::BinaryOp(op, lhs, rhs) => self.emit_binary_op(op, lhs, rhs),
            Expr::Call(func_name, args) => self.emit_call(func_name, args),
            Expr::MethodCall(receiver, method, args) => {
                self.emit_method_call(receiver, method, args)
            }
        }
    }

    // ── Method calls ────────────────────────────────────────────────────

    fn emit_method_call(&mut self, receiver: &Expr, method: &str, args: &[Expr]) -> (String, Type) {
        let (recv_ssa, recv_ty) = self.emit_expr(receiver);

        match method {
            "expand_dims" => {
                let axis = args.first().and_then(Self::resolve_int).unwrap_or(0) as usize;
                let result_ty = Self::expand_dims_type(&recv_ty, axis);
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = tt.expand_dims {} {{axis = {} : i32}} : {} -> {}",
                    ssa,
                    recv_ssa,
                    axis,
                    self.type_to_mlir(&recv_ty),
                    self.type_to_mlir(&result_ty)
                ));
                (ssa, result_ty)
            }
            "trans" => {
                let result_ty = Self::trans_type(&recv_ty);
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = tt.trans {} {{order = array<i32: 1, 0>}} : {} -> {}",
                    ssa,
                    recv_ssa,
                    self.type_to_mlir(&recv_ty),
                    self.type_to_mlir(&result_ty)
                ));
                (ssa, result_ty)
            }
            "cast" => {
                // .cast::<T>() — in the IR AST, the target type is passed as an
                // Int arg encoding the Type enum discriminant. For now we support
                // common casts via the arg literal convention:
                // cast(16) → f16, cast(32) → f32, etc.
                let target_elem = args
                    .first()
                    .and_then(Self::resolve_int)
                    .map(|v| match v {
                        16 => Type::F16,
                        17 => Type::BF16,
                        32 => Type::F32,
                        64 => Type::F64,
                        852 => Type::F8E5M2,
                        853 => Type::F8E5M2FNUZ,
                        843 => Type::F8E4M3FN,
                        844 => Type::F8E4M3FNUZ,
                        845 => Type::F8E4M3B11FNUZ,
                        320 => Type::I32,
                        640 => Type::I64,
                        _ => Type::F32,
                    })
                    .unwrap_or(Type::F32);
                let target_ty = match &recv_ty {
                    Type::Tensor(shape, _) => {
                        Type::Tensor(shape.clone(), Box::new(target_elem.clone()))
                    }
                    _ => target_elem.clone(),
                };
                // Triton uses tt.fp_to_fp for FP8 float conversions; arith.truncf/extf
                // are only valid for builtin floating-point types.
                let src_elem = Self::elem_type(&recv_ty);
                let ssa = self.next_ssa();
                let fp8_float_cast = (Self::is_fp8_type(src_elem)
                    || Self::is_fp8_type(&target_elem))
                    && Self::scalar_float_width(src_elem).is_some()
                    && Self::scalar_float_width(&target_elem).is_some();
                if fp8_float_cast {
                    let rounding = match (
                        Self::scalar_float_width(src_elem),
                        Self::scalar_float_width(&target_elem),
                    ) {
                        (Some(src_width), Some(target_width)) if target_width < src_width => {
                            ", rounding = rtne"
                        }
                        _ => "",
                    };
                    self.push_line(&format!(
                        "{} = tt.fp_to_fp {}{} : {} -> {}",
                        ssa,
                        recv_ssa,
                        rounding,
                        self.type_to_mlir(&recv_ty),
                        self.type_to_mlir(&target_ty)
                    ));
                } else {
                    let op_name = Self::cast_op_name(src_elem, &target_elem);
                    self.push_line(&format!(
                        "{} = {} {} : {} to {}",
                        ssa,
                        op_name,
                        recv_ssa,
                        self.type_to_mlir(&recv_ty),
                        self.type_to_mlir(&target_ty)
                    ));
                }
                (ssa, target_ty)
            }
            "splat" => {
                // .splat(size) — broadcast scalar to a 1-D tensor
                let size = args
                    .first()
                    .and_then(Self::resolve_const_int)
                    .unwrap_or_else(|| {
                        panic!(
                            ".splat(size): `size` must be a compile-time constant.\n\
                             Tensor shapes in Triton must be known at compile time.\n\
                             Use a const generic parameter for the size."
                        )
                    }) as usize;
                let result_ty = Type::Tensor(vec![size], Box::new(recv_ty.clone()));
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = tt.splat {} : {} -> {}",
                    ssa,
                    recv_ssa,
                    self.type_to_mlir(&recv_ty),
                    self.type_to_mlir(&result_ty)
                ));
                (ssa, result_ty)
            }
            // ── reshape variants ─────────────────────────────────
            "reshape" | "reshape_to_1d" | "reshape_to_2d" | "reshape_to_3d" => {
                let new_shape = Self::resolve_dim_args(args, method);
                let result_ty = Self::reshape_type(&recv_ty, &new_shape);
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = tt.reshape {} : {} -> {}",
                    ssa,
                    recv_ssa,
                    self.type_to_mlir(&recv_ty),
                    self.type_to_mlir(&result_ty)
                ));
                (ssa, result_ty)
            }
            // ── permute variants ─────────────────────────────────
            "permute" | "permute_2d" | "permute_3d" => {
                let order = Self::resolve_dim_args(args, method);
                let result_ty = Self::permute_type(&recv_ty, &order);
                let ssa = self.next_ssa();
                // Build the order array attribute: array<i32: 1, 0>
                let order_str = order
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                self.push_line(&format!(
                    "{} = tt.trans {} {{order = array<i32: {}>}} : {} -> {}",
                    ssa,
                    recv_ssa,
                    order_str,
                    self.type_to_mlir(&recv_ty),
                    self.type_to_mlir(&result_ty)
                ));
                (ssa, result_ty)
            }
            _ => {
                panic!(
                    "unsupported tensor method `.{}()` in Rust DSL MLIR generation; \
                     supported tensor methods include: {}",
                    method,
                    Self::supported_tensor_methods().join(", ")
                );
            }
        }
    }

    /// Resolve method call arguments as compile-time constant dimension values.
    ///
    /// Handles two patterns:
    /// - Direct integer args: `.reshape_to_2d(16, 16)` → args = [Int(16), Int(16)]
    /// - Flattened array args: `.reshape(&[16, 16])` → args = [Int(16), Int(16)]
    ///   (already flattened by the proc-macro's `try_extract_array_elements`)
    fn resolve_dim_args(args: &[Expr], method_name: &str) -> Vec<usize> {
        args.iter()
            .enumerate()
            .map(|(i, arg)| {
                Self::resolve_const_int(arg).unwrap_or_else(|| {
                    panic!(
                        ".{}(): dimension {} must be a compile-time constant.\n\
                     Tensor shapes in Triton must be known at compile time.\n\
                     Use a const generic parameter for the dimension.",
                        method_name, i
                    )
                }) as usize
            })
            .collect()
    }

    fn expect_array_arg<'a>(expr: &'a Expr, intrinsic: &str, arg_name: &str) -> &'a [Expr] {
        match expr {
            Expr::Call(name, elems) if name == "__array" => elems,
            _ => panic!(
                "{}: `{}` must be an array or slice literal, e.g. `&[M, N]`",
                intrinsic, arg_name
            ),
        }
    }

    fn emit_expr_as_i32(&mut self, expr: &Expr, intrinsic: &str, arg_name: &str) -> String {
        let (ssa, ty) = self.emit_expr(expr);
        match ty {
            Type::I32 => ssa,
            Type::I64 => {
                let narrowed = self.next_ssa();
                self.push_line(&format!("{} = arith.trunci {} : i64 to i32", narrowed, ssa));
                narrowed
            }
            other => panic!(
                "{}: `{}` entries must lower to i32-compatible integer values, got {:?}",
                intrinsic, arg_name, other
            ),
        }
    }

    fn emit_expr_as_i64(&mut self, expr: &Expr, intrinsic: &str, arg_name: &str) -> String {
        if let Some(v) = Self::resolve_const_int(expr) {
            return self.emit_scalar_constant(&Type::I64, &v.to_string());
        }

        let (ssa, ty) = self.emit_expr(expr);
        match ty {
            Type::I64 => ssa,
            Type::I32 => {
                let widened = self.next_ssa();
                self.push_line(&format!("{} = arith.extsi {} : i32 to i64", widened, ssa));
                widened
            }
            other => panic!(
                "{}: `{}` entries must lower to i64-compatible integer values, got {:?}",
                intrinsic, arg_name, other
            ),
        }
    }

    fn resolve_block_shape(block_shape_args: &[Expr], intrinsic: &str) -> Vec<usize> {
        if block_shape_args.is_empty() {
            panic!("{}: `block_shape` must not be empty", intrinsic);
        }

        block_shape_args
            .iter()
            .enumerate()
            .map(|(i, arg)| {
                let dim = Self::resolve_const_int(arg).unwrap_or_else(|| {
                    panic!(
                        "{}: block_shape dimension {} must be a compile-time constant",
                        intrinsic, i
                    )
                });
                if dim <= 0 {
                    panic!(
                        "{}: block_shape dimension {} must be positive, got {}",
                        intrinsic, i, dim
                    );
                }
                dim as usize
            })
            .collect()
    }

    fn emit_make_tensor_descriptor(&mut self, args: &[Expr]) -> (String, Type) {
        const INTRINSIC: &str = "triton::make_tensor_descriptor";
        if args.len() != 4 {
            panic!(
                "{} expects 4 arguments: base, shape, strides, block_shape; got {}",
                INTRINSIC,
                args.len()
            );
        }

        let (base_ssa, base_ty) = self.emit_expr(&args[0]);
        let elem_ty = match &base_ty {
            Type::Ptr(inner, _) => *inner.clone(),
            other => panic!(
                "{}: `base` must be a pointer-like Tensor argument, got {:?}",
                INTRINSIC, other
            ),
        };

        let shape_args = Self::expect_array_arg(&args[1], INTRINSIC, "shape");
        let stride_args = Self::expect_array_arg(&args[2], INTRINSIC, "strides");
        let block_shape_args = Self::expect_array_arg(&args[3], INTRINSIC, "block_shape");

        if shape_args.len() != stride_args.len() || shape_args.len() != block_shape_args.len() {
            panic!(
                "{}: shape, strides, and block_shape must have the same rank; got {}, {}, {}",
                INTRINSIC,
                shape_args.len(),
                stride_args.len(),
                block_shape_args.len()
            );
        }

        let shape_ssas: Vec<String> = shape_args
            .iter()
            .map(|arg| self.emit_expr_as_i32(arg, INTRINSIC, "shape"))
            .collect();
        let stride_ssas: Vec<String> = stride_args
            .iter()
            .map(|arg| self.emit_expr_as_i64(arg, INTRINSIC, "strides"))
            .collect();
        let block_shape = Self::resolve_block_shape(block_shape_args, INTRINSIC);
        let desc_ty = Type::TensorDesc(block_shape, Box::new(elem_ty));
        let ssa = self.next_ssa();
        self.push_line(&format!(
            "{} = tt.make_tensor_descriptor {}, [{}], [{}] : {}, {}",
            ssa,
            base_ssa,
            shape_ssas.join(", "),
            stride_ssas.join(", "),
            self.type_to_mlir(&base_ty),
            self.type_to_mlir(&desc_ty)
        ));
        (ssa, desc_ty)
    }

    fn emit_descriptor_load(&mut self, args: &[Expr]) -> (String, Type) {
        const INTRINSIC: &str = "triton::descriptor_load";
        if args.len() != 2 {
            panic!(
                "{} expects 2 arguments: descriptor, offsets; got {}",
                INTRINSIC,
                args.len()
            );
        }

        let (desc_ssa, desc_ty) = self.emit_expr(&args[0]);
        let offsets = Self::expect_array_arg(&args[1], INTRINSIC, "offsets");
        let (block_shape, elem_ty) = match &desc_ty {
            Type::TensorDesc(shape, elem) => (shape.clone(), elem.clone()),
            other => panic!(
                "{}: first argument must be a TensorDescriptor, got {:?}",
                INTRINSIC, other
            ),
        };
        if offsets.len() != block_shape.len() {
            panic!(
                "{}: offsets rank {} does not match descriptor rank {}",
                INTRINSIC,
                offsets.len(),
                block_shape.len()
            );
        }

        let offset_ssas: Vec<String> = offsets
            .iter()
            .map(|arg| self.emit_expr_as_i32(arg, INTRINSIC, "offsets"))
            .collect();
        let result_ty = Type::Tensor(block_shape, elem_ty);
        let ssa = self.next_ssa();
        self.push_line(&format!(
            "{} = tt.descriptor_load {}[{}] : {} -> {}",
            ssa,
            desc_ssa,
            offset_ssas.join(", "),
            self.type_to_mlir(&desc_ty),
            self.type_to_mlir(&result_ty)
        ));
        (ssa, result_ty)
    }

    fn emit_descriptor_store(&mut self, args: &[Expr]) -> (String, Type) {
        const INTRINSIC: &str = "triton::descriptor_store";
        if args.len() != 3 {
            panic!(
                "{} expects 3 arguments: descriptor, offsets, value; got {}",
                INTRINSIC,
                args.len()
            );
        }

        let (desc_ssa, desc_ty) = self.emit_expr(&args[0]);
        let offsets = Self::expect_array_arg(&args[1], INTRINSIC, "offsets");
        let (block_shape, elem_ty) = match &desc_ty {
            Type::TensorDesc(shape, elem) => (shape.clone(), elem.clone()),
            other => panic!(
                "{}: first argument must be a TensorDescriptor, got {:?}",
                INTRINSIC, other
            ),
        };
        if offsets.len() != block_shape.len() {
            panic!(
                "{}: offsets rank {} does not match descriptor rank {}",
                INTRINSIC,
                offsets.len(),
                block_shape.len()
            );
        }

        let offset_ssas: Vec<String> = offsets
            .iter()
            .map(|arg| self.emit_expr_as_i32(arg, INTRINSIC, "offsets"))
            .collect();
        let (value_ssa, value_ty) = self.emit_expr(&args[2]);
        let expected_value_ty = Type::Tensor(block_shape, elem_ty);
        if value_ty != expected_value_ty {
            panic!(
                "{}: value type {:?} does not match descriptor block type {:?}",
                INTRINSIC, value_ty, expected_value_ty
            );
        }

        self.push_line(&format!(
            "tt.descriptor_store {}[{}], {} : {}, {}",
            desc_ssa,
            offset_ssas.join(", "),
            value_ssa,
            self.type_to_mlir(&desc_ty),
            self.type_to_mlir(&value_ty)
        ));
        (String::new(), Type::Void)
    }

    // ── Function calls ──────────────────────────────────────────────────

    fn emit_call(&mut self, func_name: &str, args: &[Expr]) -> (String, Type) {
        if !func_name.starts_with("triton::") {
            // User device function call
            let mut arg_ssas = Vec::new();
            let mut arg_tys = Vec::new();
            for arg in args {
                let (s, t) = self.emit_expr(arg);
                arg_ssas.push(s);
                arg_tys.push(t);
            }
            let ssa = self.next_ssa();
            let arg_ty_strs: Vec<String> = arg_tys.iter().map(|t| self.type_to_mlir(t)).collect();
            self.push_line(&format!(
                "{} = tt.call @{}({}) : ({}) -> f32",
                ssa,
                func_name,
                arg_ssas.join(", "),
                arg_ty_strs.join(", ")
            ));
            return (ssa, Type::F32);
        }

        match func_name {
            "triton::program_id" => {
                let ssa = self.next_ssa();
                let axis_val = args.first().and_then(Self::resolve_int).unwrap_or(0);
                let axis_char = Self::program_id_axis_char(axis_val);
                self.push_line(&format!("{} = tt.get_program_id {} : i32", ssa, axis_char));
                (ssa, Type::I32)
            }
            "triton::arange" => {
                let start = args.first().and_then(Self::resolve_const_int).unwrap_or_else(|| {
                    panic!(
                        "triton::arange: `start` must be a compile-time constant.\n\
                         Got a runtime expression that cannot be resolved at MLIR generation time.\n\
                         Hint: use a const generic parameter, e.g.:\n\
                         \n\
                         fn my_kernel<const BLOCK_SIZE: i32>(...) {{\n\
                             let offsets = triton::arange(0, BLOCK_SIZE);\n\
                         }}"
                    )
                }) as i32;
                let end = args.get(1).and_then(Self::resolve_const_int).unwrap_or_else(|| {
                    panic!(
                        "triton::arange: `end` must be a compile-time constant.\n\
                         Got a runtime expression (e.g. a kernel argument) that cannot be resolved.\n\
                         \n\
                         In Triton, tensor shapes must be known at compile time. Use a const generic\n\
                         for the block size, and a runtime argument only for masks / loop bounds:\n\
                         \n\
                         fn my_kernel<const BLOCK_SIZE: i32>(..., n_elements: i32) {{\n\
                             let offsets = triton::arange(0, BLOCK_SIZE);  // ✓ constexpr shape\n\
                             let mask = offsets < n_elements;              // ✓ dynamic mask\n\
                         }}"
                    )
                }) as i32;
                let size = (end - start) as usize;
                let ret_ty = Type::Tensor(vec![size], Box::new(Type::I32));
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = tt.make_range {{start = {} : i32, end = {} : i32}} : {}",
                    ssa,
                    start,
                    end,
                    self.type_to_mlir(&ret_ty)
                ));
                (ssa, ret_ty)
            }
            "triton::zeros" => {
                // zeros(dim0) or zeros(dim0, dim1)
                let mut shape = Vec::new();
                for (i, arg) in args.iter().enumerate() {
                    if let Some(v) = Self::resolve_const_int(arg) {
                        shape.push(v as usize);
                    } else {
                        panic!(
                            "triton::zeros: dimension {} must be a compile-time constant.\n\
                             Got a runtime expression that cannot be resolved at MLIR generation time.\n\
                             \n\
                             In Triton, tensor shapes must be known at compile time. Use const generics:\n\
                             \n\
                             fn my_kernel<const BLOCK_M: i32, const BLOCK_N: i32>(...) {{\n\
                                 let acc = triton::zeros::<f32>(BLOCK_M, BLOCK_N);\n\
                             }}",
                            i
                        );
                    }
                }
                if shape.is_empty() {
                    shape.push(64);
                }
                let ret_ty = Type::Tensor(shape, Box::new(Type::F32));
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = arith.constant dense<0.000000e+00> : {}",
                    ssa,
                    self.type_to_mlir(&ret_ty)
                ));
                (ssa, ret_ty)
            }
            "triton::load" | "triton::load_masked" => {
                let mut arg_ssas = Vec::new();
                let mut arg_tys = Vec::new();
                for arg in args {
                    let (s, t) = self.emit_expr(arg);
                    arg_ssas.push(s);
                    arg_tys.push(t);
                }
                let ptr_ty = &arg_tys[0];
                // Determine result type from pointer type
                let ret_ty = match ptr_ty {
                    Type::Ptr(inner, _) => *inner.clone(),
                    Type::Tensor(shape, inner_ptr) => {
                        if let Type::Ptr(inner, _) = &**inner_ptr {
                            Type::Tensor(shape.clone(), inner.clone())
                        } else {
                            ptr_ty.clone()
                        }
                    }
                    _ => ptr_ty.clone(),
                };
                let ssa = self.next_ssa();
                let ptr_ty_str = self.type_to_mlir(ptr_ty);
                if arg_ssas.len() > 1 {
                    self.push_line(&format!(
                        "{} = tt.load {}, {} : {}",
                        ssa,
                        arg_ssas[0],
                        arg_ssas[1..].join(", "),
                        ptr_ty_str
                    ));
                } else {
                    self.push_line(&format!(
                        "{} = tt.load {} : {}",
                        ssa, arg_ssas[0], ptr_ty_str
                    ));
                }
                (ssa, ret_ty)
            }
            "triton::store" | "triton::store_masked" => {
                let mut arg_ssas = Vec::new();
                let mut arg_tys = Vec::new();
                for arg in args {
                    let (s, t) = self.emit_expr(arg);
                    arg_ssas.push(s);
                    arg_tys.push(t);
                }
                let ptr_ty_str = self.type_to_mlir(&arg_tys[0]);
                self.push_line(&format!(
                    "tt.store {} : {}",
                    arg_ssas.join(", "),
                    ptr_ty_str
                ));
                (String::new(), Type::Void)
            }
            "triton::make_tensor_descriptor" => self.emit_make_tensor_descriptor(args),
            "triton::descriptor_load" => self.emit_descriptor_load(args),
            "triton::descriptor_store" => self.emit_descriptor_store(args),
            "triton::dot" | "triton::dot_with_input_precision" => {
                let input_precision = if func_name == "triton::dot_with_input_precision" {
                    let code = args
                        .get(3)
                        .and_then(Self::resolve_const_int)
                        .unwrap_or_else(|| {
                            panic!(
                                "triton::dot_with_input_precision requires a compile-time \
                                 triton::InputPrecision variant as its fourth argument"
                            )
                        });
                    Some(Self::dot_input_precision_attr(code).unwrap_or_else(|| {
                        panic!(
                            "unsupported triton::InputPrecision code {}; expected Tf32, \
                             Tf32x3, Ieee, Bf16x3, or Bf16x6",
                            code
                        )
                    }))
                } else {
                    None
                };

                let mut arg_ssas = Vec::new();
                let mut arg_tys = Vec::new();
                for arg in args.iter().take(3) {
                    let (s, t) = self.emit_expr(arg);
                    arg_ssas.push(s);
                    arg_tys.push(t);
                }
                // tt.dot %a, %b, %c : tensor<MxKxf32> * tensor<KxNxf32> -> tensor<MxNxf32>
                let a_ty = &arg_tys[0];
                let b_ty = &arg_tys[1];
                let c_ty = if arg_tys.len() > 2 { &arg_tys[2] } else { a_ty };
                let ssa = self.next_ssa();
                let a_ty_str = self.type_to_mlir(a_ty);
                let b_ty_str = self.type_to_mlir(b_ty);
                let c_ty_str = self.type_to_mlir(c_ty);
                let precision_attr = input_precision
                    .map(|precision| format!(", inputPrecision = {}", precision))
                    .unwrap_or_default();
                self.push_line(&format!(
                    "{} = tt.dot {}, {}, {}{} : {} * {} -> {}",
                    ssa,
                    arg_ssas[0],
                    arg_ssas[1],
                    arg_ssas.get(2).unwrap_or(&arg_ssas[0]),
                    precision_attr,
                    a_ty_str,
                    b_ty_str,
                    c_ty_str
                ));
                (ssa, c_ty.clone())
            }
            // ── Unary math ops ────────────────────────────────────
            "triton::exp" | "triton::log" | "triton::sqrt" | "triton::sin" | "triton::cos"
            | "triton::tanh" => {
                let (val_ssa, val_ty) = self.emit_expr(&args[0]);
                let ty_str = self.type_to_mlir(&val_ty);

                if func_name == "triton::tanh" {
                    // Avoid emitting `math.tanh` directly: the lowering pipeline accepts
                    // tensor `math.exp`, but rejects tensor `math.tanh`.
                    // tanh(x) = 2 / (1 + exp(-2x)) - 1
                    let two = self.emit_constant_like(&val_ty, "2.000000e+00", "2");
                    let one = self.emit_constant_like(&val_ty, "1.000000e+00", "1");
                    let neg_one = self.emit_constant_like(&val_ty, "-1.000000e+00", "-1");

                    let double_x = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.mulf {}, {} : {}",
                        double_x, val_ssa, two, ty_str
                    ));
                    let neg_double_x = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.mulf {}, {} : {}",
                        neg_double_x, double_x, neg_one, ty_str
                    ));
                    let exp_neg_double_x = self.next_ssa();
                    self.push_line(&format!(
                        "{} = math.exp {} : {}",
                        exp_neg_double_x, neg_double_x, ty_str
                    ));
                    let denom = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.addf {}, {} : {}",
                        denom, one, exp_neg_double_x, ty_str
                    ));
                    let scaled_sigmoid = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.divf {}, {} : {}",
                        scaled_sigmoid, two, denom, ty_str
                    ));
                    let ssa = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.subf {}, {} : {}",
                        ssa, scaled_sigmoid, one, ty_str
                    ));
                    (ssa, val_ty)
                } else {
                    let math_op = match func_name {
                        "triton::exp" => "math.exp",
                        "triton::log" => "math.log",
                        "triton::sqrt" => "math.sqrt",
                        "triton::sin" => "math.sin",
                        "triton::cos" => "math.cos",
                        _ => unreachable!(),
                    };
                    let ssa = self.next_ssa();
                    self.push_line(&format!("{} = {} {} : {}", ssa, math_op, val_ssa, ty_str));
                    (ssa, val_ty)
                }
            }
            // ── relu(x) → maximum(x, 0.0) ───────────────────────
            "triton::relu" => {
                let (val_ssa, val_ty) = self.emit_expr(&args[0]);
                let elem_ty = Self::elem_type(&val_ty);
                let zero_ssa = self.emit_constant_like(&val_ty, "0.000000e+00", "0");
                let op = if Self::is_float_type(elem_ty) {
                    "arith.maximumf"
                } else {
                    "arith.maxsi"
                };
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = {} {}, {} : {}",
                    ssa,
                    op,
                    val_ssa,
                    zero_ssa,
                    self.type_to_mlir(&val_ty)
                ));
                (ssa, val_ty)
            }
            // ── sigmoid(x) → 1.0 / (1.0 + exp(-x)) ─────────────
            "triton::sigmoid" => {
                let (val_ssa, val_ty) = self.emit_expr(&args[0]);
                let ty_str = self.type_to_mlir(&val_ty);
                let neg_one = self.emit_constant_like(&val_ty, "-1.000000e+00", "-1");
                let neg_x = self.next_ssa();
                self.push_line(&format!(
                    "{} = arith.mulf {}, {} : {}",
                    neg_x, val_ssa, neg_one, ty_str
                ));
                // exp_neg_x = exp(-x)
                let exp_neg_x = self.next_ssa();
                self.push_line(&format!("{} = math.exp {} : {}", exp_neg_x, neg_x, ty_str));
                // one = 1.0 (splatted if tensor)
                let one_ssa = self.emit_constant_like(&val_ty, "1.000000e+00", "1");
                // denom = 1.0 + exp(-x)
                let denom = self.next_ssa();
                self.push_line(&format!(
                    "{} = arith.addf {}, {} : {}",
                    denom, one_ssa, exp_neg_x, ty_str
                ));
                // result = 1.0 / denom
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = arith.divf {}, {} : {}",
                    ssa, one_ssa, denom, ty_str
                ));
                (ssa, val_ty)
            }
            // ── maximum(a, b) → arith.maximumf / arith.maxsi ────
            "triton::maximum" => {
                let (a_ssa, a_ty) = self.emit_expr(&args[0]);
                let (b_ssa, _b_ty) = self.emit_expr(&args[1]);
                let op = if Self::is_float_type(Self::elem_type(&a_ty)) {
                    "arith.maximumf"
                } else {
                    "arith.maxsi"
                };
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = {} {}, {} : {}",
                    ssa,
                    op,
                    a_ssa,
                    b_ssa,
                    self.type_to_mlir(&a_ty)
                ));
                (ssa, a_ty)
            }
            // ── minimum(a, b) → arith.minimumf / arith.minsi ────
            "triton::minimum" => {
                let (a_ssa, a_ty) = self.emit_expr(&args[0]);
                let (b_ssa, _b_ty) = self.emit_expr(&args[1]);
                let op = if Self::is_float_type(Self::elem_type(&a_ty)) {
                    "arith.minimumf"
                } else {
                    "arith.minsi"
                };
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = {} {}, {} : {}",
                    ssa,
                    op,
                    a_ssa,
                    b_ssa,
                    self.type_to_mlir(&a_ty)
                ));
                (ssa, a_ty)
            }
            // ── abs(x) → max(x, -x) / maxsi(x, -x) ──────────────
            "triton::abs" => {
                let (val_ssa, val_ty) = self.emit_expr(&args[0]);
                let ty_str = self.type_to_mlir(&val_ty);
                let neg_one = self.emit_constant_like(&val_ty, "-1.000000e+00", "-1");
                let neg_x = self.next_ssa();
                let mul_op = if Self::is_float_type(Self::elem_type(&val_ty)) {
                    "arith.mulf"
                } else {
                    "arith.muli"
                };
                self.push_line(&format!(
                    "{} = {} {}, {} : {}",
                    neg_x, mul_op, val_ssa, neg_one, ty_str
                ));
                let abs_op = if Self::is_float_type(Self::elem_type(&val_ty)) {
                    "arith.maximumf"
                } else {
                    "arith.maxsi"
                };
                let ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = {} {}, {} : {}",
                    ssa, abs_op, val_ssa, neg_x, ty_str
                ));
                (ssa, val_ty)
            }
            // ── floor_div(a, b) ──────────────────────────────────
            "triton::floor_div" => {
                let (a_ssa, a_ty) = self.emit_expr(&args[0]);
                let (b_ssa, _b_ty) = self.emit_expr(&args[1]);
                let ty_str = self.type_to_mlir(&a_ty);
                if Self::is_float_type(Self::elem_type(&a_ty)) {
                    let div = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.divf {}, {} : {}",
                        div, a_ssa, b_ssa, ty_str
                    ));
                    let ssa = self.next_ssa();
                    self.push_line(&format!("{} = math.floor {} : {}", ssa, div, ty_str));
                    (ssa, a_ty)
                } else {
                    let ssa = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.floordivsi {}, {} : {}",
                        ssa, a_ssa, b_ssa, ty_str
                    ));
                    (ssa, a_ty)
                }
            }
            // ── where_(cond, true_val, false_val) → arith.select ─
            "triton::where_" | "triton::where" => {
                let (cond_ssa, cond_ty) = self.emit_expr(&args[0]);
                let (true_ssa, true_ty) = self.emit_expr(&args[1]);
                let (false_ssa, _false_ty) = self.emit_expr(&args[2]);
                let ssa = self.next_ssa();
                // For tensor conditions: arith.select %cond, %true, %false : tensor<Nxi1>, tensor<Nxf32>
                // For scalar conditions: arith.select %cond, %true, %false : f32
                let type_annotation = match &cond_ty {
                    Type::Tensor(_, _) => format!(
                        "{}, {}",
                        self.type_to_mlir(&cond_ty),
                        self.type_to_mlir(&true_ty)
                    ),
                    _ => self.type_to_mlir(&true_ty),
                };
                self.push_line(&format!(
                    "{} = arith.select {}, {}, {} : {}",
                    ssa, cond_ssa, true_ssa, false_ssa, type_annotation
                ));
                (ssa, true_ty)
            }
            // ── atomic_add / atomic_max ──────────────────────────
            "triton::atomic_add" | "triton::atomic_max" => {
                let mut arg_ssas = Vec::new();
                let mut arg_tys = Vec::new();
                for arg in args {
                    let (s, t) = self.emit_expr(arg);
                    arg_ssas.push(s);
                    arg_tys.push(t);
                }
                let rmw_op = if func_name == "triton::atomic_add" {
                    if Self::is_float_type(Self::elem_type(&arg_tys[1])) {
                        "fadd"
                    } else {
                        "add"
                    }
                } else {
                    "max"
                };
                // Match Triton's frontend defaults when the caller does not
                // explicitly pass `sem=` / `scope=`.
                let sem = "acq_rel";
                let scope = "gpu";
                let ptr_ty = &arg_tys[0];
                let val_ty = &arg_tys[1];
                let mask_ty = match val_ty {
                    Type::Tensor(shape, _) => Type::Tensor(shape.clone(), Box::new(Type::I1)),
                    _ => Type::I1,
                };

                if func_name == "triton::atomic_max" && Self::is_float_type(Self::elem_type(val_ty))
                {
                    let bit_elem_ty = match Self::elem_type(val_ty) {
                        Type::F32 => Type::I32,
                        Type::F64 => Type::I64,
                        other => panic!("atomic_max float lowering does not support {:?}", other),
                    };
                    let bit_val_ty = match val_ty {
                        Type::Tensor(shape, _) => {
                            Type::Tensor(shape.clone(), Box::new(bit_elem_ty.clone()))
                        }
                        _ => bit_elem_ty.clone(),
                    };
                    let bit_ptr_ty = match ptr_ty {
                        Type::Ptr(_, addrspace) => {
                            Type::Ptr(Box::new(bit_elem_ty.clone()), *addrspace)
                        }
                        Type::Tensor(shape, inner_ptr) => {
                            let addrspace = match &**inner_ptr {
                                Type::Ptr(_, addrspace) => *addrspace,
                                other => {
                                    panic!("atomic_max expects pointer operands, got {:?}", other)
                                }
                            };
                            Type::Tensor(
                                shape.clone(),
                                Box::new(Type::Ptr(Box::new(bit_elem_ty.clone()), addrspace)),
                            )
                        }
                        other => panic!("atomic_max expects pointer operands, got {:?}", other),
                    };

                    let ptr_bits = self.emit_bitcast(&arg_ssas[0], ptr_ty, &bit_ptr_ty);
                    let val_bits = self.emit_bitcast(&arg_ssas[1], val_ty, &bit_val_ty);

                    let zero = self.emit_constant_like(val_ty, "0.000000e+00", "0");
                    let neg_mask = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.cmpf olt, {}, {} : {}",
                        neg_mask,
                        arg_ssas[1],
                        zero,
                        self.type_to_mlir(val_ty)
                    ));

                    let all_true = self.emit_constant_like(&mask_ty, "1.000000e+00", "1");
                    let base_mask = if arg_ssas.len() > 2 {
                        arg_ssas[2].clone()
                    } else {
                        all_true.clone()
                    };

                    let not_neg = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.xori {}, {} : {}",
                        not_neg,
                        neg_mask,
                        all_true,
                        self.type_to_mlir(&mask_ty)
                    ));

                    let pos_mask = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.andi {}, {} : {}",
                        pos_mask,
                        base_mask,
                        not_neg,
                        self.type_to_mlir(&mask_ty)
                    ));

                    let neg_mask_masked = self.next_ssa();
                    self.push_line(&format!(
                        "{} = arith.andi {}, {} : {}",
                        neg_mask_masked,
                        base_mask,
                        neg_mask,
                        self.type_to_mlir(&mask_ty)
                    ));

                    let pos_ret = self.next_ssa();
                    self.push_line(&format!(
                        "{} = tt.atomic_rmw max, {}, {}, {}, {}, {} : ({}, {}, {}) -> {}",
                        pos_ret,
                        sem,
                        scope,
                        ptr_bits,
                        val_bits,
                        pos_mask,
                        self.type_to_mlir(&bit_ptr_ty),
                        self.type_to_mlir(&bit_val_ty),
                        self.type_to_mlir(&mask_ty),
                        self.type_to_mlir(&bit_val_ty)
                    ));

                    let neg_ret = self.next_ssa();
                    self.push_line(&format!(
                        "{} = tt.atomic_rmw umin, {}, {}, {}, {}, {} : ({}, {}, {}) -> {}",
                        neg_ret,
                        sem,
                        scope,
                        ptr_bits,
                        val_bits,
                        neg_mask_masked,
                        self.type_to_mlir(&bit_ptr_ty),
                        self.type_to_mlir(&bit_val_ty),
                        self.type_to_mlir(&mask_ty),
                        self.type_to_mlir(&bit_val_ty)
                    ));

                    let result_bits = self.next_ssa();
                    let select_ty = match &mask_ty {
                        Type::Tensor(_, _) => format!(
                            "{}, {}",
                            self.type_to_mlir(&mask_ty),
                            self.type_to_mlir(&bit_val_ty)
                        ),
                        _ => self.type_to_mlir(&bit_val_ty),
                    };
                    self.push_line(&format!(
                        "{} = arith.select {}, {}, {} : {}",
                        result_bits, neg_mask, neg_ret, pos_ret, select_ty
                    ));

                    let result = self.emit_bitcast(&result_bits, &bit_val_ty, val_ty);
                    return (result, val_ty.clone());
                }

                let ssa = self.next_ssa();
                if arg_ssas.len() > 2 {
                    self.push_line(&format!(
                        "{} = tt.atomic_rmw {}, {}, {}, {}, {}, {} : ({}, {}, {}) -> {}",
                        ssa,
                        rmw_op,
                        sem,
                        scope,
                        arg_ssas[0],
                        arg_ssas[1],
                        arg_ssas[2],
                        self.type_to_mlir(ptr_ty),
                        self.type_to_mlir(val_ty),
                        self.type_to_mlir(&mask_ty),
                        self.type_to_mlir(val_ty)
                    ));
                } else {
                    self.push_line(&format!(
                        "{} = tt.atomic_rmw {}, {}, {}, {}, {} : ({}, {}) -> {}",
                        ssa,
                        rmw_op,
                        sem,
                        scope,
                        arg_ssas[0],
                        arg_ssas[1],
                        self.type_to_mlir(ptr_ty),
                        self.type_to_mlir(val_ty),
                        self.type_to_mlir(val_ty)
                    ));
                }
                (ssa, val_ty.clone())
            }
            // ── Reductions ──────────────────────────────────────
            "triton::max" | "triton::sum" => {
                let reduce_type = if func_name == "triton::max" {
                    "max"
                } else {
                    "sum"
                };
                let (operand_ssa, operand_ty) = self.emit_expr(&args[0]);
                let axis = args.get(1).and_then(Self::resolve_int).unwrap_or(0) as usize;
                self.emit_reduce(&operand_ssa, &operand_ty, axis, reduce_type)
            }
            // ── debug_barrier ────────────────────────────────────
            "triton::debug_barrier" => {
                self.push_line("gpu.barrier");
                (String::new(), Type::Void)
            }
            _ => {
                panic!(
                    "unsupported Triton intrinsic `{}` in Rust DSL MLIR generation; \
                     supported intrinsics include: {}",
                    func_name,
                    Self::supported_triton_intrinsics().join(", ")
                );
            }
        }
    }

    // ── Reduce (with region body) ───────────────────────────────────────

    fn emit_reduce(
        &mut self,
        operand_ssa: &str,
        operand_ty: &Type,
        axis: usize,
        reduce_type: &str,
    ) -> (String, Type) {
        let result_ty = Self::reduce_type(operand_ty, axis);
        let elem_ty = Self::elem_type(operand_ty);
        let is_float = Self::is_float_type(elem_ty);

        let combine_op = match reduce_type {
            "sum" => {
                if is_float {
                    "arith.addf"
                } else {
                    "arith.addi"
                }
            }
            "max" => {
                if is_float {
                    "arith.maximumf"
                } else {
                    "arith.maxsi"
                }
            }
            _ => "arith.addf",
        };

        let res = self.next_ssa();
        let bb_arg0 = self.next_ssa();
        let bb_arg1 = self.next_ssa();
        let combined = self.next_ssa();

        let elem_str = self.type_to_mlir(elem_ty);
        let src_ty_str = self.type_to_mlir(operand_ty);
        let dst_ty_str = self.type_to_mlir(&result_ty);

        // Use generic syntax for tt.reduce
        let mlir_str = format!(
            "{res} = \"tt.reduce\"({op}) <{{axis = {axis} : i32}}> ({{\n\
             ^bb0({a0}: {elem}, {a1}: {elem}):\n\
               {comb} = {combine} {a0}, {a1} : {elem}\n\
               tt.reduce.return {comb} : {elem}\n\
             }}) : ({src}) -> {dst}",
            res = res,
            op = operand_ssa,
            axis = axis,
            a0 = bb_arg0,
            a1 = bb_arg1,
            elem = elem_str,
            comb = combined,
            combine = combine_op,
            src = src_ty_str,
            dst = dst_ty_str,
        );

        self.push_raw_line(&mlir_str);
        (res, result_ty)
    }

    // ── Binary operations with type coercion ────────────────────────────

    fn emit_binary_op(&mut self, op: &Op, lhs_expr: &Expr, rhs_expr: &Expr) -> (String, Type) {
        let (mut lhs_ssa, mut lhs_ty) = self.emit_expr(lhs_expr);
        let (mut rhs_ssa, mut rhs_ty) = self.emit_expr(rhs_expr);

        // Pointer arithmetic: ptr + offset
        if let Type::Ptr(inner, space) = &lhs_ty {
            if matches!(op, Op::Add) {
                match &rhs_ty {
                    Type::Tensor(shape, _) => {
                        // Scalar ptr + tensor offset → splat ptr to tensor of ptrs, then addptr
                        let ptr_tensor_ty = Type::Tensor(shape.clone(), Box::new(lhs_ty.clone()));
                        let splat_ssa = self.next_ssa();
                        let ptr_ty_str = self.type_to_mlir(&lhs_ty);
                        let ptr_tensor_ty_str = self.type_to_mlir(&ptr_tensor_ty);
                        self.push_line(&format!(
                            "{} = tt.splat {} : {} -> {}",
                            splat_ssa, lhs_ssa, ptr_ty_str, ptr_tensor_ty_str
                        ));
                        let ssa = self.next_ssa();
                        let rhs_ty_str = self.type_to_mlir(&rhs_ty);
                        self.push_line(&format!(
                            "{} = tt.addptr {}, {} : {}, {}",
                            ssa, splat_ssa, rhs_ssa, ptr_tensor_ty_str, rhs_ty_str
                        ));
                        return (ssa, ptr_tensor_ty);
                    }
                    _ => {
                        // Scalar ptr + scalar offset
                        let ssa = self.next_ssa();
                        let lhs_ty_str = self.type_to_mlir(&lhs_ty);
                        let rhs_ty_str = self.type_to_mlir(&rhs_ty);
                        self.push_line(&format!(
                            "{} = tt.addptr {}, {} : {}, {}",
                            ssa, lhs_ssa, rhs_ssa, lhs_ty_str, rhs_ty_str
                        ));
                        return (ssa, lhs_ty.clone());
                    }
                }
            }
        }

        // Tensor-of-pointers + tensor offset
        if let Type::Tensor(shape, inner_ptr) = &lhs_ty {
            if let Type::Ptr(_, _) = &**inner_ptr {
                if matches!(op, Op::Add) {
                    // Handle broadcasting for tensor-of-pointers + tensor offset.
                    // E.g., tensor<64x1x!tt.ptr<f32, 1>> + tensor<1x32xi32>
                    // must broadcast both to tensor<64x32x...> before addptr.
                    let mut lhs_addptr_ssa = lhs_ssa.clone();
                    let mut lhs_addptr_ty = lhs_ty.clone();
                    let mut rhs_addptr_ssa = rhs_ssa.clone();
                    let mut rhs_addptr_ty = rhs_ty.clone();

                    if let Type::Tensor(rhs_shape, _) = &rhs_ty {
                        if shape != rhs_shape {
                            if let Some(broadcast_shape) = Self::broadcast_shapes(shape, rhs_shape)
                            {
                                // Broadcast the pointer tensor
                                if shape != &broadcast_shape {
                                    let bcast_ptr_ty =
                                        Type::Tensor(broadcast_shape.clone(), inner_ptr.clone());
                                    let bcast_ssa = self.next_ssa();
                                    let from_str = self.type_to_mlir(&lhs_addptr_ty);
                                    let to_str = self.type_to_mlir(&bcast_ptr_ty);
                                    self.push_line(&format!(
                                        "{} = tt.broadcast {} : {} -> {}",
                                        bcast_ssa, lhs_addptr_ssa, from_str, to_str
                                    ));
                                    lhs_addptr_ssa = bcast_ssa;
                                    lhs_addptr_ty = bcast_ptr_ty;
                                }
                                // Broadcast the offset tensor
                                if rhs_shape != &broadcast_shape {
                                    let rhs_elem = Self::elem_type(&rhs_ty).clone();
                                    let bcast_offs_ty =
                                        Type::Tensor(broadcast_shape.clone(), Box::new(rhs_elem));
                                    let bcast_ssa = self.next_ssa();
                                    let from_str = self.type_to_mlir(&rhs_addptr_ty);
                                    let to_str = self.type_to_mlir(&bcast_offs_ty);
                                    self.push_line(&format!(
                                        "{} = tt.broadcast {} : {} -> {}",
                                        bcast_ssa, rhs_addptr_ssa, from_str, to_str
                                    ));
                                    rhs_addptr_ssa = bcast_ssa;
                                    rhs_addptr_ty = bcast_offs_ty;
                                }
                            }
                        }
                    } else if !matches!(&rhs_ty, Type::Tensor(_, _)) {
                        // Scalar offset + tensor ptrs: splat the offset
                        let splat_ty = Type::Tensor(shape.clone(), Box::new(rhs_ty.clone()));
                        let splat_ssa = self.next_ssa();
                        let rhs_ty_str = self.type_to_mlir(&rhs_ty);
                        let splat_ty_str = self.type_to_mlir(&splat_ty);
                        self.push_line(&format!(
                            "{} = tt.splat {} : {} -> {}",
                            splat_ssa, rhs_addptr_ssa, rhs_ty_str, splat_ty_str
                        ));
                        rhs_addptr_ssa = splat_ssa;
                        rhs_addptr_ty = splat_ty;
                    }

                    let ssa = self.next_ssa();
                    let lhs_ty_str = self.type_to_mlir(&lhs_addptr_ty);
                    let rhs_ty_str = self.type_to_mlir(&rhs_addptr_ty);
                    self.push_line(&format!(
                        "{} = tt.addptr {}, {} : {}, {}",
                        ssa, lhs_addptr_ssa, rhs_addptr_ssa, lhs_ty_str, rhs_ty_str
                    ));
                    return (ssa, lhs_addptr_ty);
                }
            }
        }

        // Type coercion: broadcast & splat
        // Determine what coercion is needed, then apply it.
        enum Coercion {
            BothTensor {
                sh_l: Vec<usize>,
                sh_r: Vec<usize>,
                elem_l: Box<Type>,
                elem_r: Box<Type>,
            },
            SplatRhs {
                shape: Vec<usize>,
            },
            SplatLhs {
                shape: Vec<usize>,
            },
            None,
        }

        let coercion = match (&lhs_ty, &rhs_ty) {
            (Type::Tensor(sh_l, elem_l), Type::Tensor(sh_r, elem_r)) => Coercion::BothTensor {
                sh_l: sh_l.clone(),
                sh_r: sh_r.clone(),
                elem_l: elem_l.clone(),
                elem_r: elem_r.clone(),
            },
            (Type::Tensor(sh, _), _) => Coercion::SplatRhs { shape: sh.clone() },
            (_, Type::Tensor(sh, _)) => Coercion::SplatLhs { shape: sh.clone() },
            _ => Coercion::None,
        };

        let mut ret_ty = lhs_ty.clone();
        match coercion {
            Coercion::BothTensor {
                sh_l,
                sh_r,
                elem_l,
                elem_r,
            } => {
                if sh_l != sh_r {
                    if let Some(broadcast_shape) = Self::broadcast_shapes(&sh_l, &sh_r) {
                        if sh_l != broadcast_shape {
                            let broadcast_ty =
                                Type::Tensor(broadcast_shape.clone(), elem_l.clone());
                            let bcast_ssa = self.next_ssa();
                            let from_str = self.type_to_mlir(&lhs_ty);
                            let to_str = self.type_to_mlir(&broadcast_ty);
                            self.push_line(&format!(
                                "{} = tt.broadcast {} : {} -> {}",
                                bcast_ssa, lhs_ssa, from_str, to_str
                            ));
                            lhs_ssa = bcast_ssa;
                            lhs_ty = broadcast_ty;
                        }
                        if sh_r != broadcast_shape {
                            let broadcast_ty =
                                Type::Tensor(broadcast_shape.clone(), elem_r.clone());
                            let bcast_ssa = self.next_ssa();
                            let from_str = self.type_to_mlir(&rhs_ty);
                            let to_str = self.type_to_mlir(&broadcast_ty);
                            self.push_line(&format!(
                                "{} = tt.broadcast {} : {} -> {}",
                                bcast_ssa, rhs_ssa, from_str, to_str
                            ));
                            rhs_ssa = bcast_ssa;
                            rhs_ty = broadcast_ty;
                        }
                        ret_ty = Type::Tensor(broadcast_shape, elem_l);
                    }
                }
            }
            Coercion::SplatRhs { shape } => {
                let splat_ty = Type::Tensor(shape, Box::new(rhs_ty.clone()));
                let splat_ssa = self.next_ssa();
                let rhs_ty_str = self.type_to_mlir(&rhs_ty);
                let splat_ty_str = self.type_to_mlir(&splat_ty);
                self.push_line(&format!(
                    "{} = tt.splat {} : {} -> {}",
                    splat_ssa, rhs_ssa, rhs_ty_str, splat_ty_str
                ));
                rhs_ssa = splat_ssa;
                rhs_ty = splat_ty;
                ret_ty = lhs_ty.clone();
            }
            Coercion::SplatLhs { shape } => {
                let splat_ty = Type::Tensor(shape, Box::new(lhs_ty.clone()));
                let splat_ssa = self.next_ssa();
                let lhs_ty_str = self.type_to_mlir(&lhs_ty);
                let splat_ty_str = self.type_to_mlir(&splat_ty);
                self.push_line(&format!(
                    "{} = tt.splat {} : {} -> {}",
                    splat_ssa, lhs_ssa, lhs_ty_str, splat_ty_str
                ));
                lhs_ssa = splat_ssa;
                lhs_ty = splat_ty;
                ret_ty = rhs_ty.clone();
            }
            Coercion::None => {}
        }

        if Self::is_fp8_type(&lhs_ty) || Self::is_fp8_type(&rhs_ty) {
            panic!(
                "FP8 binary operation `{}` is not supported yet in Rust DSL MLIR generation.\n\
                 FP8 types are currently storage and cast types only; cast FP8 inputs to f32 \
                 or f16 before arithmetic/comparison and cast the result back to FP8 for storage.",
                Self::op_symbol(op)
            );
        }

        let ty_str = self.type_to_mlir(&ret_ty);
        let is_int = matches!(Self::elem_type(&ret_ty), Type::I32 | Type::I64 | Type::I1);

        let ssa = self.next_ssa();

        // Helper closure for comparison result type
        let cmp_result = |ret_ty: Type| -> Type {
            match ret_ty {
                Type::Tensor(sh, _) => Type::Tensor(sh, Box::new(Type::I1)),
                _ => Type::I1,
            }
        };

        match op {
            Op::Add => {
                let op_str = if is_int { "addi" } else { "addf" };
                self.push_line(&format!(
                    "{} = arith.{} {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::Sub => {
                let op_str = if is_int { "subi" } else { "subf" };
                self.push_line(&format!(
                    "{} = arith.{} {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::Mul => {
                let op_str = if is_int { "muli" } else { "mulf" };
                self.push_line(&format!(
                    "{} = arith.{} {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::Div => {
                let op_str = if is_int { "divsi" } else { "divf" };
                self.push_line(&format!(
                    "{} = arith.{} {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::Rem => {
                let op_str = if is_int { "remsi" } else { "remf" };
                self.push_line(&format!(
                    "{} = arith.{} {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::BitAnd => {
                self.push_line(&format!(
                    "{} = arith.andi {}, {} : {}",
                    ssa, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::BitOr => {
                self.push_line(&format!(
                    "{} = arith.ori {}, {} : {}",
                    ssa, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::BitXor => {
                self.push_line(&format!(
                    "{} = arith.xori {}, {} : {}",
                    ssa, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::Shl => {
                self.push_line(&format!(
                    "{} = arith.shli {}, {} : {}",
                    ssa, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::Shr => {
                self.push_line(&format!(
                    "{} = arith.shrsi {}, {} : {}",
                    ssa, lhs_ssa, rhs_ssa, ty_str
                ));
            }
            Op::Lt => {
                let op_str = if is_int { "cmpi slt" } else { "cmpf olt" };
                self.push_line(&format!(
                    "{} = arith.{}, {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
                return (ssa, cmp_result(ret_ty));
            }
            Op::Lte => {
                let op_str = if is_int { "cmpi sle" } else { "cmpf ole" };
                self.push_line(&format!(
                    "{} = arith.{}, {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
                return (ssa, cmp_result(ret_ty));
            }
            Op::Gt => {
                let op_str = if is_int { "cmpi sgt" } else { "cmpf ogt" };
                self.push_line(&format!(
                    "{} = arith.{}, {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
                return (ssa, cmp_result(ret_ty));
            }
            Op::Gte => {
                let op_str = if is_int { "cmpi sge" } else { "cmpf oge" };
                self.push_line(&format!(
                    "{} = arith.{}, {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
                return (ssa, cmp_result(ret_ty));
            }
            Op::Eq => {
                let op_str = if is_int { "cmpi eq" } else { "cmpf oeq" };
                self.push_line(&format!(
                    "{} = arith.{}, {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
                return (ssa, cmp_result(ret_ty));
            }
            Op::Neq => {
                let op_str = if is_int { "cmpi ne" } else { "cmpf one" };
                self.push_line(&format!(
                    "{} = arith.{}, {}, {} : {}",
                    ssa, op_str, lhs_ssa, rhs_ssa, ty_str
                ));
                return (ssa, cmp_result(ret_ty));
            }
        }
        (ssa, ret_ty)
    }

    // ── Helpers ─────────────────────────────────────────────────────────

    fn next_ssa(&mut self) -> String {
        let v = self.ssa_counter;
        self.ssa_counter += 1;
        format!("%{}", v)
    }

    /// Push an indented line to the buffer.
    fn push_line(&mut self, text: &str) {
        self.buf.push_str(&self.indent);
        self.buf.push_str(text);
        self.buf.push('\n');
    }

    /// Emit a generated-MLIR comment that lets backend diagnostics point back
    /// to the Rust DSL statement that produced following operations.
    fn emit_source_location(&mut self, loc: &SourceLocation) {
        let file = loc.file.replace(['\r', '\n'], " ");
        self.push_line(&format!(
            "// triton-rs-source: {}:{}:{}",
            file, loc.line, loc.column
        ));
    }

    /// Push a raw (pre-indented) line to the buffer. Used for multi-line constructs.
    fn push_raw_line(&mut self, text: &str) {
        // Indent each line of the text
        for line in text.lines() {
            self.buf.push_str(&self.indent);
            self.buf.push_str(line);
            self.buf.push('\n');
        }
    }

    /// Emit a scalar constant and return its SSA value.
    fn emit_scalar_constant(&mut self, ty: &Type, literal: &str) -> String {
        let ssa = self.next_ssa();
        self.push_line(&format!(
            "{} = arith.constant {} : {}",
            ssa,
            literal,
            self.type_to_mlir(ty)
        ));
        ssa
    }

    /// Splat a scalar SSA to match a tensor type, or pass it through for scalars.
    fn emit_splat_like(&mut self, scalar_ssa: &str, scalar_ty: &Type, like_ty: &Type) -> String {
        match like_ty {
            Type::Tensor(shape, _) => {
                let splat_ty = Type::Tensor(shape.clone(), Box::new(scalar_ty.clone()));
                let splat_ssa = self.next_ssa();
                self.push_line(&format!(
                    "{} = tt.splat {} : {} -> {}",
                    splat_ssa,
                    scalar_ssa,
                    self.type_to_mlir(scalar_ty),
                    self.type_to_mlir(&splat_ty)
                ));
                splat_ssa
            }
            _ => scalar_ssa.to_string(),
        }
    }

    /// Emit a scalar/tensor constant matching the shape and element kind of `like_ty`.
    fn emit_constant_like(
        &mut self,
        like_ty: &Type,
        float_literal: &str,
        int_literal: &str,
    ) -> String {
        let elem_ty = Self::elem_type(like_ty).clone();
        let literal = if Self::is_float_type(&elem_ty) {
            float_literal
        } else {
            int_literal
        };
        let scalar_ssa = self.emit_scalar_constant(&elem_ty, literal);
        self.emit_splat_like(&scalar_ssa, &elem_ty, like_ty)
    }

    /// Emit a Triton bitcast between compatible scalar/tensor/pointer types.
    fn emit_bitcast(&mut self, value_ssa: &str, from_ty: &Type, to_ty: &Type) -> String {
        let ssa = self.next_ssa();
        self.push_line(&format!(
            "{} = tt.bitcast {} : {} -> {}",
            ssa,
            value_ssa,
            self.type_to_mlir(from_ty),
            self.type_to_mlir(to_ty)
        ));
        ssa
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compile_test_kernel(body: Vec<Statement>) -> String {
        MlirCompiler::new().compile(&KernelAST {
            name: "test_kernel".into(),
            constexprs: vec![],
            args: vec![],
            body,
            dependencies: vec![],
        })
    }

    fn compile_dot_input_precision(code: i64) -> String {
        MlirCompiler::new().compile(&KernelAST {
            name: "dot_precision_test".into(),
            constexprs: vec![],
            args: vec![
                Arg {
                    name: "a".into(),
                    ty: Type::Tensor(vec![16, 16], Box::new(Type::F32)),
                },
                Arg {
                    name: "b".into(),
                    ty: Type::Tensor(vec![16, 16], Box::new(Type::F32)),
                },
                Arg {
                    name: "c".into(),
                    ty: Type::Tensor(vec![16, 16], Box::new(Type::F32)),
                },
            ],
            body: vec![Statement::Let(
                "out".into(),
                Expr::Call(
                    "triton::dot_with_input_precision".into(),
                    vec![
                        Expr::Var("a".into()),
                        Expr::Var("b".into()),
                        Expr::Var("c".into()),
                        Expr::Int(code),
                    ],
                ),
                None,
            )],
            dependencies: vec![],
        })
    }

    fn compile_cast_to(target_code: i64, input_ty: Type) -> String {
        MlirCompiler::new().compile(&KernelAST {
            name: "cast_test".into(),
            constexprs: vec![],
            args: vec![Arg {
                name: "x".into(),
                ty: Type::Tensor(vec![16], Box::new(input_ty)),
            }],
            body: vec![Statement::Let(
                "out".into(),
                Expr::MethodCall(
                    Box::new(Expr::Var("x".into())),
                    "cast".into(),
                    vec![Expr::Int(target_code)],
                ),
                None,
            )],
            dependencies: vec![],
        })
    }

    #[test]
    fn test_mlir_compiler() {
        let ast = KernelAST {
            name: "test_kernel".into(),
            constexprs: vec![],
            args: vec![Arg {
                name: "x".into(),
                ty: Type::I32,
            }],
            body: vec![Statement::Let(
                "y".into(),
                Expr::BinaryOp(
                    Op::Add,
                    Box::new(Expr::Var("x".into())),
                    Box::new(Expr::Int(1)),
                ),
                None,
            )],
            dependencies: vec![],
        };

        let compiler = MlirCompiler::new();
        let mlir = compiler.compile(&ast);

        println!("{}", mlir);
        assert!(mlir.contains("module {"));
        assert!(mlir.contains("tt.func public @test_kernel(%arg0: i32) {"));
        assert!(mlir.contains("arith.constant 1 : i32"));
        assert!(mlir.contains("arith.addi %arg0, %0 : i32"));
        assert!(mlir.contains("tt.return"));
    }

    #[test]
    fn emits_rust_source_location_comments() {
        let mlir = compile_test_kernel(vec![Statement::WithSourceLocation(
            Box::new(Statement::Let("x".into(), Expr::Int(1), None)),
            SourceLocation {
                file: "src/kernel.rs".into(),
                line: 12,
                column: 9,
            },
        )]);

        assert!(mlir.contains("// triton-rs-source: src/kernel.rs:12:9"));
        assert!(mlir.contains("arith.constant 1 : i32"));
    }

    #[test]
    fn unsupported_triton_intrinsic_panics_with_supported_list() {
        let result = std::panic::catch_unwind(|| {
            compile_test_kernel(vec![Statement::Let(
                "out".into(),
                Expr::Call("triton::not_real".into(), vec![]),
                None,
            )])
        });

        let panic_payload = result.expect_err("unsupported intrinsic should panic");
        let message = panic_payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic_payload.downcast_ref::<&str>().copied())
            .expect("panic payload should be string-like");

        assert!(
            message.contains("unsupported Triton intrinsic `triton::not_real`"),
            "missing unsupported intrinsic name in panic:\n{}",
            message
        );
        assert!(
            message.contains("supported intrinsics include:"),
            "missing supported intrinsic list in panic:\n{}",
            message
        );
        assert!(
            message.contains("triton::load") && message.contains("triton::debug_barrier"),
            "supported intrinsic list is unexpectedly incomplete:\n{}",
            message
        );
    }

    #[test]
    fn unsupported_tensor_method_panics_with_supported_list() {
        let result = std::panic::catch_unwind(|| {
            MlirCompiler::new().compile(&KernelAST {
                name: "bad_method_test".into(),
                constexprs: vec![],
                args: vec![Arg {
                    name: "x".into(),
                    ty: Type::Tensor(vec![16], Box::new(Type::F32)),
                }],
                body: vec![Statement::Let(
                    "out".into(),
                    Expr::MethodCall(Box::new(Expr::Var("x".into())), "not_real".into(), vec![]),
                    None,
                )],
                dependencies: vec![],
            })
        });

        let panic_payload = result.expect_err("unsupported tensor method should panic");
        let message = panic_payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic_payload.downcast_ref::<&str>().copied())
            .expect("panic payload should be string-like");

        assert!(
            message.contains("unsupported tensor method `.not_real()`"),
            "missing unsupported method name in panic:\n{}",
            message
        );
        assert!(
            message.contains("supported tensor methods include:"),
            "missing supported method list in panic:\n{}",
            message
        );
        assert!(
            message.contains("reshape_to_2d") && message.contains("permute_3d"),
            "supported method list is unexpectedly incomplete:\n{}",
            message
        );
    }

    #[test]
    fn test_dot_input_precision_mlir_attrs() {
        for (code, attr) in [
            (0, "tf32"),
            (1, "tf32x3"),
            (2, "ieee"),
            (3, "bf16x3"),
            (4, "bf16x6"),
        ] {
            let mlir = compile_dot_input_precision(code);
            assert!(
                mlir.contains(&format!("inputPrecision = {}", attr)),
                "Expected inputPrecision = {} in MLIR:\n{}",
                attr,
                mlir
            );
        }
    }

    #[test]
    fn test_fp8_cast_target_codes_emit_fp_to_fp_with_rounding() {
        for (code, mlir_ty) in [
            (852, "f8E5M2"),
            (853, "f8E5M2FNUZ"),
            (843, "f8E4M3FN"),
            (844, "f8E4M3FNUZ"),
            (845, "f8E4M3B11FNUZ"),
        ] {
            let mlir = compile_cast_to(code, Type::F32);
            assert!(
                mlir.contains("tt.fp_to_fp") && mlir.contains("rounding = rtne"),
                "Expected f32 -> {} to use tt.fp_to_fp with RTNE rounding:\n{}",
                mlir_ty,
                mlir
            );
            assert!(
                !mlir.contains("arith.truncf"),
                "FP8 casts must not lower through arith.truncf:\n{}",
                mlir
            );
            assert!(
                mlir.contains(&format!("-> tensor<16x{}>", mlir_ty)),
                "Expected FP8 target type {} in MLIR:\n{}",
                mlir_ty,
                mlir
            );
        }
    }

    #[test]
    fn test_fp8_to_f32_cast_emits_fp_to_fp_without_rounding() {
        let mlir = compile_cast_to(32, Type::F8E4M3FN);
        assert!(
            mlir.contains("tt.fp_to_fp"),
            "Expected FP8 -> f32 to use tt.fp_to_fp:\n{}",
            mlir
        );
        assert!(
            !mlir.contains("rounding ="),
            "FP8 upcasts should not request an FP downcast rounding mode:\n{}",
            mlir
        );
        assert!(
            !mlir.contains("arith.extf"),
            "FP8 casts must not lower through arith.extf:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tensor<16xf8E4M3FN> -> tensor<16xf32>"),
            "Expected FP8 source and f32 target in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    fn test_fp8_binary_arithmetic_panics_with_cast_guidance() {
        let result = std::panic::catch_unwind(|| {
            MlirCompiler::new().compile(&KernelAST {
                name: "fp8_arithmetic_test".into(),
                constexprs: vec![],
                args: vec![
                    Arg {
                        name: "a".into(),
                        ty: Type::Tensor(vec![16], Box::new(Type::F8E4M3FN)),
                    },
                    Arg {
                        name: "b".into(),
                        ty: Type::Tensor(vec![16], Box::new(Type::F8E4M3FN)),
                    },
                ],
                body: vec![Statement::Let(
                    "out".into(),
                    Expr::BinaryOp(
                        Op::Add,
                        Box::new(Expr::Var("a".into())),
                        Box::new(Expr::Var("b".into())),
                    ),
                    None,
                )],
                dependencies: vec![],
            })
        });

        let panic_payload = result.expect_err("FP8 binary arithmetic should panic");
        let message = panic_payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic_payload.downcast_ref::<&str>().copied())
            .expect("panic payload should be string-like");

        assert!(
            message.contains("FP8 binary operation `+` is not supported yet"),
            "missing FP8 binary op diagnostic:\n{}",
            message
        );
        assert!(
            message.contains("cast FP8 inputs to f32 or f16"),
            "missing cast guidance:\n{}",
            message
        );
    }

    #[test]
    fn test_make_tensor_descriptor_and_descriptor_load_store_mlir() {
        let ast = KernelAST {
            name: "tensor_desc_test".into(),
            constexprs: vec![],
            args: vec![
                Arg {
                    name: "src".into(),
                    ty: Type::Ptr(Box::new(Type::F32), 1),
                },
                Arg {
                    name: "dst".into(),
                    ty: Type::Ptr(Box::new(Type::F32), 1),
                },
                Arg {
                    name: "m".into(),
                    ty: Type::I32,
                },
                Arg {
                    name: "n".into(),
                    ty: Type::I32,
                },
                Arg {
                    name: "stride_m".into(),
                    ty: Type::I64,
                },
                Arg {
                    name: "stride_n".into(),
                    ty: Type::I64,
                },
            ],
            body: vec![
                Statement::Let(
                    "in_desc".into(),
                    Expr::Call(
                        "triton::make_tensor_descriptor".into(),
                        vec![
                            Expr::Var("src".into()),
                            Expr::Call(
                                "__array".into(),
                                vec![Expr::Var("m".into()), Expr::Var("n".into())],
                            ),
                            Expr::Call(
                                "__array".into(),
                                vec![Expr::Var("stride_m".into()), Expr::Var("stride_n".into())],
                            ),
                            Expr::Call("__array".into(), vec![Expr::Int(16), Expr::Int(32)]),
                        ],
                    ),
                    None,
                ),
                Statement::Let(
                    "tile".into(),
                    Expr::Call(
                        "triton::descriptor_load".into(),
                        vec![
                            Expr::Var("in_desc".into()),
                            Expr::Call("__array".into(), vec![Expr::Int(0), Expr::Int(0)]),
                        ],
                    ),
                    None,
                ),
                Statement::Let(
                    "out_desc".into(),
                    Expr::Call(
                        "triton::make_tensor_descriptor".into(),
                        vec![
                            Expr::Var("dst".into()),
                            Expr::Call(
                                "__array".into(),
                                vec![Expr::Var("m".into()), Expr::Var("n".into())],
                            ),
                            Expr::Call(
                                "__array".into(),
                                vec![Expr::Var("stride_m".into()), Expr::Var("stride_n".into())],
                            ),
                            Expr::Call("__array".into(), vec![Expr::Int(16), Expr::Int(32)]),
                        ],
                    ),
                    None,
                ),
                Statement::Expr(Expr::Call(
                    "triton::descriptor_store".into(),
                    vec![
                        Expr::Var("out_desc".into()),
                        Expr::Call("__array".into(), vec![Expr::Int(0), Expr::Int(0)]),
                        Expr::Var("tile".into()),
                    ],
                )),
            ],
            dependencies: vec![],
        };

        let mlir = MlirCompiler::new().compile(&ast);
        assert!(
            mlir.contains("tt.make_tensor_descriptor %arg0, [%arg2, %arg3], [%arg4, %arg5]"),
            "Expected input tensor descriptor construction in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains(": !tt.ptr<f32, 1>, !tt.tensordesc<tensor<16x32xf32>>"),
            "Expected descriptor type in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tt.descriptor_load") && mlir.contains("-> tensor<16x32xf32>"),
            "Expected descriptor load in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tt.descriptor_store") && mlir.contains(", tensor<16x32xf32>"),
            "Expected descriptor store in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    fn test_expand_dims() {
        let ty = Type::Tensor(vec![64], Box::new(Type::I32));
        assert_eq!(
            MlirCompiler::expand_dims_type(&ty, 1),
            Type::Tensor(vec![64, 1], Box::new(Type::I32))
        );
        assert_eq!(
            MlirCompiler::expand_dims_type(&ty, 0),
            Type::Tensor(vec![1, 64], Box::new(Type::I32))
        );
    }

    #[test]
    fn test_broadcast_shapes() {
        assert_eq!(
            MlirCompiler::broadcast_shapes(&[64, 1], &[1, 32]),
            Some(vec![64, 32])
        );
        assert_eq!(
            MlirCompiler::broadcast_shapes(&[64, 32], &[64, 32]),
            Some(vec![64, 32])
        );
        assert_eq!(MlirCompiler::broadcast_shapes(&[64], &[64]), Some(vec![64]));
    }

    #[test]
    fn test_reduce_type() {
        let ty = Type::Tensor(vec![64, 32], Box::new(Type::F32));
        assert_eq!(
            MlirCompiler::reduce_type(&ty, 1),
            Type::Tensor(vec![64], Box::new(Type::F32))
        );
        assert_eq!(
            MlirCompiler::reduce_type(&ty, 0),
            Type::Tensor(vec![32], Box::new(Type::F32))
        );
    }

    // ── resolve_const_int tests ─────────────────────────────────────

    #[test]
    fn test_resolve_const_int_literal() {
        assert_eq!(MlirCompiler::resolve_const_int(&Expr::Int(42)), Some(42));
        assert_eq!(MlirCompiler::resolve_const_int(&Expr::Int(0)), Some(0));
        assert_eq!(MlirCompiler::resolve_const_int(&Expr::Int(-1)), Some(-1));
    }

    #[test]
    fn test_resolve_const_int_bool() {
        assert_eq!(MlirCompiler::resolve_const_int(&Expr::Bool(true)), Some(1));
        assert_eq!(MlirCompiler::resolve_const_int(&Expr::Bool(false)), Some(0));
    }

    #[test]
    fn test_resolve_const_int_arithmetic() {
        // 64 * 2 = 128
        let expr = Expr::BinaryOp(Op::Mul, Box::new(Expr::Int(64)), Box::new(Expr::Int(2)));
        assert_eq!(MlirCompiler::resolve_const_int(&expr), Some(128));

        // 256 + 32 = 288
        let expr = Expr::BinaryOp(Op::Add, Box::new(Expr::Int(256)), Box::new(Expr::Int(32)));
        assert_eq!(MlirCompiler::resolve_const_int(&expr), Some(288));

        // 256 - 1 = 255
        let expr = Expr::BinaryOp(Op::Sub, Box::new(Expr::Int(256)), Box::new(Expr::Int(1)));
        assert_eq!(MlirCompiler::resolve_const_int(&expr), Some(255));
    }

    #[test]
    fn test_resolve_const_int_nested() {
        // (32 * 2) + 64 = 128
        let inner = Expr::BinaryOp(Op::Mul, Box::new(Expr::Int(32)), Box::new(Expr::Int(2)));
        let expr = Expr::BinaryOp(Op::Add, Box::new(inner), Box::new(Expr::Int(64)));
        assert_eq!(MlirCompiler::resolve_const_int(&expr), Some(128));
    }

    #[test]
    fn test_resolve_const_int_bitwise() {
        // 0xFF & 0x0F = 0x0F = 15
        let expr = Expr::BinaryOp(
            Op::BitAnd,
            Box::new(Expr::Int(0xFF)),
            Box::new(Expr::Int(0x0F)),
        );
        assert_eq!(MlirCompiler::resolve_const_int(&expr), Some(15));

        // 1 << 8 = 256
        let expr = Expr::BinaryOp(Op::Shl, Box::new(Expr::Int(1)), Box::new(Expr::Int(8)));
        assert_eq!(MlirCompiler::resolve_const_int(&expr), Some(256));
    }

    #[test]
    fn test_resolve_const_int_runtime_var_fails() {
        // A runtime variable should return None
        assert_eq!(
            MlirCompiler::resolve_const_int(&Expr::Var("n_elements".into())),
            None
        );

        // An arithmetic expression involving a runtime var should also fail
        let expr = Expr::BinaryOp(
            Op::Mul,
            Box::new(Expr::Var("n_elements".into())),
            Box::new(Expr::Int(2)),
        );
        assert_eq!(MlirCompiler::resolve_const_int(&expr), None);
    }

    #[test]
    fn test_program_id_axes_emit_xyz() {
        let mlir = compile_test_kernel(vec![
            Statement::Let(
                "pid_x".into(),
                Expr::Call("triton::program_id".into(), vec![Expr::Int(0)]),
                None,
            ),
            Statement::Let(
                "pid_y".into(),
                Expr::Call("triton::program_id".into(), vec![Expr::Int(1)]),
                None,
            ),
            Statement::Let(
                "pid_z".into(),
                Expr::Call("triton::program_id".into(), vec![Expr::Int(2)]),
                None,
            ),
        ]);

        assert!(
            mlir.contains("tt.get_program_id x : i32"),
            "Expected x-axis program id in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tt.get_program_id y : i32"),
            "Expected y-axis program id in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tt.get_program_id z : i32"),
            "Expected z-axis program id in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    #[should_panic(expected = "axis must be 0, 1, or 2")]
    fn test_program_id_rejects_invalid_axis() {
        let _mlir = compile_test_kernel(vec![Statement::Let(
            "pid".into(),
            Expr::Call("triton::program_id".into(), vec![Expr::Int(3)]),
            None,
        )]);
    }

    #[test]
    fn test_arange_with_const_arithmetic() {
        // arange(0, 64*2) should produce tensor<128xi32>
        let ast = KernelAST {
            name: "arange_arith_test".into(),
            constexprs: vec![],
            args: vec![],
            body: vec![Statement::Let(
                "offsets".into(),
                Expr::Call(
                    "triton::arange".into(),
                    vec![
                        Expr::Int(0),
                        Expr::BinaryOp(Op::Mul, Box::new(Expr::Int(64)), Box::new(Expr::Int(2))),
                    ],
                ),
                None,
            )],
            dependencies: vec![],
        };

        let compiler = MlirCompiler::new();
        let mlir = compiler.compile(&ast);
        assert!(
            mlir.contains("tensor<128xi32>"),
            "Expected tensor<128xi32> in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    #[should_panic(expected = "compile-time constant")]
    fn test_arange_with_runtime_var_panics() {
        // arange(0, n_elements) where n_elements is a runtime kernel arg should panic
        let ast = KernelAST {
            name: "arange_rt_test".into(),
            constexprs: vec![],
            args: vec![Arg {
                name: "n_elements".into(),
                ty: Type::I32,
            }],
            body: vec![Statement::Let(
                "offsets".into(),
                Expr::Call(
                    "triton::arange".into(),
                    vec![Expr::Int(0), Expr::Var("n_elements".into())],
                ),
                None,
            )],
            dependencies: vec![],
        };

        let compiler = MlirCompiler::new();
        compiler.compile(&ast); // should panic
    }

    #[test]
    #[should_panic(expected = "compile-time constant")]
    fn test_zeros_with_runtime_var_panics() {
        // zeros(n, n) where n is a runtime kernel arg should panic
        let ast = KernelAST {
            name: "zeros_rt_test".into(),
            constexprs: vec![],
            args: vec![Arg {
                name: "n".into(),
                ty: Type::I32,
            }],
            body: vec![Statement::Let(
                "z".into(),
                Expr::Call(
                    "triton::zeros".into(),
                    vec![Expr::Var("n".into()), Expr::Var("n".into())],
                ),
                None,
            )],
            dependencies: vec![],
        };

        let compiler = MlirCompiler::new();
        compiler.compile(&ast); // should panic
    }

    // ── reshape / permute type helper tests ──────────────────────────

    #[test]
    fn test_reshape_type() {
        // 2D → 1D: tensor<16x16xf32> → tensor<256xf32>
        let ty = Type::Tensor(vec![16, 16], Box::new(Type::F32));
        assert_eq!(
            MlirCompiler::reshape_type(&ty, &[256]),
            Type::Tensor(vec![256], Box::new(Type::F32))
        );

        // 1D → 2D: tensor<256xf32> → tensor<16x16xf32>
        let ty = Type::Tensor(vec![256], Box::new(Type::F32));
        assert_eq!(
            MlirCompiler::reshape_type(&ty, &[16, 16]),
            Type::Tensor(vec![16, 16], Box::new(Type::F32))
        );

        // 2D → 3D: tensor<64x32xf32> → tensor<4x16x32xf32>
        let ty = Type::Tensor(vec![64, 32], Box::new(Type::F32));
        assert_eq!(
            MlirCompiler::reshape_type(&ty, &[4, 16, 32]),
            Type::Tensor(vec![4, 16, 32], Box::new(Type::F32))
        );
    }

    #[test]
    #[should_panic(expected = "element count mismatch")]
    fn test_reshape_type_mismatch_panics() {
        // tensor<16x16xf32> (256 elems) → [8, 8] (64 elems) — should panic
        let ty = Type::Tensor(vec![16, 16], Box::new(Type::F32));
        MlirCompiler::reshape_type(&ty, &[8, 8]);
    }

    #[test]
    #[should_panic(expected = "non-tensor type")]
    fn test_reshape_on_scalar_panics() {
        MlirCompiler::reshape_type(&Type::F32, &[1]);
    }

    #[test]
    fn test_permute_type() {
        // 2D transpose: tensor<64x32xf32> with [1, 0] → tensor<32x64xf32>
        let ty = Type::Tensor(vec![64, 32], Box::new(Type::F32));
        assert_eq!(
            MlirCompiler::permute_type(&ty, &[1, 0]),
            Type::Tensor(vec![32, 64], Box::new(Type::F32))
        );

        // 3D permute: tensor<4x16x32xf32> with [2, 0, 1] → tensor<32x4x16xf32>
        let ty = Type::Tensor(vec![4, 16, 32], Box::new(Type::F32));
        assert_eq!(
            MlirCompiler::permute_type(&ty, &[2, 0, 1]),
            Type::Tensor(vec![32, 4, 16], Box::new(Type::F32))
        );

        // Identity permute: [0, 1] → same shape
        let ty = Type::Tensor(vec![64, 32], Box::new(Type::F32));
        assert_eq!(
            MlirCompiler::permute_type(&ty, &[0, 1]),
            Type::Tensor(vec![64, 32], Box::new(Type::F32))
        );
    }

    #[test]
    #[should_panic(expected = "invalid permutation")]
    fn test_permute_type_invalid_panics() {
        // Duplicate index [1, 1] — should panic
        let ty = Type::Tensor(vec![64, 32], Box::new(Type::F32));
        MlirCompiler::permute_type(&ty, &[1, 1]);
    }

    #[test]
    #[should_panic(expected = "permutation length")]
    fn test_permute_type_wrong_length_panics() {
        // 2D tensor with 3-element permutation — should panic
        let ty = Type::Tensor(vec![64, 32], Box::new(Type::F32));
        MlirCompiler::permute_type(&ty, &[2, 0, 1]);
    }

    #[test]
    #[should_panic(expected = "non-tensor type")]
    fn test_permute_on_scalar_panics() {
        MlirCompiler::permute_type(&Type::I32, &[0]);
    }

    // ── reshape / permute MLIR emission tests ───────────────────────

    #[test]
    fn test_reshape_mlir_emission() {
        // arange(0, 256) → tensor<256xi32>, then .reshape_to_2d(16, 16) → tensor<16x16xi32>
        let ast = KernelAST {
            name: "reshape_test".into(),
            constexprs: vec![],
            args: vec![],
            body: vec![
                Statement::Let(
                    "flat".into(),
                    Expr::Call("triton::arange".into(), vec![Expr::Int(0), Expr::Int(256)]),
                    None,
                ),
                Statement::Let(
                    "matrix".into(),
                    Expr::MethodCall(
                        Box::new(Expr::Var("flat".into())),
                        "reshape_to_2d".into(),
                        vec![Expr::Int(16), Expr::Int(16)],
                    ),
                    None,
                ),
            ],
            dependencies: vec![],
        };

        let compiler = MlirCompiler::new();
        let mlir = compiler.compile(&ast);
        assert!(
            mlir.contains("tt.reshape"),
            "Expected tt.reshape in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tensor<256xi32>"),
            "Expected tensor<256xi32> in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tensor<16x16xi32>"),
            "Expected tensor<16x16xi32> in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    fn test_permute_mlir_emission() {
        // zeros(64, 32) → tensor<64x32xf32>, then .permute_2d(1, 0) → tensor<32x64xf32>
        let ast = KernelAST {
            name: "permute_test".into(),
            constexprs: vec![],
            args: vec![],
            body: vec![
                Statement::Let(
                    "matrix".into(),
                    Expr::Call("triton::zeros".into(), vec![Expr::Int(64), Expr::Int(32)]),
                    None,
                ),
                Statement::Let(
                    "transposed".into(),
                    Expr::MethodCall(
                        Box::new(Expr::Var("matrix".into())),
                        "permute_2d".into(),
                        vec![Expr::Int(1), Expr::Int(0)],
                    ),
                    None,
                ),
            ],
            dependencies: vec![],
        };

        let compiler = MlirCompiler::new();
        let mlir = compiler.compile(&ast);
        assert!(
            mlir.contains("tt.trans"),
            "Expected tt.trans in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("order = array<i32: 1, 0>"),
            "Expected order attribute in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tensor<64x32xf32>"),
            "Expected tensor<64x32xf32> in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tensor<32x64xf32>"),
            "Expected tensor<32x64xf32> in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    fn test_reshape_then_permute() {
        // FlashAttention building block:
        // 1. arange(0, 256) → tensor<256xi32>
        // 2. reshape_to_2d(16, 16) → tensor<16x16xi32>
        // 3. permute_2d(1, 0) → tensor<16x16xi32> (transposed)
        let ast = KernelAST {
            name: "reshape_permute_test".into(),
            constexprs: vec![],
            args: vec![],
            body: vec![
                Statement::Let(
                    "flat".into(),
                    Expr::Call("triton::arange".into(), vec![Expr::Int(0), Expr::Int(256)]),
                    None,
                ),
                Statement::Let(
                    "matrix".into(),
                    Expr::MethodCall(
                        Box::new(Expr::Var("flat".into())),
                        "reshape_to_2d".into(),
                        vec![Expr::Int(16), Expr::Int(16)],
                    ),
                    None,
                ),
                Statement::Let(
                    "transposed".into(),
                    Expr::MethodCall(
                        Box::new(Expr::Var("matrix".into())),
                        "permute_2d".into(),
                        vec![Expr::Int(1), Expr::Int(0)],
                    ),
                    None,
                ),
            ],
            dependencies: vec![],
        };

        let compiler = MlirCompiler::new();
        let mlir = compiler.compile(&ast);
        // Should contain both reshape and permute ops
        assert!(
            mlir.contains("tt.reshape"),
            "Expected tt.reshape in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tt.trans"),
            "Expected tt.trans in MLIR:\n{}",
            mlir
        );
        // Input shapes should flow correctly through the pipeline
        assert!(
            mlir.contains("tensor<256xi32>"),
            "Expected tensor<256xi32>:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tensor<16x16xi32>"),
            "Expected tensor<16x16xi32>:\n{}",
            mlir
        );
    }

    #[test]
    #[should_panic(expected = "element count mismatch")]
    fn test_reshape_invalid_dims_panics() {
        // arange(0, 256) → 256 elements, reshape to [10, 10] → 100 elements — should fail
        let ast = KernelAST {
            name: "reshape_fail_test".into(),
            constexprs: vec![],
            args: vec![],
            body: vec![
                Statement::Let(
                    "flat".into(),
                    Expr::Call("triton::arange".into(), vec![Expr::Int(0), Expr::Int(256)]),
                    None,
                ),
                Statement::Let(
                    "bad".into(),
                    Expr::MethodCall(
                        Box::new(Expr::Var("flat".into())),
                        "reshape_to_2d".into(),
                        vec![Expr::Int(10), Expr::Int(10)],
                    ),
                    None,
                ),
            ],
            dependencies: vec![],
        };

        let compiler = MlirCompiler::new();
        compiler.compile(&ast); // should panic
    }

    #[test]
    #[should_panic(expected = "compile-time constant")]
    fn test_reshape_runtime_dim_panics() {
        // reshape with a runtime variable dimension — should panic
        let ast = KernelAST {
            name: "reshape_rt_test".into(),
            constexprs: vec![],
            args: vec![Arg {
                name: "n".into(),
                ty: Type::I32,
            }],
            body: vec![
                Statement::Let(
                    "flat".into(),
                    Expr::Call("triton::arange".into(), vec![Expr::Int(0), Expr::Int(256)]),
                    None,
                ),
                Statement::Let(
                    "bad".into(),
                    Expr::MethodCall(
                        Box::new(Expr::Var("flat".into())),
                        "reshape_to_2d".into(),
                        vec![Expr::Var("n".into()), Expr::Int(16)],
                    ),
                    None,
                ),
            ],
            dependencies: vec![],
        };

        let compiler = MlirCompiler::new();
        compiler.compile(&ast); // should panic
    }

    #[test]
    fn test_minimum_mlir_emission() {
        let mlir = compile_test_kernel(vec![
            Statement::Let(
                "a".into(),
                Expr::Call("triton::zeros".into(), vec![Expr::Int(256)]),
                None,
            ),
            Statement::Let(
                "b".into(),
                Expr::Call("triton::zeros".into(), vec![Expr::Int(256)]),
                None,
            ),
            Statement::Let(
                "out".into(),
                Expr::Call(
                    "triton::minimum".into(),
                    vec![Expr::Var("a".into()), Expr::Var("b".into())],
                ),
                None,
            ),
        ]);

        assert!(
            mlir.contains("arith.minimumf"),
            "Expected arith.minimumf in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    fn test_abs_mlir_emission() {
        let mlir = compile_test_kernel(vec![
            Statement::Let(
                "x".into(),
                Expr::Call("triton::zeros".into(), vec![Expr::Int(256)]),
                None,
            ),
            Statement::Let(
                "out".into(),
                Expr::Call("triton::abs".into(), vec![Expr::Var("x".into())]),
                None,
            ),
        ]);

        assert!(
            mlir.contains("arith.mulf"),
            "Expected mul-based negation in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("arith.maximumf"),
            "Expected max-based abs in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    fn test_sigmoid_mlir_emission_avoids_negf() {
        let mlir = compile_test_kernel(vec![
            Statement::Let(
                "x".into(),
                Expr::Call("triton::zeros".into(), vec![Expr::Int(256)]),
                None,
            ),
            Statement::Let(
                "out".into(),
                Expr::Call("triton::sigmoid".into(), vec![Expr::Var("x".into())]),
                None,
            ),
        ]);

        assert!(
            !mlir.contains("arith.negf"),
            "Sigmoid should avoid arith.negf:\n{}",
            mlir
        );
        assert!(
            mlir.contains("math.exp"),
            "Expected math.exp in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("arith.divf"),
            "Expected arith.divf in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    fn test_tanh_mlir_emission_avoids_math_tanh() {
        let mlir = compile_test_kernel(vec![
            Statement::Let(
                "x".into(),
                Expr::Call("triton::zeros".into(), vec![Expr::Int(256)]),
                None,
            ),
            Statement::Let(
                "out".into(),
                Expr::Call("triton::tanh".into(), vec![Expr::Var("x".into())]),
                None,
            ),
        ]);

        assert!(
            !mlir.contains("math.tanh"),
            "tanh should lower through legal elementwise ops:\n{}",
            mlir
        );
        assert!(
            mlir.contains("math.exp"),
            "Expected math.exp in MLIR:\n{}",
            mlir
        );
        assert!(
            mlir.contains("arith.subf"),
            "Expected final subtraction in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    fn test_floor_div_mlir_emission() {
        let mlir = compile_test_kernel(vec![
            Statement::Let(
                "a".into(),
                Expr::Call("triton::arange".into(), vec![Expr::Int(0), Expr::Int(256)]),
                None,
            ),
            Statement::Let(
                "b".into(),
                Expr::BinaryOp(
                    Op::Add,
                    Box::new(Expr::Call(
                        "triton::arange".into(),
                        vec![Expr::Int(0), Expr::Int(256)],
                    )),
                    Box::new(Expr::Int(1)),
                ),
                None,
            ),
            Statement::Let(
                "out".into(),
                Expr::Call(
                    "triton::floor_div".into(),
                    vec![Expr::Var("a".into()), Expr::Var("b".into())],
                ),
                None,
            ),
        ]);

        assert!(
            mlir.contains("arith.floordivsi"),
            "Expected arith.floordivsi in MLIR:\n{}",
            mlir
        );
    }

    #[test]
    fn test_atomic_rmw_mlir_emission_includes_semantics_and_scope() {
        let mlir = MlirCompiler::new().compile(&KernelAST {
            name: "atomic_test".into(),
            constexprs: vec![],
            args: vec![
                Arg {
                    name: "ptrs".into(),
                    ty: Type::Tensor(vec![256], Box::new(Type::Ptr(Box::new(Type::F32), 1))),
                },
                Arg {
                    name: "vals".into(),
                    ty: Type::Tensor(vec![256], Box::new(Type::F32)),
                },
                Arg {
                    name: "mask".into(),
                    ty: Type::Tensor(vec![256], Box::new(Type::I1)),
                },
            ],
            body: vec![Statement::Let(
                "old".into(),
                Expr::Call(
                    "triton::atomic_add".into(),
                    vec![
                        Expr::Var("ptrs".into()),
                        Expr::Var("vals".into()),
                        Expr::Var("mask".into()),
                    ],
                ),
                None,
            )],
            dependencies: vec![],
        });

        assert!(
            mlir.contains("tt.atomic_rmw fadd, acq_rel, gpu"),
            "Expected tt.atomic_rmw to include sem/scope defaults:\n{}",
            mlir
        );
    }

    #[test]
    fn test_atomic_max_float_mlir_emission_uses_bitcast_path() {
        let mlir = MlirCompiler::new().compile(&KernelAST {
            name: "atomic_max_test".into(),
            constexprs: vec![],
            args: vec![
                Arg {
                    name: "ptrs".into(),
                    ty: Type::Tensor(vec![256], Box::new(Type::Ptr(Box::new(Type::F32), 1))),
                },
                Arg {
                    name: "vals".into(),
                    ty: Type::Tensor(vec![256], Box::new(Type::F32)),
                },
                Arg {
                    name: "mask".into(),
                    ty: Type::Tensor(vec![256], Box::new(Type::I1)),
                },
            ],
            body: vec![Statement::Let(
                "old".into(),
                Expr::Call(
                    "triton::atomic_max".into(),
                    vec![
                        Expr::Var("ptrs".into()),
                        Expr::Var("vals".into()),
                        Expr::Var("mask".into()),
                    ],
                ),
                None,
            )],
            dependencies: vec![],
        });

        assert!(
            mlir.contains("tt.bitcast"),
            "Expected bitcasts in float atomic_max lowering:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tt.atomic_rmw max, acq_rel, gpu"),
            "Expected signed max atomic:\n{}",
            mlir
        );
        assert!(
            mlir.contains("tt.atomic_rmw umin, acq_rel, gpu"),
            "Expected unsigned min atomic:\n{}",
            mlir
        );
    }
}
