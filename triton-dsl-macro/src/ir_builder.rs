//! # ir_builder
//!
//! Structured MLIR generation layer for the Triton DSL.
//!
//! Instead of error-prone `format!` string concatenation, this module
//! models MLIR constructs as Rust structs with `Display` implementations
//! that emit correctly formatted, indented MLIR text.
//!
//! The [`IRBuilder`] orchestrates construction: it owns a [`SymbolTable`]
//! and an [`MlirModule`] being assembled, and exposes typed helper
//! methods (`build_addf`, `build_load`, `build_call`, …) that create
//! operations, register SSA results, and return the new result IDs.

use std::fmt;

use crate::types::{SymbolTable, TritonType};

// ═════════════════════════════════════════════════════════════════════
// MLIR IR Structs
// ═════════════════════════════════════════════════════════════════════

// ── MlirOperation ────────────────────────────────────────────────────

/// A single MLIR operation (SSA instruction).
///
/// Examples:
/// - `%3 = arith.addf %1, %2 : f32`
/// - `tt.store %ptr, %val, %mask : !tt.ptr<f32>`
/// - `tt.return`
#[derive(Debug, Clone)]
pub struct MlirOperation {
    /// SSA ids defined by this operation (empty for side-effect-only ops
    /// like `tt.store` or `tt.return`).
    pub result_ids: Vec<String>,
    /// Fully qualified operation name, e.g. `"arith.addf"`, `"tt.load"`.
    pub op_name: String,
    /// SSA operand references, e.g. `["%1", "%2"]`.
    pub operands: Vec<String>,
    /// Result types (one per result id). Also used as the trailing type
    /// annotation when there are no results but the op requires one
    /// (e.g. `tt.store %0, %1, %2 : !tt.ptr<f32>`).
    pub result_types: Vec<TritonType>,
    /// Free-form attribute string inserted between the operands and the
    /// `:` type clause. Leave empty when there are no attributes.
    ///
    /// Example: for `arith.cmpi slt, %0, %1 : i32` the attributes
    /// string is `"slt"`.
    pub attributes: String,
}

impl fmt::Display for MlirOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "    ")?; // 4-space indent inside a function body

        // ── Result ids (LHS of `=`) ──────────────────────────────────
        if !self.result_ids.is_empty() {
            let ids = self.result_ids.join(", ");
            write!(f, "{} = ", ids)?;
        }

        // ── Operation name ───────────────────────────────────────────
        write!(f, "{}", self.op_name)?;

        // ── Attributes (before operands for ops like cmpi) ───────────
        if !self.attributes.is_empty() {
            write!(f, " {}", self.attributes)?;
            if !self.operands.is_empty() {
                write!(f, ",")?;
            }
        }

        // ── Operands ─────────────────────────────────────────────────
        if !self.operands.is_empty() {
            let ops = self.operands.join(", ");
            write!(f, " {}", ops)?;
        }

        // ── Type annotation ──────────────────────────────────────────
        if !self.result_types.is_empty() {
            let types: Vec<String> = self.result_types.iter().map(|t| t.to_string()).collect();
            write!(f, " : {}", types.join(", "))?;
        }

        Ok(())
    }
}

// ── MlirRegionOp ─────────────────────────────────────────────────────

/// An MLIR operation that contains a nested body region (e.g. `scf.for`).
///
/// Rendered as:
/// ```text
///     %res = scf.for <header> {
///       <body ops>
///     }
/// ```
#[derive(Debug, Clone)]
pub struct MlirRegionOp {
    /// SSA ids defined by this operation (the loop results).
    pub result_ids: Vec<String>,
    /// Fully qualified operation name, e.g. `"scf.for"`.
    pub op_name: String,
    /// The header text after the op name (bounds, iter_args, type sig).
    pub header: String,
    /// The nested body block.
    pub body: MlirBlock,
}

impl fmt::Display for MlirRegionOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "    ")?;

        if !self.result_ids.is_empty() {
            let ids = self.result_ids.join(", ");
            write!(f, "{} = ", ids)?;
        }

        write!(f, "{}", self.op_name)?;

        if !self.header.is_empty() {
            write!(f, " {}", self.header)?;
        }

        writeln!(f, " {{")?;

        // Render body operations with extra indentation.
        self.body.fmt_indented(f, 2)?;

        write!(f, "    }}")?;
        Ok(())
    }
}

// ── MlirBlockEntry ───────────────────────────────────────────────────

/// An entry in an MLIR block — either a flat operation or a region op.
#[derive(Debug, Clone)]
pub enum MlirBlockEntry {
    /// A simple operation (no nested block).
    Op(MlirOperation),
    /// An operation with a nested region (e.g. `scf.for`).
    Region(MlirRegionOp),
}

impl fmt::Display for MlirBlockEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MlirBlockEntry::Op(op) => write!(f, "{}", op),
            MlirBlockEntry::Region(region) => write!(f, "{}", region),
        }
    }
}

// ── MlirBlock ────────────────────────────────────────────────────────

/// A basic block containing an argument list and a sequence of entries.
#[derive(Debug, Clone)]
pub struct MlirBlock {
    /// Block arguments (e.g. for `scf.for` induction variables).
    /// Each entry is `(ssa_id, type)`.
    pub arguments: Vec<(String, TritonType)>,
    /// The ordered sequence of entries in this block.
    pub entries: Vec<MlirBlockEntry>,
}

impl MlirBlock {
    /// Create an empty block with no arguments.
    pub fn new() -> Self {
        Self {
            arguments: Vec::new(),
            entries: Vec::new(),
        }
    }

    /// Append a flat operation to the end of this block.
    pub fn push_op(&mut self, op: MlirOperation) {
        self.entries.push(MlirBlockEntry::Op(op));
    }

    /// Append a region operation to the end of this block.
    pub fn push_region(&mut self, region: MlirRegionOp) {
        self.entries.push(MlirBlockEntry::Region(region));
    }

    /// Render the block with the given extra indent level.
    /// Each indent level is 4 spaces. The base indent for ops inside a
    /// function body is already 1 level (handled by `MlirOperation::Display`).
    fn fmt_indented(&self, f: &mut fmt::Formatter<'_>, extra_indent: usize) -> fmt::Result {
        let pad: String = "    ".repeat(extra_indent);
        for entry in &self.entries {
            // Render the entry to a string, then prefix each line.
            let text = entry.to_string();
            for line in text.lines() {
                writeln!(f, "{}{}", pad, line)?;
            }
        }
        Ok(())
    }
}

impl Default for MlirBlock {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for MlirBlock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for entry in &self.entries {
            writeln!(f, "{}", entry)?;
        }
        Ok(())
    }
}

// ── MlirFunc ─────────────────────────────────────────────────────────

/// An MLIR function definition (`tt.func` / `func.func`).
#[derive(Debug, Clone)]
pub struct MlirFunc {
    /// Function symbol name (without the leading `@`).
    pub name: String,
    /// Whether this function is `public` (kernel entry point) or
    /// `private` (device helper).
    pub is_public: bool,
    /// Function parameters: `(ssa_id, type)`.
    pub args: Vec<(String, TritonType)>,
    /// The body of the function.
    pub body: MlirBlock,
    /// Return type (`TritonType::Void` for procedures).
    pub ret_type: TritonType,
}

impl fmt::Display for MlirFunc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // ── Signature ────────────────────────────────────────────────
        let visibility = if self.is_public { "public " } else { "" };
        let params: Vec<String> = self
            .args
            .iter()
            .map(|(id, ty)| format!("{}: {}", id, ty))
            .collect();

        write!(
            f,
            "  tt.func {}@{}({})",
            visibility,
            self.name,
            params.join(", ")
        )?;

        // ── Return type annotation ───────────────────────────────────
        match &self.ret_type {
            TritonType::Void => {}
            ty => write!(f, " -> {}", ty)?,
        }

        writeln!(f, " {{")?;

        // ── Body operations ──────────────────────────────────────────
        write!(f, "{}", self.body)?;

        // ── Closing brace ────────────────────────────────────────────
        writeln!(f, "  }}")
    }
}

// ── MlirModule ───────────────────────────────────────────────────────

/// Top-level MLIR module wrapping one or more functions.
#[derive(Debug, Clone)]
pub struct MlirModule {
    /// The functions in this module.
    pub functions: Vec<MlirFunc>,
}

impl MlirModule {
    /// Create an empty module.
    pub fn new() -> Self {
        Self {
            functions: Vec::new(),
        }
    }

    /// Add a function to the module.
    pub fn push_func(&mut self, func: MlirFunc) {
        self.functions.push(func);
    }
}

impl Default for MlirModule {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for MlirModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "module {{")?;
        for func in &self.functions {
            write!(f, "{}", func)?;
        }
        writeln!(f, "}}")
    }
}

// ═════════════════════════════════════════════════════════════════════
// IRBuilder
// ═════════════════════════════════════════════════════════════════════

/// A builder that constructs an [`MlirModule`] via typed helper methods.
///
/// The builder owns a [`SymbolTable`] for SSA bookkeeping and appends
/// operations to the "current function / current block" as they are
/// built.
pub struct IRBuilder {
    /// Type-aware symbol table with a global SSA counter.
    pub symbols: SymbolTable,
    /// The module under construction.
    pub module: MlirModule,
    /// Index of the function currently being built (into `module.functions`).
    current_func: Option<usize>,
    /// Stack of in-progress blocks for nested regions.
    /// When building inside an `scf.for` body, we push a block here;
    /// `push_op` writes to the top of this stack instead of the
    /// function body.
    block_stack: Vec<MlirBlock>,
}

impl IRBuilder {
    /// Create a new builder with an empty module and a fresh symbol table.
    pub fn new() -> Self {
        Self {
            symbols: SymbolTable::new(),
            module: MlirModule::new(),
            current_func: None,
            block_stack: Vec::new(),
        }
    }

    // ── Function-level helpers ───────────────────────────────────────

    /// Start building a new function. Pushes an [`MlirFunc`] onto the
    /// module and sets it as the current target for subsequent
    /// `build_*` calls.
    ///
    /// Returns the index of the new function within `module.functions`.
    pub fn begin_function(
        &mut self,
        name: &str,
        args: Vec<(String, TritonType)>,
        ret_type: TritonType,
        is_public: bool,
    ) -> usize {
        // Register every argument in the symbol table.
        for (id, ty) in &args {
            // Extract a plain name from the SSA id for symbol lookup.
            // `%arg0` → `arg0`, but callers typically use the Rust
            // parameter name as the `id` during the parse phase and
            // then rename later.  We store the id as-is.
            self.symbols.insert_var(id, id.clone(), ty.clone());
        }

        let func = MlirFunc {
            name: name.to_string(),
            is_public,
            args,
            body: MlirBlock::new(),
            ret_type,
        };

        self.module.push_func(func);
        let idx = self.module.functions.len() - 1;
        self.current_func = Some(idx);
        idx
    }

    /// Finalize the current function by appending a `tt.return` (or
    /// `tt.return %val` for non-void functions).
    pub fn end_function(&mut self, return_val: Option<&str>) {
        let op = if let Some(val) = return_val {
            // Look up the type of the returned value.
            let ret_ty = self
                .symbols
                .lookup_var(val)
                .map(|v| v.ty.clone())
                .unwrap_or(TritonType::Void);
            MlirOperation {
                result_ids: vec![],
                op_name: "tt.return".to_string(),
                operands: vec![val.to_string()],
                result_types: if ret_ty == TritonType::Void {
                    vec![]
                } else {
                    vec![ret_ty]
                },
                attributes: String::new(),
            }
        } else {
            MlirOperation {
                result_ids: vec![],
                op_name: "tt.return".to_string(),
                operands: vec![],
                result_types: vec![],
                attributes: String::new(),
            }
        };
        self.push_op(op);
    }

    // ── Arithmetic builders ─────────────────────────────────────────

    /// `%res = arith.addf %lhs, %rhs : <ty>`
    pub fn build_addf(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.addf", lhs, rhs, ty)
    }

    /// `%res = arith.addi %lhs, %rhs : <ty>`
    pub fn build_addi(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.addi", lhs, rhs, ty)
    }

    /// `%res = arith.muli %lhs, %rhs : <ty>`
    pub fn build_muli(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.muli", lhs, rhs, ty)
    }

    /// `%res = arith.subf %lhs, %rhs : <ty>`
    pub fn build_subf(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.subf", lhs, rhs, ty)
    }

    /// `%res = arith.subi %lhs, %rhs : <ty>`
    pub fn build_subi(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.subi", lhs, rhs, ty)
    }

    /// `%res = arith.cmpi <pred>, %lhs, %rhs : <operand_ty>`
    ///
    /// The result SSA variable is registered with the boolean result type:
    /// - Scalar operand → `I1`
    /// - `Tensor(shape, _)` operand → `Tensor(shape, I1)`
    ///
    /// Returns `(result_ssa_id, result_type)` so the caller can propagate
    /// the correct type.
    pub fn build_cmpi(
        &mut self,
        predicate: &str,
        lhs: &str,
        rhs: &str,
        operand_ty: TritonType,
    ) -> (String, TritonType) {
        let result_ty = operand_ty.to_i1_result();
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "arith.cmpi".to_string(),
            operands: vec![lhs.to_string(), rhs.to_string()],
            result_types: vec![operand_ty],
            attributes: predicate.to_string(),
        };
        self.push_op(op);
        (res, result_ty)
    }

    /// `%res = arith.constant <value> : <ty>`
    pub fn build_constant(&mut self, value: &str, ty: TritonType) -> String {
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "arith.constant".to_string(),
            operands: vec![],
            result_types: vec![ty],
            attributes: value.to_string(),
        };
        self.push_op(op);
        res
    }

    /// `%res = arith.index_cast %src : <from_ty> to <to_ty>`
    ///
    /// Casts between `i32` and `index` types.
    pub fn build_index_cast(&mut self, src: &str, from_ty: TritonType, to_ty: TritonType) -> String {
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "arith.index_cast".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!("{} : {} to {}", src, from_ty, to_ty),
        };
        self.push_op(op);
        res
    }

    // ── Triton intrinsic builders ───────────────────────────────────

    /// `%res = tt.get_program_id <axis> : i32`
    ///
    /// `axis` should be `"x"`, `"y"`, or `"z"`.
    pub fn build_get_program_id(&mut self, axis: &str) -> String {
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.get_program_id".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!("{} : i32", axis),
        };
        self.push_op(op);
        res
    }

    /// `%res = tt.load %ptr, %mask : <ptr_ty>` or
    /// `%res = tt.load %ptr : <ptr_ty>`
    pub fn build_load(&mut self, ptr: &str, mask: Option<&str>, ptr_ty: TritonType) -> String {
        let res = self.symbols.next_ssa();

        let operand_str = if let Some(m) = mask {
            format!("{}, {}", ptr, m)
        } else {
            ptr.to_string()
        };

        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.load".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!("{} : {}", operand_str, ptr_ty),
        };
        self.push_op(op);
        res
    }

    /// `tt.store %ptr, %val, %mask : <ptr_ty>` (no result).
    pub fn build_store(&mut self, ptr: &str, val: &str, mask: Option<&str>, ptr_ty: TritonType) {
        let operand_str = if let Some(m) = mask {
            format!("{}, {}, {}", ptr, val, m)
        } else {
            format!("{}, {}", ptr, val)
        };

        let op = MlirOperation {
            result_ids: vec![],
            op_name: "tt.store".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!("{} : {}", operand_str, ptr_ty),
        };
        self.push_op(op);
    }

    /// `%res = tt.addptr %ptr, %offset : ptr_ty, offset_ty`
    pub fn build_addptr(&mut self, ptr: &str, offset: &str, ptr_ty: TritonType, offset_ty: TritonType) -> String {
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.addptr".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!("{}, {} : {}, {}", ptr, offset, ptr_ty, offset_ty),
        };
        self.push_op(op);
        res
    }

    /// `%res = tt.atomic_rmw <rmw_op>, %ptr, %val, %mask : (<ptr_ty>, <val_ty>, <mask_ty>) -> <val_ty>`
    ///
    /// `rmw_op` is one of `fadd`, `add`, `max`, `umax`, etc.
    /// The result type matches the value type.
    pub fn build_atomic_rmw(
        &mut self,
        rmw_op: &str,
        ptr: &str,
        val: &str,
        mask: Option<&str>,
        ptr_ty: TritonType,
        val_ty: TritonType,
    ) -> String {
        let res = self.symbols.next_ssa();

        // Build the mask type: same shape as val_ty but with i1 elements.
        let mask_ty = val_ty.to_i1_result();

        let attr = if let Some(m) = mask {
            format!(
                "{}, {}, {} : ({}, {}, {}) -> {}",
                ptr, val, m, ptr_ty, val_ty, mask_ty, val_ty
            )
        } else {
            format!(
                "{}, {} : ({}, {}) -> {}",
                ptr, val, ptr_ty, val_ty, val_ty
            )
        };

        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.atomic_rmw".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!("{}, {}", rmw_op, attr),
        };
        self.push_op(op);
        res
    }

    // ── Matmul-specific Triton builders ──────────────────────────────

    /// `%res = tt.make_range {start = <n> : i32, end = <m> : i32} : tensor<Nxi32>`
    pub fn build_make_range(&mut self, start: i32, end: i32) -> (String, TritonType) {
        let size = (end - start) as usize;
        let res_ty = TritonType::Tensor(vec![size], Box::new(TritonType::I32));
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.make_range".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!("{{start = {} : i32, end = {} : i32}} : {}", start, end, res_ty),
        };
        self.push_op(op);
        (res, res_ty)
    }

    /// `%res = tt.expand_dims %src {axis = N : i32} : (src_ty) -> result_ty`
    pub fn build_expand_dims(
        &mut self,
        src: &str,
        src_ty: TritonType,
        axis: usize,
    ) -> (String, TritonType) {
        let result_ty = expand_dims_type(&src_ty, axis);
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.expand_dims".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!(
                "{} {{axis = {} : i32}} : {} -> {}",
                src, axis, src_ty, result_ty
            ),
        };
        self.push_op(op);
        (res, result_ty)
    }

    /// `%res = tt.splat %src : src_ty -> result_ty`
    pub fn build_splat(
        &mut self,
        src: &str,
        src_ty: TritonType,
        shape: Vec<usize>,
    ) -> (String, TritonType) {
        let result_ty = TritonType::Tensor(shape, Box::new(src_ty.clone()));
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.splat".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!("{} : {} -> {}", src, src_ty, result_ty),
        };
        self.push_op(op);
        (res, result_ty)
    }

    /// `%res = tt.trans %src {order = array<i32: 1, 0>} : src_ty -> transposed_ty`
    ///
    /// Transposes a 2-D tensor by reversing its dimensions.
    /// `Tensor([M, N], elem)` → `Tensor([N, M], elem)`.
    pub fn build_trans(
        &mut self,
        src: &str,
        src_ty: TritonType,
    ) -> (String, TritonType) {
        let result_ty = match &src_ty {
            TritonType::Tensor(shape, elem) => {
                let mut rev = shape.clone();
                rev.reverse();
                TritonType::Tensor(rev, elem.clone())
            }
            other => other.clone(),
        };
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.trans".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!(
                "{} {{order = array<i32: 1, 0>}} : {} -> {}",
                src, src_ty, result_ty
            ),
        };
        self.push_op(op);
        (res, result_ty)
    }

    /// `%res = tt.dot %a, %b, %c : a_ty * b_ty -> c_ty`
    pub fn build_dot(
        &mut self,
        a: &str,
        b: &str,
        c: &str,
        a_ty: TritonType,
        b_ty: TritonType,
        c_ty: TritonType,
    ) -> (String, TritonType) {
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.dot".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!(
                "{}, {}, {} : {} * {} -> {}",
                a, b, c, a_ty, b_ty, c_ty
            ),
        };
        self.push_op(op);
        (res, c_ty)
    }

    /// `%res = arith.constant dense<0.000000e+00> : tensor<MxNxf32>`
    ///
    /// Creates a constant dense tensor filled with the given value.
    pub fn build_constant_dense(
        &mut self,
        value: &str,
        shape: Vec<usize>,
        elem_ty: TritonType,
    ) -> (String, TritonType) {
        let tensor_ty = TritonType::Tensor(shape, Box::new(elem_ty));
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "arith.constant".to_string(),
            operands: vec![],
            result_types: vec![tensor_ty.clone()],
            attributes: format!("dense<{}>", value),
        };
        self.push_op(op);
        (res, tensor_ty)
    }

    /// `%res = arith.mulf %lhs, %rhs : <ty>`
    pub fn build_mulf(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.mulf", lhs, rhs, ty)
    }

    /// `%res = arith.divf %lhs, %rhs : <ty>`
    pub fn build_divf(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.divf", lhs, rhs, ty)
    }

    /// `%res = arith.divsi %lhs, %rhs : <ty>`
    pub fn build_divsi(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.divsi", lhs, rhs, ty)
    }

    /// `%res = arith.remf %lhs, %rhs : <ty>`
    pub fn build_remf(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.remf", lhs, rhs, ty)
    }

    /// `%res = arith.remsi %lhs, %rhs : <ty>`
    pub fn build_remsi(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.remsi", lhs, rhs, ty)
    }

    /// `%res = arith.andi %lhs, %rhs : <ty>`
    pub fn build_andi(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.andi", lhs, rhs, ty)
    }

    /// `%res = arith.ori %lhs, %rhs : <ty>`
    pub fn build_ori(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.ori", lhs, rhs, ty)
    }

    /// `%res = arith.xori %lhs, %rhs : <ty>`
    pub fn build_xori(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.xori", lhs, rhs, ty)
    }

    /// `%res = arith.shli %lhs, %rhs : <ty>`
    pub fn build_shli(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.shli", lhs, rhs, ty)
    }

    /// `%res = arith.shrsi %lhs, %rhs : <ty>`
    pub fn build_shrsi(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        self.build_binary_op("arith.shrsi", lhs, rhs, ty)
    }

    /// `%res = arith.negf %val : <ty>`
    pub fn build_negf(&mut self, val: &str, ty: TritonType) -> String {
        self.build_unary_math_op("arith.negf", val, ty)
    }

    /// Cast between element types, selecting the appropriate MLIR op:
    ///
    /// - `arith.sitofp` — signed integer → float (i32 → f32, i32 → f16)
    /// - `arith.fptosi` — float → signed integer (f32 → i32)
    /// - `arith.truncf` — wider float → narrower float (f32 → f16)
    /// - `arith.extf`   — narrower float → wider float (f16 → f32)
    ///
    /// The source type (`src_ty`) and target type (`target_ty`) may be
    /// scalars or tensors; tensors preserve their shape.
    pub fn build_cast(
        &mut self,
        val: &str,
        src_ty: TritonType,
        target_ty: TritonType,
    ) -> (String, TritonType) {
        // No-op: same source and target type — just return the operand.
        if src_ty == target_ty {
            return (val.to_string(), target_ty);
        }

        let src_elem = src_ty.elem_type();
        let target_elem = target_ty.elem_type();

        let op_name = match (&src_elem, &target_elem) {
            // int → float
            (TritonType::I32 | TritonType::U32, TritonType::F32 | TritonType::F16) => "arith.sitofp",
            // float → int
            (TritonType::F32 | TritonType::F16, TritonType::I32 | TritonType::U32) => "arith.fptosi",
            // f32 → f16 (truncate)
            (TritonType::F32, TritonType::F16) => "arith.truncf",
            // f16 → f32 (extend)
            (TritonType::F16, TritonType::F32) => "arith.extf",
            _ => panic!(
                "unsupported cast: {} → {}",
                src_ty, target_ty
            ),
        };

        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: op_name.to_string(),
            operands: vec![val.to_string()],
            result_types: vec![],
            attributes: format!(": {} to {}", src_ty, target_ty),
        };
        self.push_op(op);
        (res, target_ty)
    }

    /// `%res = tt.broadcast %src : src_ty -> target_ty`
    ///
    /// Broadcasts a tensor with size-1 dimensions to a larger shape.
    pub fn build_broadcast(
        &mut self,
        src: &str,
        src_ty: TritonType,
        target_shape: Vec<usize>,
    ) -> (String, TritonType) {
        let elem = src_ty.elem_type();
        let result_ty = TritonType::Tensor(target_shape, Box::new(elem));
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "tt.broadcast".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: format!("{} : {} -> {}", src, src_ty, result_ty),
        };
        self.push_op(op);
        (res, result_ty)
    }

    // ── Call builder ─────────────────────────────────────────────────

    /// `%res = tt.call @func_name(%a, %b) : (ty_a, ty_b) -> ret_ty`
    ///
    /// If `ret_ty` is `Void`, emits a call with no result.
    pub fn build_call(
        &mut self,
        func_name: &str,
        args: &[&str],
        arg_types: &[TritonType],
        ret_ty: TritonType,
    ) -> String {
        let res = if ret_ty != TritonType::Void {
            let id = self.symbols.next_ssa();
            vec![id]
        } else {
            vec![]
        };

        // Build the call-specific type signature as an attribute:
        //   (ty_a, ty_b) -> ret_ty
        let arg_tys: Vec<String> = arg_types.iter().map(|t| t.to_string()).collect();
        let sig = if ret_ty != TritonType::Void {
            format!("@{}({}) : ({}) -> {}", func_name, args.join(", "), arg_tys.join(", "), ret_ty)
        } else {
            format!("@{}({}) : ({}) -> ()", func_name, args.join(", "), arg_tys.join(", "))
        };

        let op = MlirOperation {
            result_ids: res.clone(),
            // For calls we encode the full call syntax via attributes
            // rather than operands, since MLIR call syntax is special.
            op_name: "tt.call".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: sig,
        };
        self.push_op(op);

        res.into_iter().next().unwrap_or_default()
    }

    // ── Math dialect builders ─────────────────────────────────────────

    /// `%res = math.exp %val : <ty>`
    pub fn build_exp(&mut self, val: &str, ty: TritonType) -> String {
        self.build_unary_math_op("math.exp", val, ty)
    }

    /// `%res = math.log %val : <ty>`
    pub fn build_log(&mut self, val: &str, ty: TritonType) -> String {
        self.build_unary_math_op("math.log", val, ty)
    }

    /// `%res = math.sqrt %val : <ty>`
    pub fn build_sqrt(&mut self, val: &str, ty: TritonType) -> String {
        self.build_unary_math_op("math.sqrt", val, ty)
    }

    /// `%res = math.sin %val : <ty>`
    pub fn build_sin(&mut self, val: &str, ty: TritonType) -> String {
        self.build_unary_math_op("math.sin", val, ty)
    }

    /// `%res = math.cos %val : <ty>`
    pub fn build_cos(&mut self, val: &str, ty: TritonType) -> String {
        self.build_unary_math_op("math.cos", val, ty)
    }

    /// `%res = math.tanh %val : <ty>`
    pub fn build_tanh(&mut self, val: &str, ty: TritonType) -> String {
        self.build_unary_math_op("math.tanh", val, ty)
    }

    /// Inline expansion of `relu(x)` → `maximum(x, 0.0)`.
    ///
    /// Emits a zero constant (splatted if tensor), then `arith.maximumf`.
    pub fn build_relu(&mut self, val: &str, ty: TritonType) -> String {
        // Create zero constant of the appropriate scalar type.
        let elem_ty = ty.elem_type();
        let zero_literal = if elem_ty.is_float_elem() {
            "0.000000e+00"
        } else {
            "0"
        };
        let zero_id = self.build_constant(zero_literal, elem_ty.clone());

        // If the input is a tensor, splat the scalar zero.
        let zero_id = match &ty {
            TritonType::Tensor(shape, _) => {
                let (splat_id, _) = self.build_splat(&zero_id, elem_ty, shape.clone());
                splat_id
            }
            _ => zero_id,
        };

        self.build_maximum(val, &zero_id, ty)
    }

    /// Inline expansion of `sigmoid(x)` → `1.0 / (1.0 + exp(-x))`.
    ///
    /// Emits: `arith.negf`, `math.exp`, `arith.constant 1.0`,
    /// `arith.addf`, `arith.divf`.
    pub fn build_sigmoid(&mut self, val: &str, ty: TritonType) -> String {
        // neg_x = -x
        let neg_x = self.build_negf(val, ty.clone());
        // exp_neg_x = exp(-x)
        let exp_neg_x = self.build_exp(&neg_x, ty.clone());

        // Create constant 1.0 (splatted if tensor).
        let elem_ty = ty.elem_type();
        let one_id = self.build_constant("1.000000e+00", elem_ty.clone());
        let one_id = match &ty {
            TritonType::Tensor(shape, _) => {
                let (splat_id, _) = self.build_splat(&one_id, elem_ty, shape.clone());
                splat_id
            }
            _ => one_id,
        };

        // denom = 1.0 + exp(-x)
        let denom = self.build_addf(&one_id, &exp_neg_x, ty.clone());
        // result = 1.0 / denom
        self.build_divf(&one_id, &denom, ty)
    }

    /// `%res = arith.maximumf %lhs, %rhs : <ty>` (float) or
    /// `%res = arith.maxsi %lhs, %rhs : <ty>` (integer).
    ///
    /// Dispatches based on the element type of the operands.
    pub fn build_maximum(&mut self, lhs: &str, rhs: &str, ty: TritonType) -> String {
        let op = if ty.is_float_elem() {
            "arith.maximumf"
        } else {
            "arith.maxsi"
        };
        self.build_binary_op(op, lhs, rhs, ty)
    }

    // ── Select (where) builder ────────────────────────────────────────

    /// `%res = arith.select %cond, %true_val, %false_val : <cond_ty>, <result_ty>`
    ///
    /// The condition must be `i1` or `tensor<…xi1>`. The true/false
    /// operands (and the result) share `result_ty`.
    ///
    /// For tensor conditions, MLIR requires both the condition type and
    /// result type in the type annotation. For scalar `i1` conditions,
    /// only the result type is needed.
    pub fn build_select(
        &mut self,
        condition_id: &str,
        true_id: &str,
        false_id: &str,
        condition_ty: TritonType,
        result_ty: TritonType,
    ) -> String {
        let res = self.symbols.next_ssa();

        // For tensor conditions, MLIR syntax is:
        //   arith.select %cond, %true, %false : tensor<Nxi1>, tensor<Nxf32>
        // For scalar conditions:
        //   arith.select %cond, %true, %false : f32
        let type_list = match &condition_ty {
            TritonType::Tensor(_, _) => vec![condition_ty, result_ty],
            _ => vec![result_ty],
        };

        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: "arith.select".to_string(),
            operands: vec![
                condition_id.to_string(),
                true_id.to_string(),
                false_id.to_string(),
            ],
            result_types: type_list,
            attributes: String::new(),
        };
        self.push_op(op);
        res
    }

    // ── Reduce builder ───────────────────────────────────────────────

    /// `tt.reduce` with a nested combination region.
    ///
    /// Emits MLIR of the form:
    /// ```mlir
    /// %res = tt.reduce %operand {axis = 1 : i32} : tensor<64x32xf32> -> tensor<64xf32> ({
    /// ^bb0(%arg0: f32, %arg1: f32):
    ///   %combined = arith.addf %arg0, %arg1 : f32
    ///   tt.reduce.return %combined : f32
    /// })
    /// ```
    ///
    /// `reduce_op_type` is `"sum"` or `"max"`.
    pub fn build_reduce(
        &mut self,
        operand_id: &str,
        axis: i32,
        reduce_op_type: &str,
        operand_ty: TritonType,
    ) -> String {
        // ── 1. Compute the reduced type ─────────────────────────────
        let result_ty = operand_ty
            .reduce_dim(axis as usize)
            .unwrap_or_else(|e| panic!("build_reduce: {}", e));

        // ── 2. Determine the scalar element type & combination op ───
        let elem_ty = operand_ty.elem_type();
        let is_float = elem_ty.is_float_elem();

        let combine_op = match reduce_op_type {
            "sum" => if is_float { "arith.addf" } else { "arith.addi" },
            "max" => if is_float { "arith.maximumf" } else { "arith.maxsi" },
            other => panic!("build_reduce: unsupported reduce type '{}'", other),
        };

        // ── 3. Allocate SSA ids ─────────────────────────────────────
        let res = self.symbols.next_ssa();
        let bb_arg0 = self.symbols.next_ssa();
        let bb_arg1 = self.symbols.next_ssa();
        let combined = self.symbols.next_ssa();

        // ── 4. Build pre-formatted MLIR string ──────────────────────
        // tt.reduce requires MLIR generic assembly form (no custom parser).
        // Format: "tt.reduce"(%operand) <{axis = N : i32}> ({
        //   ^bb0(%a0: elem, %a1: elem):
        //     %comb = arith.op %a0, %a1 : elem
        //     tt.reduce.return %comb : elem
        // }) : (src_ty) -> dst_ty
        let mlir_str = format!(
            "{res} = \"tt.reduce\"({operand}) <{{axis = {axis} : i32}}> ({{\n\
             ^bb0({a0}: {elem}, {a1}: {elem}):\n\
               {comb} = {op} {a0}, {a1} : {elem}\n\
               tt.reduce.return {comb} : {elem}\n\
             }}) : ({src_ty}) -> {dst_ty}",
            res = res,
            operand = operand_id,
            axis = axis,
            src_ty = operand_ty,
            dst_ty = result_ty,
            a0 = bb_arg0,
            a1 = bb_arg1,
            elem = elem_ty,
            comb = combined,
            op = combine_op,
        );

        // Push as a raw pre-formatted operation.
        let op = MlirOperation {
            result_ids: vec![],
            op_name: mlir_str,
            operands: vec![],
            result_types: vec![],
            attributes: String::new(),
        };
        self.push_op(op);

        // ── 5. Register the result in the symbol table ──────────────
        // We use the raw SSA id as both the variable name and the id.
        self.symbols
            .insert_var(&res, res.clone(), result_ty);

        res
    }

    // ── Generic / private helpers ────────────────────────────────────

    /// Build a binary operation with a single result type.
    fn build_binary_op(
        &mut self,
        op_name: &str,
        lhs: &str,
        rhs: &str,
        result_ty: TritonType,
    ) -> String {
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: op_name.to_string(),
            operands: vec![lhs.to_string(), rhs.to_string()],
            result_types: vec![result_ty],
            attributes: String::new(),
        };
        self.push_op(op);
        res
    }

    /// Build a unary math operation with a single result type.
    ///
    /// Emits `%res = <op_name> %val : <ty>`.
    fn build_unary_math_op(
        &mut self,
        op_name: &str,
        val: &str,
        result_ty: TritonType,
    ) -> String {
        let res = self.symbols.next_ssa();
        let op = MlirOperation {
            result_ids: vec![res.clone()],
            op_name: op_name.to_string(),
            operands: vec![val.to_string()],
            result_types: vec![result_ty],
            attributes: String::new(),
        };
        self.push_op(op);
        res
    }

    /// Push an operation into the current block.
    ///
    /// If a region is being built (block_stack is non-empty), the op
    /// is pushed into the top-of-stack block. Otherwise it goes into
    /// the current function's body.
    ///
    /// # Panics
    ///
    /// Panics if no function is currently being built.
    fn push_op(&mut self, op: MlirOperation) {
        if let Some(block) = self.block_stack.last_mut() {
            block.push_op(op);
        } else {
            let idx = self
                .current_func
                .expect("push_op called with no active function — call begin_function first");
            self.module.functions[idx].body.push_op(op);
        }
    }

    // ── Region / scf.for builders ────────────────────────────────────

    /// Push a new empty block onto the block stack, beginning a nested
    /// region. All subsequent `push_op` calls will target this block
    /// until `end_region` is called.
    pub fn begin_region(&mut self) {
        self.block_stack.push(MlirBlock::new());
    }

    /// Pop the top block from the stack and return it.
    ///
    /// # Panics
    ///
    /// Panics if the block stack is empty.
    pub fn end_region(&mut self) -> MlirBlock {
        self.block_stack
            .pop()
            .expect("end_region called with no active region — call begin_region first")
    }

    /// Build an `scf.for` loop.
    ///
    /// # Arguments
    ///
    /// - `lb`, `ub`, `step` — SSA ids for the lower bound, upper bound,
    ///   and step.
    /// - `iter_args` — slice of `(block_arg_id, init_ssa_id, type)` for
    ///   each loop-carried variable. `block_arg_id` is the SSA name
    ///   inside the loop body; `init_ssa_id` is the initial value.
    /// - `iv` — the SSA id for the induction variable inside the loop.
    /// - `body` — the pre-built body block (from `begin_region` /
    ///   `end_region`).
    ///
    /// Returns the SSA result ids of the `scf.for` (one per iter_arg).
    pub fn build_scf_for(
        &mut self,
        iv: &str,
        lb: &str,
        ub: &str,
        step: &str,
        iter_args: &[(String, String, TritonType)],
        body: MlirBlock,
    ) -> Vec<String> {
        // Allocate result SSA ids — one per iter_arg.
        let result_ids: Vec<String> = iter_args
            .iter()
            .map(|_| self.symbols.next_ssa())
            .collect();

        // Build the header:
        //   %iv = %lb to %ub step %step iter_args(%blk = %init) -> (ty)
        let mut header = format!("{} = {} to {} step {}", iv, lb, ub, step);

        if !iter_args.is_empty() {
            let ia_parts: Vec<String> = iter_args
                .iter()
                .map(|(blk, init, _ty)| format!("{} = {}", blk, init))
                .collect();
            header.push_str(&format!(" iter_args({})", ia_parts.join(", ")));

            let ty_parts: Vec<String> = iter_args
                .iter()
                .map(|(_blk, _init, ty)| ty.to_string())
                .collect();
            header.push_str(&format!(" -> ({})", ty_parts.join(", ")));
        }

        let region = MlirRegionOp {
            result_ids: result_ids.clone(),
            op_name: "scf.for".to_string(),
            header,
            body,
        };

        // Push into the current block (function body or outer region).
        if let Some(block) = self.block_stack.last_mut() {
            block.push_region(region);
        } else {
            let idx = self
                .current_func
                .expect("build_scf_for called with no active function");
            self.module.functions[idx].body.push_region(region);
        }

        result_ids
    }

    /// Emit `scf.yield %v0, %v1, ... : ty0, ty1, ...`.
    ///
    /// Must be called while a region is being built (inside a
    /// `begin_region` / `end_region` pair).
    pub fn build_scf_yield(&mut self, values: &[&str], types: &[TritonType]) {
        let op = MlirOperation {
            result_ids: vec![],
            op_name: "scf.yield".to_string(),
            operands: values.iter().map(|v| v.to_string()).collect(),
            result_types: types.to_vec(),
            attributes: String::new(),
        };
        self.push_op(op);
    }

    /// Consume the builder and return the fully-formatted MLIR text.
    pub fn finish(self) -> String {
        self.module.to_string()
    }
}

impl Default for IRBuilder {
    fn default() -> Self {
        Self::new()
    }
}

// ═════════════════════════════════════════════════════════════════════
// Type Helpers
// ═════════════════════════════════════════════════════════════════════

/// Compute the result type of `tt.expand_dims` by inserting a size-1
/// dimension at `axis`.
///
/// For example, `tensor<64xi32>` with `axis=1` → `tensor<64x1xi32>`.
fn expand_dims_type(src_ty: &TritonType, axis: usize) -> TritonType {
    match src_ty {
        TritonType::Tensor(shape, elem) => {
            let mut new_shape = shape.clone();
            new_shape.insert(axis, 1);
            TritonType::Tensor(new_shape, elem.clone())
        }
        // If applied to a scalar, produce a rank-1 tensor of size 1.
        other => TritonType::Tensor(vec![1], Box::new(other.clone())),
    }
}

// ═════════════════════════════════════════════════════════════════════
// Tests
// ═════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    // ── MlirOperation Display ────────────────────────────────────────

    #[test]
    fn display_binary_op() {
        let op = MlirOperation {
            result_ids: vec!["%3".to_string()],
            op_name: "arith.addf".to_string(),
            operands: vec!["%1".to_string(), "%2".to_string()],
            result_types: vec![TritonType::F32],
            attributes: String::new(),
        };
        assert_eq!(op.to_string(), "    %3 = arith.addf %1, %2 : f32");
    }

    #[test]
    fn display_cmpi_with_attributes() {
        let op = MlirOperation {
            result_ids: vec!["%5".to_string()],
            op_name: "arith.cmpi".to_string(),
            operands: vec!["%3".to_string(), "%4".to_string()],
            result_types: vec![TritonType::I32],
            attributes: "slt".to_string(),
        };
        assert_eq!(
            op.to_string(),
            "    %5 = arith.cmpi slt, %3, %4 : i32"
        );
    }

    #[test]
    fn builder_cmpi_produces_i1_scalar() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);
        let a = b.build_constant("1", TritonType::I32);
        let c = b.build_constant("2", TritonType::I32);
        let (res_id, res_ty) = b.build_cmpi("slt", &a, &c, TritonType::I32);
        b.end_function(None);

        assert_eq!(res_ty, TritonType::I1);
        let mlir = b.finish();
        // The MLIR type annotation should be the *operand* type (i32),
        // but the result SSA has I1 type semantically.
        assert!(mlir.contains(&format!("{} = arith.cmpi slt, {} , {} : i32", res_id, a, c))
            || mlir.contains("arith.cmpi slt,"));
    }

    #[test]
    fn builder_cmpi_produces_tensor_i1() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);
        let tensor_ty = TritonType::Tensor(vec![64], Box::new(TritonType::I32));
        let (_, res_ty) = b.build_cmpi("slt", "%0", "%1", tensor_ty);
        b.end_function(None);

        assert_eq!(
            res_ty,
            TritonType::Tensor(vec![64], Box::new(TritonType::I1))
        );
    }

    #[test]
    fn display_void_op_no_results() {
        let op = MlirOperation {
            result_ids: vec![],
            op_name: "tt.return".to_string(),
            operands: vec![],
            result_types: vec![],
            attributes: String::new(),
        };
        assert_eq!(op.to_string(), "    tt.return");
    }

    #[test]
    fn display_store_no_result_with_type() {
        let op = MlirOperation {
            result_ids: vec![],
            op_name: "tt.store".to_string(),
            operands: vec!["%0".to_string(), "%1".to_string(), "%2".to_string()],
            result_types: vec![TritonType::Ptr(Box::new(TritonType::F32))],
            attributes: String::new(),
        };
        assert_eq!(
            op.to_string(),
            "    tt.store %0, %1, %2 : !tt.ptr<f32>"
        );
    }

    #[test]
    fn display_constant() {
        let op = MlirOperation {
            result_ids: vec!["%0".to_string()],
            op_name: "arith.constant".to_string(),
            operands: vec![],
            result_types: vec![TritonType::I32],
            attributes: "128".to_string(),
        };
        assert_eq!(op.to_string(), "    %0 = arith.constant 128 : i32");
    }

    // ── MlirFunc Display ─────────────────────────────────────────────

    #[test]
    fn display_simple_func() {
        let func = MlirFunc {
            name: "add_kernel".to_string(),
            is_public: true,
            args: vec![
                ("%arg0".to_string(), TritonType::Ptr(Box::new(TritonType::F32))),
                ("%arg1".to_string(), TritonType::I32),
            ],
            body: MlirBlock {
                arguments: vec![],
                entries: vec![MlirBlockEntry::Op(MlirOperation {
                    result_ids: vec![],
                    op_name: "tt.return".to_string(),
                    operands: vec![],
                    result_types: vec![],
                    attributes: String::new(),
                })],
            },
            ret_type: TritonType::Void,
        };

        let text = func.to_string();
        assert!(text.contains("tt.func public @add_kernel"));
        assert!(text.contains("%arg0: !tt.ptr<f32>"));
        assert!(text.contains("%arg1: i32"));
        assert!(text.contains("tt.return"));
    }

    #[test]
    fn display_func_with_return_type() {
        let func = MlirFunc {
            name: "relu".to_string(),
            is_public: false,
            args: vec![("%arg0".to_string(), TritonType::F32)],
            body: MlirBlock {
                arguments: vec![],
                entries: vec![],
            },
            ret_type: TritonType::F32,
        };
        let text = func.to_string();
        assert!(text.contains("tt.func @relu(%arg0: f32) -> f32"));
    }

    // ── MlirModule Display ───────────────────────────────────────────

    #[test]
    fn display_module_wrapping() {
        let module = MlirModule {
            functions: vec![MlirFunc {
                name: "test".to_string(),
                is_public: false,
                args: vec![],
                body: MlirBlock {
                    arguments: vec![],
                    entries: vec![MlirBlockEntry::Op(MlirOperation {
                        result_ids: vec![],
                        op_name: "tt.return".to_string(),
                        operands: vec![],
                        result_types: vec![],
                        attributes: String::new(),
                    })],
                },
                ret_type: TritonType::Void,
            }],
        };
        let text = module.to_string();
        assert!(text.starts_with("module {"));
        assert!(text.contains("tt.func @test()"));
        assert!(text.trim_end().ends_with('}'));
    }

    // ── IRBuilder integration ────────────────────────────────────────

    #[test]
    fn builder_simple_kernel() {
        let mut b = IRBuilder::new();

        b.begin_function(
            "add_kernel",
            vec![
                ("%arg0".to_string(), TritonType::Ptr(Box::new(TritonType::F32))),
                ("%arg1".to_string(), TritonType::Ptr(Box::new(TritonType::F32))),
                ("%arg2".to_string(), TritonType::Ptr(Box::new(TritonType::F32))),
                ("%arg3".to_string(), TritonType::I32),
            ],
            TritonType::Void,
            true,
        );

        let pid = b.build_get_program_id("x");
        let c128 = b.build_constant("128", TritonType::I32);
        let offset = b.build_muli(&pid, &c128, TritonType::I32);
        let (mask, _mask_ty) = b.build_cmpi("slt", &offset, "%arg3", TritonType::I32);
        let a_ptr = b.build_addptr("%arg0", &offset, TritonType::Ptr(Box::new(TritonType::F32)), TritonType::I32);
        let a_val = b.build_load(&a_ptr, Some(&mask), TritonType::Ptr(Box::new(TritonType::F32)));
        let b_ptr = b.build_addptr("%arg1", &offset, TritonType::Ptr(Box::new(TritonType::F32)), TritonType::I32);
        let b_val = b.build_load(&b_ptr, Some(&mask), TritonType::Ptr(Box::new(TritonType::F32)));
        let res = b.build_addf(&a_val, &b_val, TritonType::F32);
        let c_ptr = b.build_addptr("%arg2", &offset, TritonType::Ptr(Box::new(TritonType::F32)), TritonType::I32);
        b.build_store(&c_ptr, &res, Some(&mask), TritonType::Ptr(Box::new(TritonType::F32)));
        b.end_function(None);

        let mlir = b.finish();

        // Verify the key structural pieces.
        assert!(mlir.contains("module {"));
        assert!(mlir.contains("tt.func public @add_kernel"));
        assert!(mlir.contains("tt.get_program_id x"));
        assert!(mlir.contains("arith.constant 128 : i32"));
        assert!(mlir.contains("arith.muli"));
        assert!(mlir.contains("arith.cmpi slt,"));
        assert!(mlir.contains("tt.addptr"));
        assert!(mlir.contains("tt.load"));
        assert!(mlir.contains("arith.addf"));
        assert!(mlir.contains("tt.store"));
        assert!(mlir.contains("tt.return"));
    }

    #[test]
    fn builder_ssa_ids_monotonic() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let a = b.build_constant("1", TritonType::I32);
        let c = b.build_constant("2", TritonType::I32);
        let d = b.build_addi(&a, &c, TritonType::I32);
        b.end_function(None);

        assert_eq!(a, "%0");
        assert_eq!(c, "%1");
        assert_eq!(d, "%2");
    }

    #[test]
    fn builder_call() {
        let mut b = IRBuilder::new();
        b.begin_function("main", vec![], TritonType::Void, true);

        let res = b.build_call(
            "relu",
            &["%arg0"],
            &[TritonType::F32],
            TritonType::F32,
        );
        // build_call should allocate an SSA id for non-void returns.
        assert_eq!(res, "%0");

        b.end_function(None);
        let mlir = b.finish();
        assert!(mlir.contains("tt.call @relu"));
    }

    #[test]
    fn builder_void_call() {
        let mut b = IRBuilder::new();
        b.begin_function("main", vec![], TritonType::Void, true);

        let res = b.build_call("side_effect", &[], &[], TritonType::Void);
        assert_eq!(res, ""); // void call returns empty string
        b.end_function(None);
    }

    #[test]
    fn builder_load_without_mask() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let loaded = b.build_load("%ptr", None, TritonType::Ptr(Box::new(TritonType::F32)));
        b.end_function(None);

        let mlir = b.finish();
        // Should have exactly one operand (no mask).
        assert!(mlir.contains(&format!("{} = tt.load %ptr : !tt.ptr<f32>", loaded)));
    }

    #[test]
    fn builder_store_without_mask() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        b.build_store("%ptr", "%val", None, TritonType::Ptr(Box::new(TritonType::F32)));
        b.end_function(None);

        let mlir = b.finish();
        assert!(mlir.contains("tt.store %ptr, %val : !tt.ptr<f32>"));
    }

    #[test]
    fn builder_multiple_functions() {
        let mut b = IRBuilder::new();

        // First function
        b.begin_function(
            "helper",
            vec![("%arg0".to_string(), TritonType::F32)],
            TritonType::F32,
            false,
        );
        b.end_function(Some("%arg0"));

        // Second function
        b.begin_function("kernel", vec![], TritonType::Void, true);
        b.end_function(None);

        let mlir = b.finish();
        assert!(mlir.contains("tt.func @helper"));
        assert!(mlir.contains("tt.func public @kernel"));
    }

    // ── Full MLIR snapshot test ──────────────────────────────────────

    #[test]
    fn full_mlir_output_snapshot() {
        let mut b = IRBuilder::new();
        b.begin_function(
            "tiny",
            vec![("%arg0".to_string(), TritonType::I32)],
            TritonType::Void,
            true,
        );
        let c = b.build_constant("42", TritonType::I32);
        let _sum = b.build_addi("%arg0", &c, TritonType::I32);
        b.end_function(None);

        let expected = "\
module {
  tt.func public @tiny(%arg0: i32) {
    %0 = arith.constant 42 : i32
    %1 = arith.addi %arg0, %0 : i32
    tt.return
  }
}
";
        assert_eq!(b.finish(), expected);
    }

    // ── Math dialect / maximum tests ─────────────────────────────────

    #[test]
    fn builder_exp_emits_math_exp() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);
        let tensor_ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let res = b.build_exp("%0", tensor_ty);
        b.end_function(None);

        let mlir = b.finish();
        assert!(
            mlir.contains(&format!("{} = math.exp %0 : tensor<64xf32>", res)),
            "build_exp should emit math.exp with tensor type"
        );
    }

    #[test]
    fn builder_maximum_float_emits_maximumf() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);
        let ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let res = b.build_maximum("%0", "%1", ty);
        b.end_function(None);

        let mlir = b.finish();
        assert!(
            mlir.contains(&format!("{} = arith.maximumf %0, %1 : tensor<64xf32>", res)),
            "build_maximum with float should emit arith.maximumf"
        );
    }

    #[test]
    fn builder_maximum_int_emits_maxsi() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);
        let ty = TritonType::Tensor(vec![64], Box::new(TritonType::I32));
        let res = b.build_maximum("%0", "%1", ty);
        b.end_function(None);

        let mlir = b.finish();
        assert!(
            mlir.contains(&format!("{} = arith.maxsi %0, %1 : tensor<64xi32>", res)),
            "build_maximum with int should emit arith.maxsi"
        );
    }

    // ── Select (where) tests ─────────────────────────────────────────

    #[test]
    fn builder_select_emits_arith_select() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);
        let cond_ty = TritonType::Tensor(vec![64], Box::new(TritonType::I1));
        let result_ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let res = b.build_select("%cond", "%true", "%false", cond_ty, result_ty);
        b.end_function(None);

        let mlir = b.finish();
        assert!(
            mlir.contains(&format!(
                "{} = arith.select %cond, %true, %false : tensor<64xi1>, tensor<64xf32>",
                res
            )),
            "build_select should emit arith.select with condition and result types"
        );
    }

    // ── Transpose tests ──────────────────────────────────────────────

    #[test]
    fn builder_trans_emits_tt_trans() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);
        let src_ty = TritonType::Tensor(vec![64, 32], Box::new(TritonType::F32));
        let (res, res_ty) = b.build_trans("%0", src_ty);
        b.end_function(None);

        // Result type should have reversed dimensions
        assert_eq!(
            res_ty,
            TritonType::Tensor(vec![32, 64], Box::new(TritonType::F32)),
            "transpose should flip [64, 32] to [32, 64]"
        );

        let mlir = b.finish();
        assert!(
            mlir.contains(&format!(
                "{} = tt.trans %0 {{order = array<i32: 1, 0>}} : tensor<64x32xf32> -> tensor<32x64xf32>",
                res
            )),
            "build_trans should emit tt.trans with correct shape reversal"
        );
    }

    // ── Reduce builder tests ──────────────────────────────────────────

    #[test]
    fn builder_reduce_sum_float() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        // Create a dummy operand with a known type in the symbol table.
        let tensor_ty = TritonType::Tensor(vec![64, 32], Box::new(TritonType::F32));
        let (operand, _) = b.build_constant_dense("0.000000e+00", vec![64, 32], TritonType::F32);
        // Re-register with known name so build_reduce can look it up.
        b.symbols.insert_var(&operand, operand.clone(), tensor_ty.clone());

        let res = b.build_reduce(&operand, 1, "sum", tensor_ty);
        b.end_function(None);

        // Verify the result type is registered correctly (before finish consumes self).
        let var = b.symbols.lookup_var(&res);
        assert!(var.is_some(), "reduce result should be in symbol table");
        assert_eq!(
            var.unwrap().ty,
            TritonType::Tensor(vec![64], Box::new(TritonType::F32)),
            "axis=1 reduction of [64,32] should yield [64]"
        );

        let mlir = b.finish();
        eprintln!("--- reduce sum float MLIR ---\n{}", mlir);

        assert!(mlir.contains("tt.reduce"), "should contain tt.reduce");
        assert!(mlir.contains("axis = 1 : i32"), "should have axis attribute");
        assert!(mlir.contains("arith.addf"), "sum on float should use arith.addf");
        assert!(mlir.contains("^bb0("), "should have bb0 block label");
        assert!(mlir.contains("tt.reduce.return"), "should have reduce.return");
    }

    #[test]
    fn builder_reduce_max_int() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let tensor_ty = TritonType::Tensor(vec![64, 32], Box::new(TritonType::I32));
        let (operand, _) = b.build_constant_dense("0", vec![64, 32], TritonType::I32);
        b.symbols.insert_var(&operand, operand.clone(), tensor_ty.clone());

        let res = b.build_reduce(&operand, 0, "max", tensor_ty);
        b.end_function(None);

        // Verify the result type (before finish consumes self).
        let var = b.symbols.lookup_var(&res);
        assert!(var.is_some());
        assert_eq!(
            var.unwrap().ty,
            TritonType::Tensor(vec![32], Box::new(TritonType::I32)),
            "axis=0 reduction of [64,32] should yield [32]"
        );

        let mlir = b.finish();
        eprintln!("--- reduce max int MLIR ---\n{}", mlir);

        assert!(mlir.contains("tt.reduce"), "should contain tt.reduce");
        assert!(mlir.contains("axis = 0 : i32"), "should have axis=0 attribute");
        assert!(mlir.contains("arith.maxsi"), "max on int should use arith.maxsi");
        assert!(mlir.contains("^bb0("), "should have bb0 block label");
        assert!(mlir.contains("tt.reduce.return"), "should have reduce.return");
    }

    // ── Cast builder tests ─────────────────────────────────────────────

    #[test]
    fn builder_cast_i32_to_f32_emits_sitofp() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let src_ty = TritonType::Tensor(vec![64], Box::new(TritonType::I32));
        let target_ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let (res, res_ty) = b.build_cast("%0", src_ty, target_ty.clone());
        b.end_function(None);

        assert_eq!(res_ty, target_ty, "result type should be tensor<64xf32>");

        let mlir = b.finish();
        assert!(
            mlir.contains("arith.sitofp"),
            "i32 → f32 cast should emit arith.sitofp, got:\n{}",
            mlir
        );
        assert!(
            mlir.contains(&format!("{} = arith.sitofp", res)),
            "result SSA should be on the LHS of arith.sitofp"
        );
    }

    #[test]
    fn builder_cast_f32_to_i32_emits_fptosi() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let src_ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let target_ty = TritonType::Tensor(vec![64], Box::new(TritonType::I32));
        let (res, res_ty) = b.build_cast("%0", src_ty, target_ty.clone());
        b.end_function(None);

        assert_eq!(res_ty, target_ty);
        let mlir = b.finish();
        assert!(mlir.contains("arith.fptosi"), "f32 → i32 should emit arith.fptosi");
        assert!(mlir.contains(&format!("{} = arith.fptosi", res)));
    }

    #[test]
    fn builder_cast_f32_to_f16_emits_truncf() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let src_ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let target_ty = TritonType::Tensor(vec![64], Box::new(TritonType::F16));
        let (_, res_ty) = b.build_cast("%0", src_ty, target_ty.clone());
        b.end_function(None);

        assert_eq!(res_ty, target_ty);
        let mlir = b.finish();
        assert!(mlir.contains("arith.truncf"), "f32 → f16 should emit arith.truncf");
    }

    #[test]
    fn builder_cast_same_type_is_noop() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let (res, res_ty) = b.build_cast("%0", ty.clone(), ty.clone());
        b.end_function(None);

        assert_eq!(res, "%0", "same-type cast should return the original operand");
        assert_eq!(res_ty, ty);

        let mlir = b.finish();
        assert!(
            !mlir.contains("arith.sitofp")
                && !mlir.contains("arith.fptosi")
                && !mlir.contains("arith.truncf")
                && !mlir.contains("arith.extf"),
            "same-type cast should not emit any cast op"
        );
    }

    // ── Composite activation tests ────────────────────────────────────

    #[test]
    fn builder_sigmoid_emits_correct_sequence() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let _res = b.build_sigmoid("%0", ty);
        b.end_function(None);

        let mlir = b.finish();
        eprintln!("--- sigmoid MLIR ---\n{}", mlir);

        assert!(mlir.contains("arith.negf"), "sigmoid should emit arith.negf for -x");
        assert!(mlir.contains("math.exp"), "sigmoid should emit math.exp for exp(-x)");
        assert!(
            mlir.contains("arith.constant 1.000000e+00"),
            "sigmoid should emit constant 1.0"
        );
        assert!(mlir.contains("arith.addf"), "sigmoid should emit arith.addf for 1+exp(-x)");
        assert!(mlir.contains("arith.divf"), "sigmoid should emit arith.divf for 1/(1+exp(-x))");
    }

    #[test]
    fn builder_relu_emits_maximumf() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let _res = b.build_relu("%0", ty);
        b.end_function(None);

        let mlir = b.finish();
        eprintln!("--- relu MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("arith.constant 0.000000e+00"),
            "relu should emit zero constant"
        );
        assert!(mlir.contains("tt.splat"), "relu should splat zero for tensor");
        assert!(mlir.contains("arith.maximumf"), "relu should emit arith.maximumf");
    }

    // ── Atomic RMW tests ──────────────────────────────────────────────

    #[test]
    fn builder_atomic_rmw_fadd_with_mask() {
        let mut b = IRBuilder::new();
        b.begin_function("f", vec![], TritonType::Void, false);

        let ptr_ty = TritonType::Tensor(
            vec![64],
            Box::new(TritonType::Ptr(Box::new(TritonType::F32))),
        );
        let val_ty = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        let res = b.build_atomic_rmw("fadd", "%ptr", "%val", Some("%mask"), ptr_ty, val_ty);
        b.end_function(None);

        let mlir = b.finish();
        eprintln!("--- atomic_rmw MLIR ---\n{}", mlir);

        assert!(
            mlir.contains("tt.atomic_rmw"),
            "should emit tt.atomic_rmw"
        );
        assert!(
            mlir.contains("fadd"),
            "should emit fadd for float atomic add"
        );
        assert!(
            mlir.contains(&format!("{} = tt.atomic_rmw", res)),
            "result SSA should be on the LHS"
        );
        assert!(
            mlir.contains("tensor<64x!tt.ptr<f32>>"),
            "should have pointer tensor type"
        );
        assert!(
            mlir.contains("tensor<64xf32>"),
            "should have value tensor type"
        );
        assert!(
            mlir.contains("tensor<64xi1>"),
            "should have mask tensor type"
        );
    }
}
