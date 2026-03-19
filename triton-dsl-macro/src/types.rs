//! # types
//!
//! Internal type system and symbol table for the Triton DSL semantic layer.
//!
//! MLIR is strictly typed and uses Static Single Assignment (SSA).
//! This module tracks variable types and their current SSA string
//! representations across the entire function parsing process.

use std::collections::HashMap;
use std::fmt;

// ── Triton Type System ───────────────────────────────────────────────

/// The type universe for the Triton DSL.
///
/// Every value flowing through the MLIR generation pipeline has a
/// `TritonType`. The `Display` implementation emits valid MLIR type
/// strings that can be pasted directly into `.mlir` text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TritonType {
    /// 32-bit IEEE 754 floating point (`f32`).
    F32,
    /// 16-bit IEEE 754 floating point (`f16`).
    F16,
    /// Signed 32-bit integer (`i32`).
    I32,
    /// Unsigned 32-bit integer — MLIR represents this as `i32` (signedness
    /// is encoded in the operations, not the type).
    U32,
    /// 1-bit integer / boolean (`i1`). Result type of comparison operations.
    I1,
    /// Unit / void type — used for functions with no return value.
    Void,
    /// MLIR `index` type — used for loop bounds and induction variables.
    Index,
    /// Pointer into GPU memory, e.g. `!tt.ptr<f32>`.
    Ptr(Box<TritonType>),
    /// Dense tensor with a static shape, e.g. `tensor<128xf32>` or
    /// `tensor<64x128xi32>`.
    Tensor(Vec<usize>, Box<TritonType>),
}

impl fmt::Display for TritonType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TritonType::F32 => write!(f, "f32"),
            TritonType::F16 => write!(f, "f16"),
            TritonType::I32 => write!(f, "i32"),
            TritonType::U32 => write!(f, "i32"), // MLIR has no unsigned integer types
            TritonType::I1 => write!(f, "i1"),
            TritonType::Void => write!(f, "()"),
            TritonType::Index => write!(f, "index"),
            TritonType::Ptr(inner) => write!(f, "!tt.ptr<{}>", inner),
            TritonType::Tensor(shape, elem_ty) => {
                write!(f, "tensor<")?;
                for dim in shape {
                    write!(f, "{}x", dim)?;
                }
                write!(f, "{}>", elem_ty)
            }
        }
    }
}

// ── Type helper functions ────────────────────────────────────────────

impl TritonType {
    /// Returns `true` if this is a scalar (non-tensor, non-void) type.
    pub fn is_scalar(&self) -> bool {
        !matches!(self, TritonType::Tensor(..) | TritonType::Void)
    }

    /// Returns `true` if this is a tensor type.
    pub fn is_tensor(&self) -> bool {
        matches!(self, TritonType::Tensor(..))
    }

    /// Returns `true` if this is a pointer type.
    pub fn is_ptr(&self) -> bool {
        matches!(self, TritonType::Ptr(_))
    }

    /// Returns `true` if this is a float type, looking through tensor wrappers.
    pub fn is_float_elem(&self) -> bool {
        match self {
            TritonType::F32 | TritonType::F16 => true,
            TritonType::Tensor(_, elem) => elem.is_float_elem(),
            _ => false,
        }
    }

    /// Convert this type to its boolean-result counterpart.
    ///
    /// Used for comparison operations where the result has the same
    /// shape but `i1` element type:
    /// - Scalar → `I1`
    /// - `Tensor(shape, _)` → `Tensor(shape, I1)`
    pub fn to_i1_result(&self) -> TritonType {
        match self {
            TritonType::Tensor(shape, _) => {
                TritonType::Tensor(shape.clone(), Box::new(TritonType::I1))
            }
            _ => TritonType::I1,
        }
    }

    /// Extract the shape from a tensor type. Returns `None` for scalars.
    pub fn tensor_shape(&self) -> Option<&Vec<usize>> {
        match self {
            TritonType::Tensor(shape, _) => Some(shape),
            _ => None,
        }
    }

    /// Extract the element type. For tensors, returns the inner element.
    /// For scalars/ptrs, returns a clone of self.
    pub fn elem_type(&self) -> TritonType {
        match self {
            TritonType::Tensor(_, elem) => *elem.clone(),
            other => other.clone(),
        }
    }

    /// Compute the result type of a reduction along `axis`.
    ///
    /// Removes the dimension at `axis` from the tensor's shape:
    /// - `tensor<64x32xf32>` axis 1 → `tensor<64xf32>`
    /// - `tensor<64xf32>` axis 0 → `f32` (scalar)
    ///
    /// Returns `Err` if the type is not a tensor or if `axis` is out of range.
    pub fn reduce_dim(&self, axis: usize) -> Result<TritonType, String> {
        match self {
            TritonType::Tensor(shape, elem) => {
                if axis >= shape.len() {
                    return Err(format!(
                        "reduce_dim: axis {} out of range for shape {:?}",
                        axis, shape
                    ));
                }
                let mut new_shape = shape.clone();
                new_shape.remove(axis);
                if new_shape.is_empty() {
                    // 1-D tensor reduced → scalar element type
                    Ok(*elem.clone())
                } else {
                    Ok(TritonType::Tensor(new_shape, elem.clone()))
                }
            }
            other => Err(format!(
                "reduce_dim: expected Tensor, got {}",
                other
            )),
        }
    }

    /// Unwrap `Ptr(inner)` → `inner`. Returns `I32` fallback for non-ptrs.
    pub fn unwrap_ptr_elem(&self) -> TritonType {
        match self {
            TritonType::Ptr(inner) => *inner.clone(),
            _ => TritonType::I32,
        }
    }
}

/// NumPy-style shape broadcasting.
///
/// Returns the broadcast-compatible output shape, or `None` if shapes
/// are incompatible.
///
/// Examples:
/// - `[64, 1]` + `[1, 32]` → `Some([64, 32])`
/// - `[64]` + `[64]` → `Some([64])`
/// - `[64]` + `[32]` → `None`
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let max_rank = a.len().max(b.len());
    let mut result = Vec::with_capacity(max_rank);

    // Pad shorter shape with 1s on the left
    let a_padded: Vec<usize> = {
        let mut v = vec![1usize; max_rank - a.len()];
        v.extend_from_slice(a);
        v
    };
    let b_padded: Vec<usize> = {
        let mut v = vec![1usize; max_rank - b.len()];
        v.extend_from_slice(b);
        v
    };

    for (da, db) in a_padded.iter().zip(b_padded.iter()) {
        if da == db {
            result.push(*da);
        } else if *da == 1 {
            result.push(*db);
        } else if *db == 1 {
            result.push(*da);
        } else {
            return None; // Incompatible
        }
    }

    Some(result)
}


// ── SSA Variable ─────────────────────────────────────────────────────

/// A variable binding in the symbol table.
///
/// Holds the SSA identifier (e.g. `%4`) and the Triton type of the
/// value it names.
#[derive(Debug, Clone)]
pub struct SsaVar {
    /// The MLIR SSA name, e.g. `"%0"`, `"%arg0"`.
    pub id: String,
    /// The type of this SSA value.
    pub ty: TritonType,
}

// ── Symbol Table ─────────────────────────────────────────────────────

/// A scoped symbol table with a globally incrementing SSA counter.
///
/// Scopes are stored as a `Vec` of `HashMap`s; pushing a new scope
/// appends to the end, and lookups walk from the innermost (last)
/// scope outward.
///
/// The SSA counter is shared across all scopes so that IDs like `%0`,
/// `%1`, … are strictly monotonic over the entire function, as MLIR
/// requires.
pub struct SymbolTable {
    /// Stack of scopes — the last element is the innermost (current).
    scopes: Vec<HashMap<String, SsaVar>>,
    /// Global counter for the next SSA id (`%0`, `%1`, …).
    next_id: usize,
}

impl SymbolTable {
    /// Create a new `SymbolTable` with a single (root) scope.
    pub fn new() -> Self {
        Self {
            scopes: vec![HashMap::new()],
            next_id: 0,
        }
    }

    // ── Scope management ─────────────────────────────────────────────

    /// Push a new (empty) scope onto the stack.
    ///
    /// Used when entering a nested block (e.g. an `if` / `else` / loop).
    pub fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    /// Pop the innermost scope off the stack.
    ///
    /// # Panics
    ///
    /// Panics if called when only the root scope remains.
    pub fn pop_scope(&mut self) {
        assert!(
            self.scopes.len() > 1,
            "cannot pop the root scope of the symbol table"
        );
        self.scopes.pop();
    }

    // ── Variable declaration ─────────────────────────────────────────

    /// Declare a new variable in the **current** (innermost) scope.
    ///
    /// Generates the next monotonic SSA id (e.g. `%4`), stores the
    /// binding `name → SsaVar { id, ty }`, and returns the SSA id.
    pub fn declare_var(&mut self, name: &str, ty: TritonType) -> String {
        let id = format!("%{}", self.next_id);
        self.next_id += 1;

        let var = SsaVar {
            id: id.clone(),
            ty,
        };

        self.scopes
            .last_mut()
            .expect("scope stack is empty")
            .insert(name.to_string(), var);

        id
    }

    // ── Variable lookup ──────────────────────────────────────────────

    /// Look up a variable by its Rust name, searching from the
    /// innermost scope outward.
    ///
    /// Returns `None` if the name is not bound in any scope.
    pub fn lookup_var(&self, name: &str) -> Option<SsaVar> {
        // Walk scopes from innermost (last) to outermost (first).
        for scope in self.scopes.iter().rev() {
            if let Some(var) = scope.get(name) {
                return Some(var.clone());
            }
        }
        None
    }

    // ── SSA id generation (standalone) ───────────────────────────────

    /// Allocate the next SSA id **without** binding it to a name.
    ///
    /// Useful for anonymous temporaries that are only referenced
    /// inline (e.g. intermediate `arith.addi` results).
    pub fn next_ssa(&mut self) -> String {
        let id = format!("%{}", self.next_id);
        self.next_id += 1;
        id
    }

    /// Insert a pre-existing SSA binding into the current scope.
    ///
    /// This is used for function arguments that have a fixed SSA name
    /// (e.g. `%arg0`) rather than an auto-generated one.
    pub fn insert_var(&mut self, name: &str, id: String, ty: TritonType) {
        let var = SsaVar { id, ty };
        self.scopes
            .last_mut()
            .expect("scope stack is empty")
            .insert(name.to_string(), var);
    }

    /// Return the current value of the SSA counter (next id to be
    /// allocated). Useful for diagnostics only.
    pub fn current_counter(&self) -> usize {
        self.next_id
    }

    /// Return the current scope depth (1 = root scope only).
    pub fn depth(&self) -> usize {
        self.scopes.len()
    }
}

impl Default for SymbolTable {
    fn default() -> Self {
        Self::new()
    }
}

// ═════════════════════════════════════════════════════════════════════
// Tests
// ═════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    // ── TritonType Display ───────────────────────────────────────────

    #[test]
    fn display_scalar_types() {
        assert_eq!(TritonType::F32.to_string(), "f32");
        assert_eq!(TritonType::F16.to_string(), "f16");
        assert_eq!(TritonType::I32.to_string(), "i32");
        assert_eq!(TritonType::U32.to_string(), "i32"); // unsigned → i32 in MLIR
        assert_eq!(TritonType::I1.to_string(), "i1");
        assert_eq!(TritonType::Void.to_string(), "()");
    }

    #[test]
    fn display_ptr_type() {
        let ptr_f32 = TritonType::Ptr(Box::new(TritonType::F32));
        assert_eq!(ptr_f32.to_string(), "!tt.ptr<f32>");

        let ptr_i32 = TritonType::Ptr(Box::new(TritonType::I32));
        assert_eq!(ptr_i32.to_string(), "!tt.ptr<i32>");

        // Nested pointer: !tt.ptr<!tt.ptr<f16>>
        let ptr_ptr_f16 = TritonType::Ptr(Box::new(TritonType::Ptr(Box::new(TritonType::F16))));
        assert_eq!(ptr_ptr_f16.to_string(), "!tt.ptr<!tt.ptr<f16>>");
    }

    #[test]
    fn display_tensor_1d() {
        let t = TritonType::Tensor(vec![128], Box::new(TritonType::F32));
        assert_eq!(t.to_string(), "tensor<128xf32>");
    }

    #[test]
    fn display_tensor_2d() {
        let t = TritonType::Tensor(vec![64, 128], Box::new(TritonType::I32));
        assert_eq!(t.to_string(), "tensor<64x128xi32>");
    }

    #[test]
    fn display_tensor_of_ptrs() {
        let t = TritonType::Tensor(
            vec![256],
            Box::new(TritonType::Ptr(Box::new(TritonType::F32))),
        );
        assert_eq!(t.to_string(), "tensor<256x!tt.ptr<f32>>");
    }

    // ── SymbolTable basics ───────────────────────────────────────────

    #[test]
    fn declare_and_lookup() {
        let mut st = SymbolTable::new();
        let id = st.declare_var("x", TritonType::I32);
        assert_eq!(id, "%0");

        let var = st.lookup_var("x").expect("x should be in scope");
        assert_eq!(var.id, "%0");
        assert_eq!(var.ty, TritonType::I32);
    }

    #[test]
    fn ssa_ids_strictly_increment() {
        let mut st = SymbolTable::new();
        assert_eq!(st.declare_var("a", TritonType::F32), "%0");
        assert_eq!(st.declare_var("b", TritonType::F32), "%1");
        assert_eq!(st.declare_var("c", TritonType::I32), "%2");
        assert_eq!(st.next_ssa(), "%3");
        assert_eq!(st.declare_var("d", TritonType::F16), "%4");
    }

    #[test]
    fn lookup_returns_none_for_unknown() {
        let st = SymbolTable::new();
        assert!(st.lookup_var("nonexistent").is_none());
    }

    // ── Scoping ──────────────────────────────────────────────────────

    #[test]
    fn nested_scope_shadows() {
        let mut st = SymbolTable::new();
        st.declare_var("x", TritonType::I32); // %0 in root

        st.push_scope();
        st.declare_var("x", TritonType::F32); // %1 in inner, shadows root

        let var = st.lookup_var("x").unwrap();
        assert_eq!(var.id, "%1");
        assert_eq!(var.ty, TritonType::F32);

        st.pop_scope();

        // After popping, the root binding is visible again.
        let var = st.lookup_var("x").unwrap();
        assert_eq!(var.id, "%0");
        assert_eq!(var.ty, TritonType::I32);
    }

    #[test]
    fn inner_scope_sees_outer_variables() {
        let mut st = SymbolTable::new();
        st.declare_var("outer_var", TritonType::F32); // %0

        st.push_scope();
        // Inner scope should still see the outer variable.
        let var = st.lookup_var("outer_var").unwrap();
        assert_eq!(var.id, "%0");

        st.pop_scope();
    }

    #[test]
    fn ssa_counter_survives_scope_changes() {
        let mut st = SymbolTable::new();
        assert_eq!(st.declare_var("a", TritonType::I32), "%0");

        st.push_scope();
        assert_eq!(st.declare_var("b", TritonType::I32), "%1");
        st.pop_scope();

        // Counter should keep incrementing even after popping.
        assert_eq!(st.declare_var("c", TritonType::I32), "%2");
    }

    #[test]
    #[should_panic(expected = "cannot pop the root scope")]
    fn pop_root_scope_panics() {
        let mut st = SymbolTable::new();
        st.pop_scope(); // only root scope — should panic
    }

    // ── insert_var (for function args) ───────────────────────────────

    #[test]
    fn insert_pre_existing_arg() {
        let mut st = SymbolTable::new();
        let ptr_ty = TritonType::Ptr(Box::new(TritonType::F32));
        st.insert_var("a", "%arg0".to_string(), ptr_ty.clone());

        let var = st.lookup_var("a").unwrap();
        assert_eq!(var.id, "%arg0");
        assert_eq!(var.ty, ptr_ty);
    }

    #[test]
    fn insert_does_not_advance_counter() {
        let mut st = SymbolTable::new();
        st.insert_var("a", "%arg0".to_string(), TritonType::I32);
        // Counter should still be 0 since insert_var doesn't consume one.
        assert_eq!(st.declare_var("x", TritonType::I32), "%0");
    }

    // ── Type equality / clone ────────────────────────────────────────

    #[test]
    fn triton_type_equality() {
        let a = TritonType::Tensor(vec![128], Box::new(TritonType::F32));
        let b = TritonType::Tensor(vec![128], Box::new(TritonType::F32));
        assert_eq!(a, b);

        let c = TritonType::Tensor(vec![256], Box::new(TritonType::F32));
        assert_ne!(a, c);
    }

    // ── Depth helper ─────────────────────────────────────────────────

    #[test]
    fn depth_tracking() {
        let mut st = SymbolTable::new();
        assert_eq!(st.depth(), 1);

        st.push_scope();
        assert_eq!(st.depth(), 2);

        st.push_scope();
        assert_eq!(st.depth(), 3);

        st.pop_scope();
        assert_eq!(st.depth(), 2);

        st.pop_scope();
        assert_eq!(st.depth(), 1);
    }

    // ── I1 / boolean type ────────────────────────────────────────────

    #[test]
    fn display_i1_type() {
        assert_eq!(TritonType::I1.to_string(), "i1");
    }

    #[test]
    fn display_tensor_of_i1() {
        let t = TritonType::Tensor(vec![64], Box::new(TritonType::I1));
        assert_eq!(t.to_string(), "tensor<64xi1>");
    }

    #[test]
    fn display_tensor_2d_of_i1() {
        let t = TritonType::Tensor(vec![64, 128], Box::new(TritonType::I1));
        assert_eq!(t.to_string(), "tensor<64x128xi1>");
    }

    #[test]
    fn to_i1_result_scalar() {
        assert_eq!(TritonType::I32.to_i1_result(), TritonType::I1);
        assert_eq!(TritonType::F32.to_i1_result(), TritonType::I1);
    }

    #[test]
    fn to_i1_result_tensor() {
        let t = TritonType::Tensor(vec![64], Box::new(TritonType::I32));
        assert_eq!(
            t.to_i1_result(),
            TritonType::Tensor(vec![64], Box::new(TritonType::I1))
        );
    }

    // ── reduce_dim ──────────────────────────────────────────────────

    #[test]
    fn reduce_dim_2d_axis0() {
        let t = TritonType::Tensor(vec![64, 32], Box::new(TritonType::F32));
        assert_eq!(
            t.reduce_dim(0).unwrap(),
            TritonType::Tensor(vec![32], Box::new(TritonType::F32)),
        );
    }

    #[test]
    fn reduce_dim_2d_axis1() {
        let t = TritonType::Tensor(vec![64, 32], Box::new(TritonType::F32));
        assert_eq!(
            t.reduce_dim(1).unwrap(),
            TritonType::Tensor(vec![64], Box::new(TritonType::F32)),
        );
    }

    #[test]
    fn reduce_dim_1d_to_scalar() {
        let t = TritonType::Tensor(vec![64], Box::new(TritonType::F32));
        assert_eq!(t.reduce_dim(0).unwrap(), TritonType::F32);
    }

    #[test]
    fn reduce_dim_out_of_range() {
        let t = TritonType::Tensor(vec![64, 32], Box::new(TritonType::F32));
        assert!(t.reduce_dim(5).is_err());
    }

    #[test]
    fn reduce_dim_not_tensor() {
        assert!(TritonType::F32.reduce_dim(0).is_err());
    }
}
