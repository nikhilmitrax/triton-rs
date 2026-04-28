//! # triton-core
//!
//! Placeholder types and dummy functions for the Triton DSL.
//! These allow user-written kernel functions to type-check in Rust
//! while the `#[kernel]` and `#[device_fn]` proc-macros inspect the AST.

use std::marker::PhantomData;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Rem, Shl, Shr, Sub};

pub mod ir;

// ── Placeholder 16-bit float types ───────────────────────────────────

/// Placeholder IEEE half-precision float.
///
/// Exists only so that `Tensor<f16>` can appear in kernel signatures.
/// The proc-macro reads the generic parameter from the AST; this type
/// is represented as the same 16-bit payload that CUDA expects.
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct f16(pub u16);

/// Placeholder bfloat16.
///
/// Exists only so that `Tensor<bf16>` can appear in kernel signatures.
/// The proc-macro reads the generic parameter from the AST; this type
/// is represented as the same 16-bit payload that CUDA expects.
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct bf16(pub u16);

// ── Placeholder 8-bit float storage types ────────────────────────────

/// Placeholder FP8 E5M2 storage type.
///
/// Mirrors Python Triton's `tl.float8e5` and maps to MLIR `f8E5M2`.
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct float8e5(pub u8);

/// Placeholder FP8 E5M2 finite-only unsigned-zero storage type.
///
/// Mirrors Python Triton's `tl.float8e5b16` and maps to MLIR `f8E5M2FNUZ`.
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct float8e5b16(pub u8);

/// Placeholder FP8 E4M3 NVIDIA storage type.
///
/// Mirrors Python Triton's `tl.float8e4nv` and maps to MLIR `f8E4M3FN`.
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct float8e4nv(pub u8);

/// Placeholder FP8 E4M3 finite-only unsigned-zero storage type.
///
/// Mirrors Python Triton's `tl.float8e4b8` and maps to MLIR `f8E4M3FNUZ`.
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct float8e4b8(pub u8);

/// Placeholder legacy FP8 E4M3B11 storage type.
///
/// Mirrors Python Triton's `tl.float8e4b15` and maps to MLIR
/// `f8E4M3B11FNUZ`.
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct float8e4b15(pub u8);

// ── Tensor placeholder ───────────────────────────────────────────────

/// A placeholder tensor type, generic over its element type.
///
/// The default type parameter `T = f32` ensures backward compatibility
/// with existing code using bare `&Tensor`.
///
/// In the real implementation this would carry device pointer metadata,
/// dtype, shape, etc. For now it exists only to make user-written
/// kernel signatures compile.
#[derive(Debug, Clone, Copy)]
pub struct Tensor<T = f32>(PhantomData<T>);

/// A placeholder tensor descriptor / block pointer.
///
/// The proc-macro lowers values of this type to Triton tensor descriptor MLIR
/// (`!tt.tensordesc<...>`), which is the current upstream representation for
/// block-level memory accesses.
#[derive(Debug, Clone, Copy)]
pub struct TensorDescriptor<T = f32>(PhantomData<T>);

impl<T> Default for TensorDescriptor<T> {
    fn default() -> Self {
        TensorDescriptor(PhantomData)
    }
}

/// Placeholder trait for values that can seed a tensor descriptor.
pub trait TensorDescriptorBase<T> {}

impl<T> TensorDescriptorBase<T> for &Tensor<T> {}
impl<T> TensorDescriptorBase<T> for &mut Tensor<T> {}
impl<T> TensorDescriptorBase<T> for Tensor<T> {}

impl<T> Tensor<T> {
    /// Dummy expand_dims — inserts a size-1 dimension at the given axis.
    pub fn expand_dims(&self, _axis: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy splat — broadcasts to a tensor of the given size.
    pub fn splat(&self, _size: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy trans — transposes the tensor (reverses dimension order).
    ///
    /// Maps to `tt.trans` in MLIR.
    pub fn trans(&self) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy reshape — reinterprets the tensor with new dimensions.
    ///
    /// The product of the new dimensions must equal the product of the
    /// original dimensions. This is validated at compile time by the
    /// MLIR compiler.
    ///
    /// General form accepting any number of dimensions:
    /// ```ignore
    /// let matrix = flat_vec.reshape(&[16, 16]);
    /// let cube = flat_vec.reshape(&[4, 4, 16]);
    /// ```
    ///
    /// Maps to `tt.reshape` in MLIR.
    pub fn reshape(&self, _shape: &[i32]) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Convenience: reshape to a 1-D tensor.
    ///
    /// ```ignore
    /// let flat = matrix.reshape_to_1d(256);
    /// ```
    pub fn reshape_to_1d(&self, _d0: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Convenience: reshape to a 2-D tensor.
    ///
    /// ```ignore
    /// let matrix = flat_vec.reshape_to_2d(16, 16);
    /// ```
    pub fn reshape_to_2d(&self, _d0: i32, _d1: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Convenience: reshape to a 3-D tensor.
    ///
    /// ```ignore
    /// let cube = flat_vec.reshape_to_3d(4, 4, 16);
    /// ```
    pub fn reshape_to_3d(&self, _d0: i32, _d1: i32, _d2: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy permute — reorders dimensions of the tensor.
    ///
    /// The permutation must be a valid reordering of `0..ndim`.
    /// This is validated at compile time by the MLIR compiler.
    ///
    /// General form accepting any number of axes:
    /// ```ignore
    /// let transposed = matrix.permute(&[1, 0]);
    /// let reordered = cube.permute(&[2, 0, 1]);
    /// ```
    ///
    /// Maps to `tt.trans` with an explicit `order` attribute in MLIR.
    pub fn permute(&self, _order: &[i32]) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Convenience: permute a 2-D tensor.
    ///
    /// ```ignore
    /// let transposed = matrix.permute_2d(1, 0);
    /// ```
    pub fn permute_2d(&self, _d0: i32, _d1: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Convenience: permute a 3-D tensor.
    ///
    /// ```ignore
    /// let reordered = cube.permute_3d(2, 0, 1);
    /// ```
    pub fn permute_3d(&self, _d0: i32, _d1: i32, _d2: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy cast — converts element type from `T` to `U`.
    ///
    /// Maps to `arith.sitofp`, `arith.fptosi`, `arith.truncf`, or
    /// `arith.extf` depending on the source and target types.
    pub fn cast<U>(&self) -> Tensor<U> {
        Tensor(PhantomData)
    }
}

impl<T> Default for Tensor<T> {
    fn default() -> Self {
        Tensor(PhantomData)
    }
}

// ── Tensor arithmetic ────────────────────────────────────────────────

// &Tensor<T> + i32 → Tensor<T>  (pointer offset by int)
impl<T> Add<i32> for &Tensor<T> {
    type Output = Tensor<T>;
    fn add(self, _rhs: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// &Tensor<T> + Tensor<U> → Tensor<T>  (pointer offset by tensor of offsets / element-wise)
impl<T, U> Add<Tensor<U>> for &Tensor<T> {
    type Output = Tensor<T>;
    fn add(self, _rhs: Tensor<U>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// &Tensor<T> + usize → usize  (legacy compat)
impl<T> Add<usize> for &Tensor<T> {
    type Output = usize;
    fn add(self, rhs: usize) -> usize {
        rhs
    }
}

// &mut Tensor<T> + i32 → Tensor<T>
impl<T> Add<i32> for &mut Tensor<T> {
    type Output = Tensor<T>;
    fn add(self, _rhs: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// &mut Tensor<T> + Tensor<U> → Tensor<T>
impl<T, U> Add<Tensor<U>> for &mut Tensor<T> {
    type Output = Tensor<T>;
    fn add(self, _rhs: Tensor<U>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// &mut Tensor<T> + usize → usize  (legacy compat)
impl<T> Add<usize> for &mut Tensor<T> {
    type Output = usize;
    fn add(self, rhs: usize) -> usize {
        rhs
    }
}

// Tensor<T> + Tensor<U> → Tensor<T>  (element-wise / cross-type)
impl<T, U> Add<Tensor<U>> for Tensor<T> {
    type Output = Tensor<T>;
    fn add(self, _rhs: Tensor<U>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> + i32 → Tensor<T>
impl<T> Add<i32> for Tensor<T> {
    type Output = Tensor<T>;
    fn add(self, _rhs: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// i32 + Tensor<T> → Tensor<T>
impl<T> Add<Tensor<T>> for i32 {
    type Output = Tensor<T>;
    fn add(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> + f32 → Tensor<T>
impl<T> Add<f32> for Tensor<T> {
    type Output = Tensor<T>;
    fn add(self, _rhs: f32) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// f32 + Tensor<T> → Tensor<T>
impl<T> Add<Tensor<T>> for f32 {
    type Output = Tensor<T>;
    fn add(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> * i32 → Tensor<T>
impl<T> Mul<i32> for Tensor<T> {
    type Output = Tensor<T>;
    fn mul(self, _rhs: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// i32 * Tensor<T> → Tensor<T>
impl<T> Mul<Tensor<T>> for i32 {
    type Output = Tensor<T>;
    fn mul(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> * f32 → Tensor<T>
impl<T> Mul<f32> for Tensor<T> {
    type Output = Tensor<T>;
    fn mul(self, _rhs: f32) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// f32 * Tensor<T> → Tensor<T>
impl<T> Mul<Tensor<T>> for f32 {
    type Output = Tensor<T>;
    fn mul(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> * Tensor<T> → Tensor<T>
impl<T> Mul for Tensor<T> {
    type Output = Tensor<T>;
    fn mul(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> - Tensor<T> → Tensor<T>
impl<T> Sub for Tensor<T> {
    type Output = Tensor<T>;
    fn sub(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> / Tensor<T> → Tensor<T>
impl<T> Div for Tensor<T> {
    type Output = Tensor<T>;
    fn div(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> % Tensor<T> → Tensor<T>
impl<T> Rem for Tensor<T> {
    type Output = Tensor<T>;
    fn rem(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> & Tensor<T> → Tensor<T>
impl<T> BitAnd for Tensor<T> {
    type Output = Tensor<T>;
    fn bitand(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> | Tensor<T> → Tensor<T>
impl<T> BitOr for Tensor<T> {
    type Output = Tensor<T>;
    fn bitor(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> ^ Tensor<T> → Tensor<T>
impl<T> BitXor for Tensor<T> {
    type Output = Tensor<T>;
    fn bitxor(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> << Tensor<T> → Tensor<T>
impl<T> Shl for Tensor<T> {
    type Output = Tensor<T>;
    fn shl(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// Tensor<T> >> Tensor<T> → Tensor<T>
impl<T> Shr for Tensor<T> {
    type Output = Tensor<T>;
    fn shr(self, _rhs: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }
}

// ── Comparison ops (for mask generation) ─────────────────────────────

// Tensor<T> < i32  (and other comparisons)
impl<T> PartialEq<i32> for Tensor<T> {
    fn eq(&self, _other: &i32) -> bool {
        false
    }
}

impl<T> PartialOrd<i32> for Tensor<T> {
    fn partial_cmp(&self, _other: &i32) -> Option<std::cmp::Ordering> {
        Some(std::cmp::Ordering::Less)
    }
}

// Tensor<T> < f32  (and other comparisons with float scalars)
impl<T> PartialEq<f32> for Tensor<T> {
    fn eq(&self, _other: &f32) -> bool {
        false
    }
}

impl<T> PartialOrd<f32> for Tensor<T> {
    fn partial_cmp(&self, _other: &f32) -> Option<std::cmp::Ordering> {
        Some(std::cmp::Ordering::Less)
    }
}

// Tensor<T> < Tensor<T>  (tensor-tensor comparisons)
impl<T> PartialEq for Tensor<T> {
    fn eq(&self, _other: &Tensor<T>) -> bool {
        false
    }
}

impl<T> PartialOrd for Tensor<T> {
    fn partial_cmp(&self, _other: &Tensor<T>) -> Option<std::cmp::Ordering> {
        Some(std::cmp::Ordering::Less)
    }
}

// ── triton:: dummy functions ─────────────────────────────────────────

/// Dummy Triton intrinsic functions.
///
/// These mirror the `triton::` namespace used in user kernel code.
/// They do nothing at runtime — the proc-macro reads them from the AST.
pub mod triton {
    use super::{PhantomData, Tensor, TensorDescriptor, TensorDescriptorBase};

    /// Precision mode for f32 `dot` inputs.
    ///
    /// This maps to Triton MLIR's `inputPrecision` attribute on `tt.dot`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum InputPrecision {
        Tf32,
        Tf32x3,
        Ieee,
        Bf16x3,
        Bf16x6,
    }

    /// Returns a dummy program ID for the given axis.
    pub fn program_id(_axis: i32) -> i32 {
        0
    }

    /// Dummy load with mask.
    /// The mask is `bool` because `Tensor<T> < i32` returns `bool`
    /// via `PartialOrd`. The proc-macro handles actual i1 tensor
    /// semantics at the MLIR level.
    pub fn load_masked<T>(_ptr: Tensor<T>, _mask: bool) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy load (no mask).
    pub fn load<T>(_ptr: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy store with mask.
    /// The mask is `bool` because `Tensor<T> < i32` returns `bool`.
    pub fn store_masked<T>(_ptr: Tensor<T>, _val: Tensor<T>, _mask: bool) {}

    /// Dummy store (no mask).
    pub fn store<T>(_ptr: Tensor<T>, _val: Tensor<T>) {}

    /// Dummy tensor descriptor constructor.
    ///
    /// This mirrors modern Triton's `tl.make_tensor_descriptor`, the
    /// descriptor-based successor to `tl.make_block_ptr`.
    pub fn make_tensor_descriptor<T, B: TensorDescriptorBase<T>>(
        _base: B,
        _shape: &[i32],
        _strides: &[i64],
        _block_shape: &[i32],
    ) -> TensorDescriptor<T> {
        TensorDescriptor(PhantomData)
    }

    /// Dummy tensor descriptor load.
    ///
    /// Maps to `tt.descriptor_load` in MLIR and returns a block-shaped tensor.
    pub fn descriptor_load<T>(_desc: TensorDescriptor<T>, _offsets: &[i32]) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy tensor descriptor store.
    ///
    /// Maps to `tt.descriptor_store` in MLIR.
    pub fn descriptor_store<T>(_desc: TensorDescriptor<T>, _offsets: &[i32], _value: Tensor<T>) {}

    /// Dummy arange: creates a range [start, end).
    pub fn arange(_start: i32, _end: i32) -> Tensor<i32> {
        Tensor(PhantomData)
    }

    /// Dummy zeros: creates a zero-filled tensor of the given shape.
    ///
    /// The type parameter controls the element type. Defaults to f32.
    pub fn zeros<T>(_m: i32, _n: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy dot: matrix multiply a × b, accumulating into c.
    pub fn dot<T>(_a: Tensor<T>, _b: Tensor<T>, _c: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy dot with an explicit input precision mode.
    pub fn dot_with_input_precision<T>(
        _a: Tensor<T>,
        _b: Tensor<T>,
        _c: Tensor<T>,
        _input_precision: InputPrecision,
    ) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy range iterator for `for k in triton::range(start, end, step)`.
    pub fn range(_start: i32, _end: i32, _step: i32) -> std::ops::Range<i32> {
        0..0
    }

    /// Dummy exp: element-wise exponential.
    pub fn exp<T>(_x: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy log: element-wise natural logarithm.
    pub fn log<T>(_x: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy sqrt: element-wise square root.
    pub fn sqrt<T>(_x: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy sin: element-wise sine.
    pub fn sin<T>(_x: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy cos: element-wise cosine.
    pub fn cos<T>(_x: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy tanh: element-wise hyperbolic tangent.
    pub fn tanh<T>(_x: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy relu: element-wise rectified linear unit.
    ///
    /// Expanded by the proc-macro to `maximum(x, 0.0)`.
    pub fn relu<T>(_x: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy sigmoid: element-wise sigmoid activation.
    ///
    /// Expanded by the proc-macro to `1.0 / (1.0 + exp(-x))`.
    pub fn sigmoid<T>(_x: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy maximum: element-wise maximum of two tensors.
    pub fn maximum<T>(_a: Tensor<T>, _b: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy minimum: element-wise minimum of two tensors.
    pub fn minimum<T>(_a: Tensor<T>, _b: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy abs: element-wise absolute value.
    pub fn abs<T>(_x: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy floor_div: element-wise floor division.
    pub fn floor_div<T>(_a: Tensor<T>, _b: Tensor<T>) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy where: element-wise selection based on a condition mask.
    ///
    /// Named `where_` because `where` is a Rust keyword. The proc-macro
    /// matches on the AST string `"where"` regardless of the trailing `_`.
    ///
    /// Maps to `arith.select` in MLIR.
    ///
    /// Uses separate type params `T` and `U` so that the true branch
    /// can be `Tensor<f32>` while the false branch is a scalar `f32`
    /// literal — the walker auto-splats at the MLIR level.
    pub fn where_<T, U>(_condition: bool, _true_val: T, _false_val: U) -> T {
        unreachable!("triton::where_ is a DSL placeholder; it should never be called at runtime")
    }

    /// Dummy sum: reduces a tensor along the given axis by summation.
    ///
    /// Maps to `tt.reduce` with `arith.addf` (float) or `arith.addi` (int)
    /// as the combination operation in MLIR.
    pub fn sum<T>(_tensor: &Tensor<T>, _axis: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy max: reduces a tensor along the given axis by taking the maximum.
    ///
    /// Maps to `tt.reduce` with `arith.maximumf` (float) or `arith.maxsi` (int)
    /// as the combination operation in MLIR.
    pub fn max<T>(_tensor: &Tensor<T>, _axis: i32) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy atomic_add: atomically adds a value to the location pointed to.
    ///
    /// Maps to `tt.atomic_rmw fadd/add` in MLIR.
    /// The optional mask controls which lanes participate.
    pub fn atomic_add<T>(_ptr: Tensor<T>, _val: Tensor<T>, _mask: bool) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Dummy atomic_max: atomically computes the maximum at the location pointed to.
    ///
    /// Maps to `tt.atomic_rmw max` in MLIR.
    /// The optional mask controls which lanes participate.
    pub fn atomic_max<T>(_ptr: Tensor<T>, _val: Tensor<T>, _mask: bool) -> Tensor<T> {
        Tensor(PhantomData)
    }

    /// Explicit memory barrier — synchronizes all threads in the block.
    ///
    /// Maps directly to `gpu.barrier` in MLIR. Use this to enforce
    /// memory access ordering across threads when writing complex
    /// shared-memory loops where automatic MLIR synchronization
    /// passes might fall short.
    ///
    /// Equivalent to `tl.debug_barrier()` in Python Triton.
    pub fn debug_barrier() {}
}
