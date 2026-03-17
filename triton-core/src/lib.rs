//! # triton-core
//!
//! Placeholder types and dummy functions for the Triton DSL.
//! These allow user-written kernel functions to type-check in Rust
//! while the `#[triton_kernel]` proc-macro inspects the AST.

use std::ops::{Add, Mul, Sub};

// ── Tensor placeholder ───────────────────────────────────────────────

/// A placeholder tensor type.
///
/// In the real implementation this would carry device pointer metadata,
/// dtype, shape, etc. For now it exists only to make user-written
/// kernel signatures compile.
#[derive(Debug, Clone, Copy)]
pub struct Tensor;

impl Tensor {
    /// Dummy expand_dims — inserts a size-1 dimension at the given axis.
    pub fn expand_dims(&self, _axis: i32) -> Tensor {
        Tensor
    }

    /// Dummy splat — broadcasts to a tensor of the given size.
    pub fn splat(&self, _size: i32) -> Tensor {
        Tensor
    }
}

// ── Tensor arithmetic ────────────────────────────────────────────────

// &Tensor + i32 → Tensor  (pointer offset by int)
impl Add<i32> for &Tensor {
    type Output = Tensor;
    fn add(self, _rhs: i32) -> Tensor { Tensor }
}

// &Tensor + Tensor → Tensor  (pointer offset by tensor of offsets)
impl Add<Tensor> for &Tensor {
    type Output = Tensor;
    fn add(self, _rhs: Tensor) -> Tensor { Tensor }
}

// &Tensor + usize → usize  (legacy compat)
impl Add<usize> for &Tensor {
    type Output = usize;
    fn add(self, rhs: usize) -> usize { rhs }
}

// &mut Tensor + i32 → Tensor
impl Add<i32> for &mut Tensor {
    type Output = Tensor;
    fn add(self, _rhs: i32) -> Tensor { Tensor }
}

// &mut Tensor + Tensor → Tensor
impl Add<Tensor> for &mut Tensor {
    type Output = Tensor;
    fn add(self, _rhs: Tensor) -> Tensor { Tensor }
}

// &mut Tensor + usize → usize  (legacy compat)
impl Add<usize> for &mut Tensor {
    type Output = usize;
    fn add(self, rhs: usize) -> usize { rhs }
}

// Tensor + Tensor → Tensor  (element-wise)
impl Add for Tensor {
    type Output = Tensor;
    fn add(self, _rhs: Tensor) -> Tensor { Tensor }
}

// Tensor + i32 → Tensor
impl Add<i32> for Tensor {
    type Output = Tensor;
    fn add(self, _rhs: i32) -> Tensor { Tensor }
}

// i32 + Tensor → Tensor
impl Add<Tensor> for i32 {
    type Output = Tensor;
    fn add(self, _rhs: Tensor) -> Tensor { Tensor }
}

// Tensor * i32 → Tensor
impl Mul<i32> for Tensor {
    type Output = Tensor;
    fn mul(self, _rhs: i32) -> Tensor { Tensor }
}

// i32 * Tensor → Tensor
impl Mul<Tensor> for i32 {
    type Output = Tensor;
    fn mul(self, _rhs: Tensor) -> Tensor { Tensor }
}

// Tensor * Tensor → Tensor
impl Mul for Tensor {
    type Output = Tensor;
    fn mul(self, _rhs: Tensor) -> Tensor { Tensor }
}

// Tensor - Tensor → Tensor
impl Sub for Tensor {
    type Output = Tensor;
    fn sub(self, _rhs: Tensor) -> Tensor { Tensor }
}

// ── triton:: dummy functions ─────────────────────────────────────────

/// Dummy Triton intrinsic functions.
///
/// These mirror the `triton::` namespace used in user kernel code.
/// They do nothing at runtime — the proc-macro reads them from the AST.
pub mod triton {
    use super::Tensor;

    /// Returns a dummy program ID for the given axis.
    pub fn program_id(_axis: i32) -> i32 {
        0
    }

    /// Dummy load with mask.
    pub fn load_masked(_ptr: Tensor, _mask: Tensor) -> Tensor {
        Tensor
    }

    /// Dummy load (no mask).
    pub fn load(_ptr: Tensor) -> Tensor {
        Tensor
    }

    /// Dummy store with mask.
    pub fn store_masked(_ptr: Tensor, _val: Tensor, _mask: Tensor) {}

    /// Dummy store (no mask).
    pub fn store(_ptr: Tensor, _val: Tensor) {}

    /// Dummy arange: creates a range [start, end).
    pub fn arange(_start: i32, _end: i32) -> Tensor {
        Tensor
    }

    /// Dummy zeros: creates a zero-filled tensor of the given shape.
    pub fn zeros(_m: i32, _n: i32) -> Tensor {
        Tensor
    }

    /// Dummy dot: matrix multiply a × b, accumulating into c.
    pub fn dot(_a: Tensor, _b: Tensor, _c: Tensor) -> Tensor {
        Tensor
    }

    /// Dummy range iterator for `for k in triton::range(start, end, step)`.
    pub fn range(_start: i32, _end: i32, _step: i32) -> std::ops::Range<i32> {
        0..0
    }
}

