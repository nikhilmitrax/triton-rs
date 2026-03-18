//! Custom error types for the compiler cache layer.

/// Errors that can occur when compiling or retrieving a cached kernel.
#[derive(Debug, thiserror::Error)]
pub enum TritonCompileError {
    /// The underlying Triton C++ compiler reported a failure.
    #[error("Triton compilation failed: {0}")]
    CompilationFailed(String),

    /// The FFI call panicked or was otherwise unrecoverable.
    #[error("FFI panic during compilation: {0}")]
    FfiPanic(String),

    /// The compiler succeeded but returned an empty PTX string,
    /// which indicates a silent failure in the lowering pipeline.
    #[error("Compiler returned empty PTX")]
    EmptyPtx,

    /// The internal cache lock was poisoned by a panicking thread.
    #[error("Cache lock poisoned: {0}")]
    LockPoisoned(String),
}
