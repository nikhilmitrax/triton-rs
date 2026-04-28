//! Triton IR generic AST representation.
//!
//! This module defines the structural components of the Triton programming model
//! that our procedural macros will generate at compile-time to be consumed by
//! the JIT engine at runtime.

/// A compile-time constant (`constexpr`) parameter.
///
/// Represents a Rust `const` generic on the kernel function, e.g.
/// `fn my_kernel<const BLOCK_SIZE: i32>(...)`. The value is baked into
/// the generated MLIR via Rust's monomorphization.
#[derive(Debug, Clone)]
pub struct ConstExpr {
    pub name: String,
    pub ty: Type,
}

/// A top-level Triton Kernel.
#[derive(Debug, Clone)]
pub struct KernelAST {
    pub name: String,
    pub constexprs: Vec<ConstExpr>,
    pub args: Vec<Arg>,
    pub body: Vec<Statement>,
    pub dependencies: Vec<FunctionAST>,
}

/// A device-only Triton function `#[device_fn]`
#[derive(Debug, Clone)]
pub struct FunctionAST {
    pub name: String,
    pub args: Vec<Arg>,
    pub body: Vec<Statement>,
    pub dependencies: Vec<FunctionAST>,
}

/// An argument to a kernel or device function.
#[derive(Debug, Clone)]
pub struct Arg {
    pub name: String,
    pub ty: Type,
}

/// Source location for Rust DSL code that produced an IR statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLocation {
    pub file: String,
    pub line: usize,
    pub column: usize,
}

/// A statement in the Triton AST.
#[derive(Debug, Clone)]
pub enum Statement {
    Let(String, Expr, Option<Type>),
    Assign(String, Expr),
    Expr(Expr),
    Return(Option<Expr>),
    If(Expr, Vec<Statement>, Vec<Statement>),
    For(String, Box<Expr>, Vec<Statement>),
    While(Expr, Vec<Statement>),
    WithSourceLocation(Box<Statement>, SourceLocation),
}

/// An expression block or terminal node in the Triton AST.
#[derive(Debug, Clone)]
pub enum Expr {
    Var(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Call(String, Vec<Expr>),
    // Standard Rust operations (x + y, x < y, etc.)
    BinaryOp(Op, Box<Expr>, Box<Expr>),
    // Method calls: receiver.method(args) — e.g. tensor.expand_dims(1), tensor.trans()
    MethodCall(Box<Expr>, String, Vec<Expr>),
}

/// Supported binary operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Neq,
    Lt,
    Lte,
    Gt,
    Gte,
}

/// Supported internal Triton types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Void, // For empty returns
    I1,
    I32,
    I64,
    F16,
    BF16,
    F8E5M2,
    F8E5M2FNUZ,
    F8E4M3FN,
    F8E4M3FNUZ,
    F8E4M3B11FNUZ,
    F32,
    F64,
    Ptr(Box<Type>, u32), // Box<Type>, addr_space
    Tensor(Vec<usize>, Box<Type>),
    TensorDesc(Vec<usize>, Box<Type>),
}

/// A trait that allows runtime extraction of the AST from a device function.
/// `#[device_fn]` expands to a struct implementing this.
pub trait DeviceFnProvider {
    fn get_triton_ir() -> FunctionAST;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ast_construction() {
        let ast = FunctionAST {
            name: "test_fn".into(),
            args: vec![Arg {
                name: "x".into(),
                ty: Type::I32,
            }],
            body: vec![
                Statement::Let(
                    "y".into(),
                    Expr::BinaryOp(
                        Op::Add,
                        Box::new(Expr::Var("x".into())),
                        Box::new(Expr::Int(1)),
                    ),
                    None,
                ),
                Statement::Return(Some(Expr::Var("y".into()))),
            ],
            dependencies: vec![],
        };

        let dbg_str = format!("{:#?}", ast);
        assert!(dbg_str.contains("test_fn"));
    }
}
