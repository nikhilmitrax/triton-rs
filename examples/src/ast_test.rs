use triton_core::Tensor;
use triton_core::triton;
use triton_dsl_macro::{device_fn, kernel};

// Instead of `triton_module!`, we directly declare it as a standalone `#[device_fn]`
#[device_fn]
pub fn fast_exp(x: &Tensor<f32>) -> Tensor<f32> {
    let _unused = *x + 1.0;
    triton::exp(*x)
}

#[kernel]
pub fn my_kernel(x: &Tensor<f32>) {
    let mut accumulator = fast_exp(x);

    for i in 0..10 {
        if i < 5 {
            accumulator = accumulator + 1.0;
        } else {
            accumulator = accumulator + 2.0;
        }
    }
}

fn main() {
    // 1. Validate `#[device_fn]`
    use triton_core::ir::DeviceFnProvider;
    let func_ast = __triton_ir_fast_exp::get_triton_ir();
    assert_eq!(func_ast.name, "fast_exp");

    // 2. Validate `#[kernel]` which pulls in its dependencies automatically!
    let kernel_ast = my_kernelLauncher::compile();

    println!("========== KERNEL AST ==========");
    println!("{:#?}", kernel_ast);
    println!("================================");

    assert_eq!(kernel_ast.name, "my_kernel");
    assert_eq!(kernel_ast.dependencies.len(), 1);
    assert_eq!(kernel_ast.dependencies[0].name, "fast_exp");

    // 3. Validate MLIR Mapping directly
    let compiler = triton_backend::ir_compiler::MlirCompiler::new();
    let mlir_code = compiler.compile(&kernel_ast);

    println!("========== KERNEL MLIR ==========");
    println!("{}", mlir_code);
    println!("=================================");

    assert!(mlir_code.contains("scf.for"));
    assert!(mlir_code.contains("scf.if"));
}
