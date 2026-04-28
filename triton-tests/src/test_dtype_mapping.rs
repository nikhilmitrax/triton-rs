//! Compile-only dtype mapping tests for kernel signatures.

use triton_core::ir::Type;
use triton_core::{
    bf16, f16, float8e4b15, float8e4b8, float8e4nv, float8e5, float8e5b16, triton, Tensor,
};
use triton_dsl_macro::kernel;

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_dtype_signature(
    x_f16: &Tensor<f16>,
    x_bf16: &Tensor<bf16>,
    x_f8e5: &Tensor<float8e5>,
    x_f8e5b16: &Tensor<float8e5b16>,
    x_f8e4nv: &Tensor<float8e4nv>,
    x_f8e4b8: &Tensor<float8e4b8>,
    x_f8e4b15: &Tensor<float8e4b15>,
    x_f64: &Tensor<f64>,
    scalar_i64: i64,
    scalar_f64: f64,
) {
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_cast_f32_to_fp8<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out_f8e5: &mut Tensor<float8e5>,
    out_f8e5b16: &mut Tensor<float8e5b16>,
    out_f8e4nv: &mut Tensor<float8e4nv>,
    out_f8e4b8: &mut Tensor<float8e4b8>,
    out_f8e4b15: &mut Tensor<float8e4b15>,
) {
    let offsets = triton::arange(0, BLOCK_SIZE);
    let x_val = triton::load(x + offsets);
    triton::store(out_f8e5 + offsets, x_val.cast::<float8e5>());
    triton::store(out_f8e5b16 + offsets, x_val.cast::<float8e5b16>());
    triton::store(out_f8e4nv + offsets, x_val.cast::<float8e4nv>());
    triton::store(out_f8e4b8 + offsets, x_val.cast::<float8e4b8>());
    triton::store(out_f8e4b15 + offsets, x_val.cast::<float8e4b15>());
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_cast_f32_to_native_fp8<const BLOCK_SIZE: i32>(
    x: &Tensor<f32>,
    out_f8e5: &mut Tensor<float8e5>,
    out_f8e5b16: &mut Tensor<float8e5b16>,
    out_f8e4nv: &mut Tensor<float8e4nv>,
    out_f8e4b8: &mut Tensor<float8e4b8>,
) {
    let offsets = triton::arange(0, BLOCK_SIZE);
    let x_val = triton::load(x + offsets);
    triton::store(out_f8e5 + offsets, x_val.cast::<float8e5>());
    triton::store(out_f8e5b16 + offsets, x_val.cast::<float8e5b16>());
    triton::store(out_f8e4nv + offsets, x_val.cast::<float8e4nv>());
    triton::store(out_f8e4b8 + offsets, x_val.cast::<float8e4b8>());
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_cast_fp8_to_f32<const BLOCK_SIZE: i32>(
    x_f8e5: &Tensor<float8e5>,
    x_f8e5b16: &Tensor<float8e5b16>,
    x_f8e4nv: &Tensor<float8e4nv>,
    x_f8e4b8: &Tensor<float8e4b8>,
    x_f8e4b15: &Tensor<float8e4b15>,
    out_f8e5: &mut Tensor<f32>,
    out_f8e5b16: &mut Tensor<f32>,
    out_f8e4nv: &mut Tensor<f32>,
    out_f8e4b8: &mut Tensor<f32>,
    out_f8e4b15: &mut Tensor<f32>,
) {
    let offsets = triton::arange(0, BLOCK_SIZE);
    let x_e5 = triton::load(x_f8e5 + offsets);
    let x_e5b16 = triton::load(x_f8e5b16 + offsets);
    let x_e4nv = triton::load(x_f8e4nv + offsets);
    let x_e4b8 = triton::load(x_f8e4b8 + offsets);
    let x_e4b15 = triton::load(x_f8e4b15 + offsets);
    triton::store(out_f8e5 + offsets, x_e5.cast::<f32>());
    triton::store(out_f8e5b16 + offsets, x_e5b16.cast::<f32>());
    triton::store(out_f8e4nv + offsets, x_e4nv.cast::<f32>());
    triton::store(out_f8e4b8 + offsets, x_e4b8.cast::<f32>());
    triton::store(out_f8e4b15 + offsets, x_e4b15.cast::<f32>());
}

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_cast_native_fp8_to_f32<const BLOCK_SIZE: i32>(
    x_f8e5: &Tensor<float8e5>,
    x_f8e5b16: &Tensor<float8e5b16>,
    x_f8e4nv: &Tensor<float8e4nv>,
    x_f8e4b8: &Tensor<float8e4b8>,
    out_f8e5: &mut Tensor<f32>,
    out_f8e5b16: &mut Tensor<f32>,
    out_f8e4nv: &mut Tensor<f32>,
    out_f8e4b8: &mut Tensor<f32>,
) {
    let offsets = triton::arange(0, BLOCK_SIZE);
    let x_e5 = triton::load(x_f8e5 + offsets);
    let x_e5b16 = triton::load(x_f8e5b16 + offsets);
    let x_e4nv = triton::load(x_f8e4nv + offsets);
    let x_e4b8 = triton::load(x_f8e4b8 + offsets);
    triton::store(out_f8e5 + offsets, x_e5.cast::<f32>());
    triton::store(out_f8e5b16 + offsets, x_e5b16.cast::<f32>());
    triton::store(out_f8e4nv + offsets, x_e4nv.cast::<f32>());
    triton::store(out_f8e4b8 + offsets, x_e4b8.cast::<f32>());
}

#[test]
fn test_kernel_signature_maps_supported_dtypes_to_ir() {
    let ast = kernel_dtype_signatureLauncher::compile();

    assert_eq!(
        ast.args[0].ty,
        Type::Ptr(Box::new(Type::F16), 1),
        "Tensor<f16> should map to a global f16 pointer"
    );
    assert_eq!(
        ast.args[1].ty,
        Type::Ptr(Box::new(Type::BF16), 1),
        "Tensor<bf16> should map to a global bf16 pointer"
    );
    assert_eq!(
        ast.args[2].ty,
        Type::Ptr(Box::new(Type::F8E5M2), 1),
        "Tensor<float8e5> should map to a global f8E5M2 pointer"
    );
    assert_eq!(
        ast.args[3].ty,
        Type::Ptr(Box::new(Type::F8E5M2FNUZ), 1),
        "Tensor<float8e5b16> should map to a global f8E5M2FNUZ pointer"
    );
    assert_eq!(
        ast.args[4].ty,
        Type::Ptr(Box::new(Type::F8E4M3FN), 1),
        "Tensor<float8e4nv> should map to a global f8E4M3FN pointer"
    );
    assert_eq!(
        ast.args[5].ty,
        Type::Ptr(Box::new(Type::F8E4M3FNUZ), 1),
        "Tensor<float8e4b8> should map to a global f8E4M3FNUZ pointer"
    );
    assert_eq!(
        ast.args[6].ty,
        Type::Ptr(Box::new(Type::F8E4M3B11FNUZ), 1),
        "Tensor<float8e4b15> should map to a global f8E4M3B11FNUZ pointer"
    );
    assert_eq!(
        ast.args[7].ty,
        Type::Ptr(Box::new(Type::F64), 1),
        "Tensor<f64> should map to a global f64 pointer"
    );
    assert_eq!(ast.args[8].ty, Type::I64);
    assert_eq!(ast.args[9].ty, Type::F64);
}

#[test]
fn test_kernel_signature_emits_supported_dtype_mlir() {
    let ast = kernel_dtype_signatureLauncher::compile();
    let mlir = triton_backend::ir_compiler::MlirCompiler::new().compile(&ast);

    assert!(
        mlir.contains("%arg0: !tt.ptr<f16, 1>"),
        "Expected f16 pointer in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("%arg1: !tt.ptr<bf16, 1>"),
        "Expected bf16 pointer in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("%arg2: !tt.ptr<f8E5M2, 1>"),
        "Expected f8E5M2 pointer in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("%arg3: !tt.ptr<f8E5M2FNUZ, 1>"),
        "Expected f8E5M2FNUZ pointer in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("%arg4: !tt.ptr<f8E4M3FN, 1>"),
        "Expected f8E4M3FN pointer in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("%arg5: !tt.ptr<f8E4M3FNUZ, 1>"),
        "Expected f8E4M3FNUZ pointer in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("%arg6: !tt.ptr<f8E4M3B11FNUZ, 1>"),
        "Expected f8E4M3B11FNUZ pointer in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("%arg7: !tt.ptr<f64, 1>"),
        "Expected f64 pointer in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("%arg8: i64"),
        "Expected i64 scalar in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("%arg9: f64"),
        "Expected f64 scalar in MLIR:\n{}",
        mlir
    );
}

#[test]
fn test_f32_to_fp8_casts_emit_fp_to_fp_mlir() {
    let ast = kernel_cast_f32_to_fp8Launcher::<16>::compile();
    let mlir = triton_backend::ir_compiler::MlirCompiler::new().compile(&ast);

    for mlir_ty in [
        "f8E5M2",
        "f8E5M2FNUZ",
        "f8E4M3FN",
        "f8E4M3FNUZ",
        "f8E4M3B11FNUZ",
    ] {
        assert!(
            mlir.contains(&format!("-> tensor<16x{}>", mlir_ty)),
            "Expected f32 -> {} cast target in MLIR:\n{}",
            mlir_ty,
            mlir
        );
    }

    assert_eq!(
        mlir.matches("tt.fp_to_fp").count(),
        5,
        "Expected one tt.fp_to_fp per FP8 cast:\n{}",
        mlir
    );
    assert_eq!(
        mlir.matches("rounding = rtne").count(),
        5,
        "Expected RTNE rounding on each f32 -> FP8 downcast:\n{}",
        mlir
    );
    assert!(
        !mlir.contains("arith.truncf"),
        "FP8 downcasts must not lower through arith.truncf:\n{}",
        mlir
    );

    let native_ast = kernel_cast_f32_to_native_fp8Launcher::<16>::compile();
    let native_mlir = triton_backend::ir_compiler::MlirCompiler::new().compile(&native_ast);
    triton_backend::validate_triton_mlir(&native_mlir)
        .expect("f32 -> FP8 cast MLIR should parse with the native Triton dialect parser");
}

#[test]
fn test_fp8_to_f32_casts_emit_fp_to_fp_mlir() {
    let ast = kernel_cast_fp8_to_f32Launcher::<16>::compile();
    let mlir = triton_backend::ir_compiler::MlirCompiler::new().compile(&ast);

    for mlir_ty in [
        "f8E5M2",
        "f8E5M2FNUZ",
        "f8E4M3FN",
        "f8E4M3FNUZ",
        "f8E4M3B11FNUZ",
    ] {
        assert!(
            mlir.contains(&format!("tensor<16x{}> -> tensor<16xf32>", mlir_ty)),
            "Expected {} -> f32 cast in MLIR:\n{}",
            mlir_ty,
            mlir
        );
    }

    assert_eq!(
        mlir.matches("tt.fp_to_fp").count(),
        5,
        "Expected one tt.fp_to_fp per FP8 cast:\n{}",
        mlir
    );
    assert!(
        !mlir.contains("rounding ="),
        "FP8 -> f32 upcasts should not request an FP downcast rounding mode:\n{}",
        mlir
    );
    assert!(
        !mlir.contains("arith.extf"),
        "FP8 upcasts must not lower through arith.extf:\n{}",
        mlir
    );

    let native_ast = kernel_cast_native_fp8_to_f32Launcher::<16>::compile();
    let native_mlir = triton_backend::ir_compiler::MlirCompiler::new().compile(&native_ast);
    triton_backend::validate_triton_mlir(&native_mlir)
        .expect("FP8 -> f32 cast MLIR should parse with the native Triton dialect parser");
}
