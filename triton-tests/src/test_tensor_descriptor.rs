//! Compile-only tensor descriptor tests.
//!
//! Tensor descriptors are the current upstream Triton representation for
//! block-level memory access and are the practical successor to block pointers.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_tensor_descriptor_copy_tile<const BLOCK_M: i32, const BLOCK_N: i32>(
    src: &Tensor<f32>,
    dst: &mut Tensor<f32>,
    m: i32,
    n: i32,
    stride_m: i64,
    stride_n: i64,
) {
    let pid_m = triton::program_id(0) * BLOCK_M;
    let pid_n = triton::program_id(1) * BLOCK_N;
    let in_desc =
        triton::make_tensor_descriptor(src, &[m, n], &[stride_m, stride_n], &[BLOCK_M, BLOCK_N]);
    let out_desc =
        triton::make_tensor_descriptor(dst, &[m, n], &[stride_m, stride_n], &[BLOCK_M, BLOCK_N]);
    let tile = triton::descriptor_load(in_desc, &[pid_m, pid_n]);
    triton::descriptor_store(out_desc, &[pid_m, pid_n], tile);
}

#[test]
fn test_tensor_descriptor_tile_copy_emits_descriptor_mlir() {
    let ast = kernel_tensor_descriptor_copy_tileLauncher::<16, 32>::compile();
    let mlir = triton_backend::ir_compiler::MlirCompiler::new().compile(&ast);

    assert!(
        mlir.contains("tt.make_tensor_descriptor"),
        "Expected tensor descriptor construction in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("!tt.tensordesc<tensor<16x32xf32>>"),
        "Expected descriptor block type in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("tt.descriptor_load"),
        "Expected descriptor load in MLIR:\n{}",
        mlir
    );
    assert!(
        mlir.contains("tt.descriptor_store"),
        "Expected descriptor store in MLIR:\n{}",
        mlir
    );

    triton_backend::validate_triton_mlir(&mlir)
        .expect("tensor descriptor MLIR should parse with the native Triton dialect parser");
}

#[test]
fn test_tensor_descriptor_tile_copy_compiles_to_ptx_on_sm80() {
    let ast = kernel_tensor_descriptor_copy_tileLauncher::<16, 32>::compile();
    let mlir = triton_backend::ir_compiler::MlirCompiler::new().compile(&ast);

    let result = triton_backend::compile_triton_mlir(&mlir, 4, 3, 80)
        .expect("tensor descriptor MLIR should lower through the native PTX pipeline");

    assert!(
        result
            .ptx
            .contains(".visible .entry kernel_tensor_descriptor_copy_tile"),
        "Expected PTX entry point for tensor descriptor kernel:\n{}",
        result.ptx
    );
    assert_eq!(result.kernel_name, "kernel_tensor_descriptor_copy_tile");
}
