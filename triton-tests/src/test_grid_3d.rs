//! 3-D grid dispatch tests.
//!
//! Covers `program_id(1)` / `program_id(2)` lowering and the generated
//! launcher's `(grid_x, grid_y, grid_z)` path.

use triton_core::{Tensor, triton};
use triton_dsl_macro::kernel;

use crate::{assert_exact_i32, gpu_stream};

#[kernel]
#[allow(non_snake_case, unused_variables, dead_code)]
pub fn kernel_grid_3d<const BLOCK_SIZE: i32, const GRID_X: i32, const GRID_Y: i32>(
    dst: &mut Tensor<i32>,
) {
    let pid_x = triton::program_id(0);
    let pid_y = triton::program_id(1);
    let pid_z = triton::program_id(2);
    let lanes = triton::arange(0, BLOCK_SIZE);

    let block = pid_x + pid_y * GRID_X + pid_z * GRID_X * GRID_Y;
    let offsets = block * BLOCK_SIZE + lanes;
    let values = pid_x + pid_y * 10 + pid_z * 100 + lanes;

    triton::store(dst + offsets, values);
}

#[test]
fn test_grid_3d_program_ids_compile_to_xyz() {
    let ast = kernel_grid_3dLauncher::<4, 2, 3>::compile();
    let mlir = triton_backend::ir_compiler::MlirCompiler::new().compile(&ast);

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
#[ignore = "requires CUDA GPU"]
fn test_grid_3d_launch_writes_pid_xyz_values() {
    const BLOCK_SIZE: usize = 4;
    const GRID_X: usize = 2;
    const GRID_Y: usize = 3;
    const GRID_Z: usize = 4;
    const N: usize = BLOCK_SIZE * GRID_X * GRID_Y * GRID_Z;

    let stream = gpu_stream();
    let mut dst_dev = stream.alloc_zeros::<i32>(N).unwrap();

    kernel_grid_3dLauncher::<4, 2, 3>::launch(
        &stream,
        GRID_X as u32,
        GRID_Y as u32,
        GRID_Z as u32,
        &mut dst_dev,
    )
    .unwrap();

    stream.synchronize().unwrap();
    let dst_host: Vec<i32> = stream.memcpy_dtov(&dst_dev).unwrap();

    let mut expected = vec![0_i32; N];
    for pid_z in 0..GRID_Z {
        for pid_y in 0..GRID_Y {
            for pid_x in 0..GRID_X {
                let block = pid_x + pid_y * GRID_X + pid_z * GRID_X * GRID_Y;
                for lane in 0..BLOCK_SIZE {
                    expected[block * BLOCK_SIZE + lane] =
                        pid_x as i32 + pid_y as i32 * 10 + pid_z as i32 * 100 + lane as i32;
                }
            }
        }
    }

    assert_exact_i32(&dst_host, &expected);
}
