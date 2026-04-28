//! # triton-backend
//!
//! High-level Rust API for the Triton compiler pipeline.
//! Wraps `triton-sys` to provide a safe, ergonomic interface for
//! compiling Triton-dialect MLIR to PTX assembly.

pub mod autotune;
mod cache;
mod error;
pub mod ir_compiler;

// Re-export the shared struct from triton-sys.
pub use triton_sys::CompilationResult;

// Re-export the compiler-cache public API.
pub use cache::{CacheKey, CachedCompilationResult, compile_or_get};
pub use error::TritonCompileError;

/// Errors that can occur during Triton compilation.
#[derive(Debug, thiserror::Error)]
pub enum TritonError {
    #[error("Triton compilation failed: {0}")]
    CompilationFailed(String),
}

// ── Compute capability detection ─────────────────────────────────────

/// Detect the GPU's compute capability at runtime.
///
/// **Priority order:**
/// 1. `TRITON_COMPUTE_CAPABILITY` environment variable (e.g. `"80"`)
/// 2. Runtime query via cudarc on device 0
///
/// # Panics
///
/// Panics if no CUDA device is found **and** the env var is not set.
/// Also panics if the env var is set but cannot be parsed as an integer.
pub fn detect_compute_capability() -> i32 {
    // 1. Check env var override first
    if let Ok(val) = std::env::var("TRITON_COMPUTE_CAPABILITY") {
        let cc = val.parse::<i32>().unwrap_or_else(|_| {
            panic!(
                "TRITON_COMPUTE_CAPABILITY must be an integer (e.g. 80), got: {:?}",
                val
            )
        });
        tracing::info!("Using TRITON_COMPUTE_CAPABILITY={} from env var", cc);
        return cc;
    }

    // 2. Runtime detection via cudarc
    let ctx = cudarc::driver::CudaContext::new(0).unwrap_or_else(|e| {
        panic!(
            "No CUDA device found ({}). Set TRITON_COMPUTE_CAPABILITY env var for cross-compilation.",
            e
        )
    });

    let major = ctx
        .attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )
        .unwrap_or(7);
    let minor = ctx
        .attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        )
        .unwrap_or(5);

    let cc = major * 10 + minor;
    tracing::info!("Detected GPU compute capability: sm_{}", cc);
    cc
}

/// Compile Triton-dialect MLIR text IR to PTX assembly.
///
/// Runs the full Triton compiler pipeline:
/// 1. Parse MLIR with Triton dialects registered
/// 2. Triton → TritonGPU conversion (assign tensor layouts)
/// 3. TritonGPU → LLVM dialect lowering
/// 4. LLVM IR → PTX via NVPTX backend
///
/// # Parameters
/// - `mlir`:                  MLIR module text containing Triton dialect ops.
/// - `num_warps`:             Number of warps per block (typically 4).
/// - `num_stages`:            Number of software-pipelining stages (typically 3).
/// - `compute_capability`:    GPU compute capability (e.g. 75, 80, 90).
///
/// # Returns
/// A [`CompilationResult`] containing the PTX string, shared memory
/// requirements, and the kernel function name.
pub fn compile_triton_mlir(
    mlir: &str,
    num_warps: i32,
    num_stages: i32,
    compute_capability: i32,
) -> Result<CompilationResult, TritonError> {
    tracing::info!(
        "Compiling MLIR to PTX ({} bytes of MLIR, warps={}, stages={}, cc=sm_{})",
        mlir.len(),
        num_warps,
        num_stages,
        compute_capability,
    );

    let result =
        match triton_sys::compile_triton_mlir(mlir, num_warps, num_stages, compute_capability) {
            Ok(result) => result,
            Err(e) => {
                return Err(TritonError::CompilationFailed(
                    error::format_compilation_error(mlir, &e.to_string()),
                ));
            }
        };

    tracing::info!(
        "PTX compilation successful ({} bytes, shared_mem={} bytes, kernel='{}')",
        result.ptx.len(),
        result.shared_mem_bytes,
        result.kernel_name,
    );
    Ok(result)
}

/// Parse and verify Triton-dialect MLIR without lowering it to PTX.
///
/// This uses the native Triton/MLIR parser and verifier, so it catches dialect
/// syntax/type issues while avoiding CUDA device access, libdevice lookup, and
/// NVPTX code generation.
pub fn validate_triton_mlir(mlir: &str) -> Result<(), TritonError> {
    tracing::info!("Validating Triton MLIR ({} bytes)", mlir.len());

    match triton_sys::validate_triton_mlir(mlir) {
        Ok(()) => Ok(()),
        Err(e) => Err(TritonError::CompilationFailed(
            error::format_compilation_error(mlir, &e.to_string()),
        )),
    }
}

// ═══════════════════════════════════════════════════════════════════════
// autotune! macro system
// ═══════════════════════════════════════════════════════════════════════

/// Call-site autotuning macro.
///
/// Expands a set of kernel configurations into monomorphized launch calls,
/// benchmarks them using CUDA events, and launches the fastest one.
/// Results are cached per (kernel, device, problem-size) so that
/// subsequent calls skip benchmarking entirely.
///
/// # Syntax
///
/// ```rust,ignore
/// autotune!(
///     kernel: my_kernelLauncher,
///     configs: [
///         { BLOCK_M: 64,  BLOCK_N: 64,  num_warps: 4, num_stages: 3 },
///         { BLOCK_M: 128, BLOCK_N: 128, num_warps: 8, num_stages: 4 },
///     ],
///     key: [M, N],
///     grid: |cfg| (
///         (M as u32 + cfg.BLOCK_M as u32 - 1) / cfg.BLOCK_M as u32,
///         (N as u32 + cfg.BLOCK_N as u32 - 1) / cfg.BLOCK_N as u32,
///         1u32,
///     ),
///     args: (&stream, &a_dev, &b_dev, &mut c_dev, M, N),
///     // Optional:
///     warmup: 5,
///     bench_iters: 11,
/// );
/// ```
///
/// # How it works
///
/// 1. Checks the autotune cache. On hit, launches the winning config
///    directly via a conditional chain on the cached index.
/// 2. On cache miss, benchmarks each config sequentially (inline,
///    no closure captures needed), measuring with CUDA events.
/// 3. Caches the winner, then performs the final "real" launch via
///    a conditional chain on the winner index.
///
/// # Returns
///
/// `Result<AutotuneResult, DriverError>` — on success, the
/// [`AutotuneResult`](autotune::AutotuneResult) contains the winning
/// config's index and human-readable description. The cached result
/// can also be retrieved later via [`get_winning_config`](autotune::get_winning_config).
#[macro_export]
macro_rules! autotune {
    // ── Full form with all optional fields ────────────────────────────
    (
        kernel: $kernel:ident,
        configs: [
            $( { $( $param:ident : $val:expr ),+ $(,)? } ),+ $(,)?
        ],
        key: [ $( $key_val:expr ),* $(,)? ],
        grid: |$cfg_arg:ident| $grid_body:expr,
        args: ( $stream:expr, $( $arg:expr ),* $(,)? ),
        warmup: $warmup:expr,
        bench_iters: $bench:expr $(,)?
    ) => {
        $crate::__autotune_run!(
            @kernel $kernel,
            @configs [ $( { $( $param : $val ),+ } ),+ ],
            @key [ $( $key_val ),* ],
            @grid_cfg $cfg_arg,
            @grid_body $grid_body,
            @stream $stream,
            @args ( $( $arg ),* ),
            @warmup $warmup,
            @bench $bench
        )
    };

    // ── Form without optional fields (use defaults) ──────────────────
    (
        kernel: $kernel:ident,
        configs: [
            $( { $( $param:ident : $val:expr ),+ $(,)? } ),+ $(,)?
        ],
        key: [ $( $key_val:expr ),* $(,)? ],
        grid: |$cfg_arg:ident| $grid_body:expr,
        args: ( $stream:expr, $( $arg:expr ),* $(,)? ) $(,)?
    ) => {
        $crate::__autotune_run!(
            @kernel $kernel,
            @configs [ $( { $( $param : $val ),+ } ),+ ],
            @key [ $( $key_val ),* ],
            @grid_cfg $cfg_arg,
            @grid_body $grid_body,
            @stream $stream,
            @args ( $( $arg ),* ),
            @warmup 3usize,
            @bench 7usize
        )
    };
}

/// Internal: top-level autotune implementation.
///
/// The key insight: args are passed as a single opaque token tree `$args:tt`
/// through intermediate macros, only destructured at the launch leaf.
/// This avoids the `macro_rules!` limitation where two differently-sized
/// repetition groups (`$param` × configs vs `$arg` × args) can't coexist.
#[macro_export]
#[doc(hidden)]
macro_rules! __autotune_run {
    (
        @kernel $kernel:ident,
        @configs [ $( { $( $param:ident : $val:expr ),+ } ),+ ],
        @key [ $( $key_val:expr ),* ],
        @grid_cfg $cfg_arg:ident,
        @grid_body $grid_body:expr,
        @stream $stream:expr,
        @args $args:tt,
        @warmup $warmup:expr,
        @bench $bench:expr
    ) => {{
        // 1. Build cache key
        let __autotune_key = $crate::autotune::AutotuneKey::new(
            stringify!($kernel),
            &[ $( $key_val as i64 ),* ],
        );

        // 2. Check cache or benchmark
        let __autotune_result: $crate::autotune::AutotuneResult = match $crate::autotune::get_winning_config(&__autotune_key) {
            ::std::option::Option::Some(result) => {
                tracing::info!(
                    "Autotune cache hit for '{}': using {}",
                    stringify!($kernel), result
                );
                result
            }
            ::std::option::Option::None => {
                let __settings = $crate::autotune::AutotuneSettings {
                    warmup_iters: $warmup,
                    bench_iters: $bench,
                };

                let __stream_ref = &$stream;
                let __ctx = __stream_ref.context();
                let mut __best_idx: usize = 0;
                let mut __best_time: f32 = f32::MAX;
                let mut __cfg_counter: usize = 0;
                let mut __cfg_names: ::std::vec::Vec<::std::string::String> = ::std::vec::Vec::new();

                $(
                    {
                        let __name: &str = concat!( $( stringify!($param), "=", stringify!($val), " " ),+ );
                        __cfg_names.push(__name.trim().to_string());

                        // Warmup
                        for _ in 0..__settings.warmup_iters {
                            #[allow(non_snake_case)]
                            struct __CfgW { $( $param: i32, )+ }
                            let $cfg_arg = __CfgW { $( $param: $val as i32, )+ };
                            let (__gx, __gy, __gz) = $grid_body;
                            $crate::__autotune_launch_one!(
                                @kernel $kernel,
                                @stream __stream_ref,
                                @grid (__gx, __gy, __gz),
                                @args $args,
                                @all_params { $( $param : $val ),+ },
                                @const_params {},
                                @warps 4i32,
                                @stages 3i32,
                                @remaining { $( $param : $val ),+ }
                            )?;
                        }

                        // Timed runs
                        let mut __times: ::std::vec::Vec<f32> =
                            ::std::vec::Vec::with_capacity(__settings.bench_iters);
                        for _ in 0..__settings.bench_iters {
                            let __start = __ctx.new_event(
                                ::std::option::Option::Some(::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)
                            )?;
                            let __end = __ctx.new_event(
                                ::std::option::Option::Some(::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)
                            )?;

                            __start.record(__stream_ref)?;
                            {
                                #[allow(non_snake_case)]
                                struct __CfgB { $( $param: i32, )+ }
                                let $cfg_arg = __CfgB { $( $param: $val as i32, )+ };
                                let (__gx, __gy, __gz) = $grid_body;
                                $crate::__autotune_launch_one!(
                                    @kernel $kernel,
                                    @stream __stream_ref,
                                    @grid (__gx, __gy, __gz),
                                    @args $args,
                                    @all_params { $( $param : $val ),+ },
                                    @const_params {},
                                    @warps 4i32,
                                    @stages 3i32,
                                    @remaining { $( $param : $val ),+ }
                                )?;
                            }
                            __end.record(__stream_ref)?;
                            __end.synchronize()?;
                            __times.push(__start.elapsed_ms(&__end)?);
                        }

                        __times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let __median = __times[__settings.bench_iters / 2];

                        tracing::info!(
                            "  autotune candidate #{} '{}': median={:.3}ms",
                            __cfg_counter, __name, __median
                        );

                        if __median < __best_time {
                            __best_time = __median;
                            __best_idx = __cfg_counter;
                        }
                    }
                    __cfg_counter += 1;
                )+

                let __winner_name = __cfg_names[__best_idx].clone();
                tracing::info!(
                    "Autotune winner for '{}': config #{} '{}' ({:.3}ms)",
                    stringify!($kernel), __best_idx, __winner_name, __best_time
                );
                $crate::autotune::set_cached_winner(&__autotune_key, __best_idx, &__winner_name);
                $crate::autotune::AutotuneResult {
                    winner_idx: __best_idx,
                    config_name: __winner_name,
                }
            }
        };
        let __winner_idx = __autotune_result.winner_idx;

        // 3. Final launch with the winning config
        let mut __launch_idx: usize = 0;
        let mut __result: ::std::result::Result<(), ::cudarc::driver::DriverError> =
            ::std::result::Result::Err(::cudarc::driver::DriverError(
                ::cudarc::driver::sys::cudaError_enum::CUDA_ERROR_UNKNOWN
            ));

        $(
            if __winner_idx == __launch_idx {
                #[allow(non_snake_case)]
                struct __CfgF { $( $param: i32, )+ }
                let $cfg_arg = __CfgF { $( $param: $val as i32, )+ };
                let (__gx, __gy, __gz) = $grid_body;

                __result = $crate::__autotune_launch_one!(
                    @kernel $kernel,
                    @stream (&$stream),
                    @grid (__gx, __gy, __gz),
                    @args $args,
                    @all_params { $( $param : $val ),+ },
                    @const_params {},
                    @warps 4i32,
                    @stages 3i32,
                    @remaining { $( $param : $val ),+ }
                );
            }
            __launch_idx += 1;
        )+

        __result.map(|_| __autotune_result)
    }};
}

/// Internal: launch a single monomorphized kernel.
///
/// Recursively peels off params to separate const generics from
/// `num_warps`/`num_stages`. Args are kept as an opaque `$args:tt`
/// until the base case, where they are destructured.
#[macro_export]
#[doc(hidden)]
macro_rules! __autotune_launch_one {
    // Base case: all params processed → emit the launch call.
    // Only here do we destructure $args into individual expressions.
    (
        @kernel $kernel:ident,
        @stream $stream:expr,
        @grid ($gx:expr, $gy:expr, $gz:expr),
        @args ( $( $arg:expr ),* ),
        @all_params { $( $ap:ident : $av:expr ),+ },
        @const_params { $( $cp:ident : $cv:expr ),* },
        @warps $warps:expr,
        @stages $stages:expr,
        @remaining {}
    ) => {
        $kernel ::< $( $cv ),* >::launch_with_config(
            $stream,
            $gx, $gy, $gz,
            $warps as i32,
            $stages as i32,
            $( $arg ),*
        )
    };

    // Peel: num_warps
    (
        @kernel $kernel:ident,
        @stream $stream:expr,
        @grid $grid:tt,
        @args $args:tt,
        @all_params { $( $ap:ident : $av:expr ),+ },
        @const_params { $( $cp:ident : $cv:expr ),* },
        @warps $_w:expr,
        @stages $stages:expr,
        @remaining { num_warps : $wv:expr $(, $rest_p:ident : $rest_v:expr )* }
    ) => {
        $crate::__autotune_launch_one!(
            @kernel $kernel,
            @stream $stream,
            @grid $grid,
            @args $args,
            @all_params { $( $ap : $av ),+ },
            @const_params { $( $cp : $cv ),* },
            @warps $wv,
            @stages $stages,
            @remaining { $( $rest_p : $rest_v ),* }
        )
    };

    // Peel: num_stages
    (
        @kernel $kernel:ident,
        @stream $stream:expr,
        @grid $grid:tt,
        @args $args:tt,
        @all_params { $( $ap:ident : $av:expr ),+ },
        @const_params { $( $cp:ident : $cv:expr ),* },
        @warps $warps:expr,
        @stages $_s:expr,
        @remaining { num_stages : $sv:expr $(, $rest_p:ident : $rest_v:expr )* }
    ) => {
        $crate::__autotune_launch_one!(
            @kernel $kernel,
            @stream $stream,
            @grid $grid,
            @args $args,
            @all_params { $( $ap : $av ),+ },
            @const_params { $( $cp : $cv ),* },
            @warps $warps,
            @stages $sv,
            @remaining { $( $rest_p : $rest_v ),* }
        )
    };

    // Peel: const generic param
    (
        @kernel $kernel:ident,
        @stream $stream:expr,
        @grid $grid:tt,
        @args $args:tt,
        @all_params { $( $ap:ident : $av:expr ),+ },
        @const_params { $( $cp:ident : $cv:expr ),* },
        @warps $warps:expr,
        @stages $stages:expr,
        @remaining { $first_p:ident : $first_v:expr $(, $rest_p:ident : $rest_v:expr )* }
    ) => {
        $crate::__autotune_launch_one!(
            @kernel $kernel,
            @stream $stream,
            @grid $grid,
            @args $args,
            @all_params { $( $ap : $av ),+ },
            @const_params { $( $cp : $cv, )* $first_p : $first_v },
            @warps $warps,
            @stages $stages,
            @remaining { $( $rest_p : $rest_v ),* }
        )
    };
}

#[cfg(test)]
mod macro_tests {
    #[derive(Debug, PartialEq, Eq)]
    struct LaunchRecord {
        block: i32,
        grid: (u32, u32, u32),
        num_warps: i32,
        num_stages: i32,
    }

    struct __AutotuneForwardLauncher<const BLOCK: i32>;

    impl<const BLOCK: i32> __AutotuneForwardLauncher<BLOCK> {
        fn launch_with_config(
            _stream: &(),
            grid_x: u32,
            grid_y: u32,
            grid_z: u32,
            num_warps: i32,
            num_stages: i32,
        ) -> Result<LaunchRecord, ::cudarc::driver::DriverError> {
            Ok(LaunchRecord {
                block: BLOCK,
                grid: (grid_x, grid_y, grid_z),
                num_warps,
                num_stages,
            })
        }
    }

    #[test]
    fn autotune_launch_one_forwards_warps_and_stages() {
        let record = crate::__autotune_launch_one!(
            @kernel __AutotuneForwardLauncher,
            @stream &(),
            @grid (7u32, 8u32, 9u32),
            @args (),
            @all_params { BLOCK: 128, num_warps: 8, num_stages: 5 },
            @const_params {},
            @warps 4i32,
            @stages 3i32,
            @remaining { BLOCK: 128, num_warps: 8, num_stages: 5 }
        )
        .unwrap();

        assert_eq!(
            record,
            LaunchRecord {
                block: 128,
                grid: (7, 8, 9),
                num_warps: 8,
                num_stages: 5,
            }
        );
    }
}

#[cfg(test)]
mod compile_error_tests {
    #[test]
    fn invalid_mlir_errors_include_source_context() {
        let err = match crate::compile_triton_mlir("module {\n  this is invalid\n}\n", 4, 3, 80) {
            Ok(_) => panic!("malformed MLIR should fail during parsing"),
            Err(err) => err,
        };
        let message = err.to_string();

        assert!(message.contains("triton-rs-kernel.mlir:2:"));
        assert!(message.contains("Generated MLIR context:"));
        assert!(message.contains("> 2 |   this is invalid"));
    }
}
