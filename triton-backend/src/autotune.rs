//! # Autotuning framework
//!
//! Runtime benchmarking harness that evaluates multiple kernel configurations
//! (different `const` generic monomorphizations + warp/stage counts) and caches
//! the fastest one.
//!
//! The primary entry point is the [`autotune!`] macro (defined in `lib.rs`),
//! which expands user-declared configs into an array of [`AutotuneCandidate`]
//! closures and calls [`evaluate_and_launch`] to bench and dispatch.
//!
//! ## Timing
//!
//! GPU execution time is measured via CUDA events (`cudaEventRecord` +
//! `cudaEventElapsedTime`), which gives accurate GPU-side timings that are
//! immune to CPU scheduling jitter.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use cudarc::driver::{CudaStream, DriverError};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// A single autotuning candidate — a pre-monomorphized kernel closure.
///
/// The [`autotune!`] macro builds an array of these, one per config entry.
/// Each closure captures only immutable state and the stream; mutable
/// kernel arguments are passed separately during the final launch.
pub struct AutotuneCandidate<'a> {
    /// Human-readable description (for logging), e.g.
    /// `"BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, warps=4, stages=3"`.
    pub name: &'a str,

    /// Number of warps for this configuration.
    pub num_warps: i32,

    /// Number of software-pipelining stages for this configuration.
    pub num_stages: i32,

    /// Closure that launches the kernel with this configuration.
    ///
    /// Takes `&Arc<CudaStream>` and returns `Result<(), DriverError>`.
    /// The closure already has grid dimensions, const generics, and kernel
    /// arguments baked in (captured from the `autotune!` call site).
    pub launch: &'a dyn Fn(&Arc<CudaStream>) -> Result<(), DriverError>,
}

/// Configurable benchmark parameters for the autotune harness.
///
/// Users can override these via the optional `warmup:` and `bench_iters:`
/// fields in the `autotune!` macro. If omitted, sensible defaults are used.
pub struct AutotuneSettings {
    /// Number of warmup iterations (not timed). Default: 3.
    pub warmup_iters: usize,

    /// Number of timed benchmark iterations. The median is taken. Default: 7.
    pub bench_iters: usize,
}

impl Default for AutotuneSettings {
    fn default() -> Self {
        Self {
            warmup_iters: 3,
            bench_iters: 7,
        }
    }
}

/// Result of an autotune invocation.
///
/// Contains the winning configuration's index and a human-readable
/// description string. Returned by the `autotune!` macro and also
/// available via [`get_winning_config`].
#[derive(Clone, Debug)]
pub struct AutotuneResult {
    /// Zero-based index of the winning config in the configs list.
    pub winner_idx: usize,

    /// Human-readable description, e.g. `"BLOCK_M=64 BLOCK_N=64 BLOCK_K=32"`.
    pub config_name: String,
}

impl std::fmt::Display for AutotuneResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "config #{} ({})", self.winner_idx, self.config_name)
    }
}

/// Cache key for autotune results.
///
/// Uniquely identifies a (kernel, device, problem-size) combination so that
/// the winning config index can be looked up on repeat invocations without
/// re-benchmarking.
#[derive(Clone, Debug, Hash, Eq, PartialEq)]
pub struct AutotuneKey {
    /// The kernel launcher name (e.g. `"matmul_biasLauncher"`).
    kernel_name: String,

    /// GPU compute capability (e.g. 80 for A100).
    compute_capability: i32,

    /// User-provided key values (e.g. `[M, N, K]` cast to i64).
    user_key: Vec<i64>,
}

impl AutotuneKey {
    /// Build a new autotune cache key.
    ///
    /// `compute_capability` is detected automatically from the current device.
    pub fn new(kernel_name: &str, user_key: &[i64]) -> Self {
        let cc = crate::detect_compute_capability();
        Self {
            kernel_name: kernel_name.to_string(),
            compute_capability: cc,
            user_key: user_key.to_vec(),
        }
    }
}

// ---------------------------------------------------------------------------
// Global autotune cache
// ---------------------------------------------------------------------------

type AutotuneCacheMap = HashMap<AutotuneKey, AutotuneResult>;

/// Returns a reference to the process-wide autotune result cache.
///
/// The cache is lazily initialised on first access.
fn autotune_cache() -> &'static RwLock<AutotuneCacheMap> {
    static CACHE: OnceLock<RwLock<AutotuneCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Look up a previously cached winning config index.
pub fn get_cached_winner(key: &AutotuneKey) -> Option<usize> {
    autotune_cache().read().ok()?.get(key).map(|r| r.winner_idx)
}

/// Look up the full winning configuration result.
///
/// Returns `None` if no autotune result has been cached for this key.
pub fn get_winning_config(key: &AutotuneKey) -> Option<AutotuneResult> {
    autotune_cache().read().ok()?.get(key).cloned()
}

/// Store the winning config in the cache.
pub fn set_cached_winner(key: &AutotuneKey, winner_idx: usize, config_name: &str) {
    if let Ok(mut cache) = autotune_cache().write() {
        cache.insert(
            key.clone(),
            AutotuneResult {
                winner_idx,
                config_name: config_name.to_string(),
            },
        );
    }
}

// ---------------------------------------------------------------------------
// Benchmark engine
// ---------------------------------------------------------------------------

/// Benchmark all candidate kernel configurations and return the index
/// of the fastest one.
///
/// On first invocation for a given `key`, this function:
/// 1. Runs each candidate through warmup iterations (not timed).
/// 2. Times each candidate using CUDA events for `bench_iters` iterations.
/// 3. Selects the candidate with the lowest **median** execution time.
/// 4. Caches the winning index for future invocations.
///
/// The caller is responsible for performing the actual "real" launch using
/// the returned index. This split design avoids mutable borrow conflicts
/// when multiple closures would need to capture `&mut` kernel arguments.
///
/// # Panics
///
/// Panics if `candidates` is empty.
pub fn benchmark_candidates(
    stream: &Arc<CudaStream>,
    key: &AutotuneKey,
    candidates: &[AutotuneCandidate<'_>],
    settings: &AutotuneSettings,
) -> Result<usize, DriverError> {
    assert!(
        !candidates.is_empty(),
        "autotune: at least one candidate config is required"
    );

    // ── Benchmark all candidates ─────────────────────────────────────
    let warmup = settings.warmup_iters;
    let bench = settings.bench_iters;

    tracing::info!(
        "Autotune '{}': benchmarking {} candidates (warmup={}, bench={})",
        key.kernel_name,
        candidates.len(),
        warmup,
        bench
    );

    let ctx = stream.context();
    let mut best_idx = 0;
    let mut best_time = f32::MAX;

    for (i, candidate) in candidates.iter().enumerate() {
        // Warmup runs — prime caches, trigger JIT compilation
        for _ in 0..warmup {
            (candidate.launch)(stream)?;
        }

        // Timed runs using CUDA events
        let mut times = Vec::with_capacity(bench);
        for _ in 0..bench {
            let start =
                ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let end = ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;

            start.record(stream)?;
            (candidate.launch)(stream)?;
            end.record(stream)?;

            end.synchronize()?;
            let ms = start.elapsed_ms(&end)?;
            times.push(ms);
        }

        // Median time (robust to outliers)
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = times[bench / 2];

        tracing::info!(
            "  candidate #{} '{}': median={:.3}ms (min={:.3}, max={:.3})",
            i,
            candidate.name,
            median,
            times.first().unwrap_or(&0.0),
            times.last().unwrap_or(&0.0),
        );

        if median < best_time {
            best_time = median;
            best_idx = i;
        }
    }

    tracing::info!(
        "Autotune winner for '{}': #{} '{}' ({:.3}ms)",
        key.kernel_name,
        best_idx,
        candidates[best_idx].name,
        best_time
    );

    // Cache the winner for future invocations
    set_cached_winner(key, best_idx, candidates[best_idx].name);

    Ok(best_idx)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autotune_key_equality() {
        let a = AutotuneKey {
            kernel_name: "my_kernel".into(),
            compute_capability: 80,
            user_key: vec![64, 64, 32],
        };
        let b = AutotuneKey {
            kernel_name: "my_kernel".into(),
            compute_capability: 80,
            user_key: vec![64, 64, 32],
        };
        assert_eq!(a, b);
    }

    #[test]
    fn autotune_key_inequality_name() {
        let a = AutotuneKey {
            kernel_name: "kernel_a".into(),
            compute_capability: 80,
            user_key: vec![64],
        };
        let b = AutotuneKey {
            kernel_name: "kernel_b".into(),
            compute_capability: 80,
            user_key: vec![64],
        };
        assert_ne!(a, b);
    }

    #[test]
    fn autotune_key_inequality_cc() {
        let a = AutotuneKey {
            kernel_name: "k".into(),
            compute_capability: 75,
            user_key: vec![],
        };
        let b = AutotuneKey {
            kernel_name: "k".into(),
            compute_capability: 80,
            user_key: vec![],
        };
        assert_ne!(a, b);
    }

    #[test]
    fn autotune_key_inequality_user_key() {
        let a = AutotuneKey {
            kernel_name: "k".into(),
            compute_capability: 80,
            user_key: vec![64, 64],
        };
        let b = AutotuneKey {
            kernel_name: "k".into(),
            compute_capability: 80,
            user_key: vec![128, 128],
        };
        assert_ne!(a, b);
    }

    #[test]
    fn cache_round_trip() {
        let key = AutotuneKey {
            kernel_name: "test_cache".into(),
            compute_capability: 99,
            user_key: vec![1, 2, 3],
        };

        // Initially empty
        assert_eq!(get_cached_winner(&key), None);
        assert!(get_winning_config(&key).is_none());

        // Insert
        set_cached_winner(&key, 42, "BLOCK_M=64 BLOCK_N=64");

        // Retrieve index
        assert_eq!(get_cached_winner(&key), Some(42));

        // Retrieve full result
        let result = get_winning_config(&key).unwrap();
        assert_eq!(result.winner_idx, 42);
        assert_eq!(result.config_name, "BLOCK_M=64 BLOCK_N=64");
    }

    #[test]
    fn default_settings() {
        let s = AutotuneSettings::default();
        assert_eq!(s.warmup_iters, 3);
        assert_eq!(s.bench_iters, 7);
    }
}
