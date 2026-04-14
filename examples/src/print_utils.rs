//! Shared print macros for Triton examples.
//!
//! Every macro accepts `println!`-style format arguments so callers never
//! need to wrap anything in `format!()`.

#![allow(unused_macros)]

pub const BOX_WIDTH: usize = 56;

// ═══════════════════════════════════════════════════════════════════════
// Banner — the decorated title box at program start
// ═══════════════════════════════════════════════════════════════════════

/// Print a box-drawing banner with a title.
///
/// ```text
/// ╔══════════════════════════════════════════════════════╗
/// ║  Triton Vector Add — Unaligned Bounds Stress Test   ║
/// ╚══════════════════════════════════════════════════════╝
/// ```
///
/// Usage: `banner!("My Title — {}", thing);`
macro_rules! banner {
    ($($arg:tt)*) => {{
        let inner = $crate::print_utils::BOX_WIDTH - 2;
        let title = format!($($arg)*);
        println!("╔{}╗", "═".repeat(inner));
        println!("║  {:width$}║", title, width = inner - 2);
        println!("╚{}╝", "═".repeat(inner));
        println!();
    }};
}

// ═══════════════════════════════════════════════════════════════════════
// Step header
// ═══════════════════════════════════════════════════════════════════════

/// Print a step header: `── Step 3: Initializing CUDA ──────────`.
///
/// Usage: `step!(3, "Preparing data (N = {})", n);`
macro_rules! step {
    ($num:expr, $($arg:tt)*) => {{
        let label = format!($($arg)*);
        let prefix = format!("── Step {}: {} ", $num, label);
        let pad = $crate::print_utils::BOX_WIDTH.saturating_sub(prefix.len());
        println!("{}{}", prefix, "─".repeat(pad));
    }};
}

// ═══════════════════════════════════════════════════════════════════════
// Description lines (indented, after a banner)
// ═══════════════════════════════════════════════════════════════════════

/// Print an indented description line.
///
/// Usage: `desc!("N = {} (BLOCK_SIZE = {})", N, BS);`
macro_rules! desc {
    ($($arg:tt)*) => {
        println!("  {}", format!($($arg)*));
    };
}

// ═══════════════════════════════════════════════════════════════════════
// Launcher inspection
// ═══════════════════════════════════════════════════════════════════════

/// Print the standard launcher-inspection block (struct name + constants).
///
/// Usage: `launcher_info!("myLauncher", warps, stages, user_args);`
macro_rules! launcher_info {
    ($name:expr, $warps:expr, $stages:expr, $args:expr) => {
        println!("  Struct:        {}", $name);
        println!("  NUM_WARPS:     {}", $warps);
        println!("  NUM_STAGES:    {}", $stages);
        println!("  NUM_USER_ARGS: {}", $args);
        println!();
    };
}

// ═══════════════════════════════════════════════════════════════════════
// Status / progress lines
// ═══════════════════════════════════════════════════════════════════════

/// Print `  ✓ message`.
///
/// Usage: `status!("CUDA initialized on device {}", 0);`
macro_rules! status {
    ($($arg:tt)*) => {
        println!("  ✓ {}", format!($($arg)*));
    };
}

/// Print `  ✓ message` followed by a blank line.
macro_rules! status_done {
    ($($arg:tt)*) => {
        status!($($arg)*);
        println!();
    };
}

/// Print a grid dimensions line: `  grid=(4, 1, 1)`.
macro_rules! grid {
    ($x:expr, $y:expr, $z:expr) => {
        println!("  grid=({}, {}, {})", $x, $y, $z);
    };
}

// ═══════════════════════════════════════════════════════════════════════
// Validation result boxes
// ═══════════════════════════════════════════════════════════════════════

/// Print the success box.
///
/// Usage:
/// ```ignore
/// success_box!(num_elements, max_err);
/// success_box!(num_elements, max_err, "SENTINEL REGION INTACT ({} untouched)", n);
/// ```
macro_rules! success_box {
    ($n:expr, $err:expr) => {
        success_box!($n, $err,)
    };
    ($n:expr, $err:expr, $($extra:expr),* $(,)?) => {{
        let inner = $crate::print_utils::BOX_WIDTH - 2;
        println!();
        println!("╔{}╗", "═".repeat(inner));
        println!("║  {:width$}║", format!("✅ ALL {} ELEMENTS CORRECT", $n), width = inner - 2);
        println!("║  {:width$}║", format!("   Max absolute error: {:.2e}", $err), width = inner - 2);
        $(
            println!("║  {:width$}║", format!("✅ {}", $extra), width = inner - 2);
        )*
        println!("╚{}╝", "═".repeat(inner));
    }};
}

/// Print `  ❌ N / TOTAL elements had mismatches (max err=...)`.
macro_rules! error_count {
    ($errors:expr, $total:expr, $max_err:expr) => {
        println!(
            "  ❌ {} / {} elements had mismatches (max err={:.6})",
            $errors, $total, $max_err
        );
    };
}

/// Print `  ❌ message`.
macro_rules! error_msg {
    ($($arg:tt)*) => {
        println!("  ❌ {}", format!($($arg)*));
    };
}

// ═══════════════════════════════════════════════════════════════════════
// Sample results
// ═══════════════════════════════════════════════════════════════════════

/// Print a "Sample results (description):" header.
///
/// Usage: `sample_header!("C = A × B");`
macro_rules! sample_header {
    ($($arg:tt)*) => {
        println!();
        println!("Sample results ({}):", format!($($arg)*));
    };
}

/// Print an indented sample line: `  c[0] = 0.0000 (expected 0.0000)`.
///
/// Usage: `sample!("c[{}] = {:.4} (expected {:.4})", idx, val, exp);`
macro_rules! sample {
    ($($arg:tt)*) => {
        println!("  {}", format!($($arg)*));
    };
}
