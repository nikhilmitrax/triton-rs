//! Custom error types and formatting helpers for backend compilation.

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

/// Add source context to a raw Triton compiler error when the diagnostic points
/// at a location inside the generated MLIR module.
pub(crate) fn format_compilation_error(mlir: &str, raw_error: &str) -> String {
    let Some((line, column)) = find_mlir_location(raw_error) else {
        return raw_error.to_string();
    };

    let context = format_mlir_context(mlir, line, column);
    let rust_location = find_rust_source_location(mlir, line);

    if context.is_empty() && rust_location.is_none() {
        raw_error.to_string()
    } else {
        let mut formatted = raw_error.to_string();
        if !context.is_empty() {
            formatted.push_str(&format!("\n\nGenerated MLIR context:\n{context}"));
        }
        if let Some(location) = rust_location {
            formatted.push_str(&format!("\n\nRust source location:\n  {location}"));
            if let Some(context) = format_rust_source_context(&location) {
                formatted.push_str(&format!("\n\nRust source context:\n{context}"));
            }
        }
        formatted
    }
}

#[derive(Debug, PartialEq, Eq)]
struct RustSourceLocation {
    file: String,
    line: usize,
    column: usize,
}

impl std::fmt::Display for RustSourceLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}:{}", self.file, self.line, self.column)
    }
}

fn find_mlir_location(error: &str) -> Option<(usize, usize)> {
    for line in error.lines() {
        let Some(filename_pos) = line.find(".mlir") else {
            continue;
        };

        let mut after_filename = &line[filename_pos + ".mlir".len()..];
        if let Some(rest) = after_filename.strip_prefix('"') {
            after_filename = rest;
        }
        if let Some(location) = parse_location_tail(after_filename) {
            return Some(location);
        }
    }
    None
}

fn parse_location_tail(tail: &str) -> Option<(usize, usize)> {
    let tail = tail.strip_prefix(':')?;
    let (line_number, tail) = parse_usize_prefix(tail)?;
    let tail = tail.strip_prefix(':')?;
    let (column_number, _) = parse_usize_prefix(tail)?;

    Some((line_number, column_number))
}

fn parse_usize_prefix(input: &str) -> Option<(usize, &str)> {
    let digit_len = input
        .char_indices()
        .take_while(|(_, ch)| ch.is_ascii_digit())
        .map(|(idx, ch)| idx + ch.len_utf8())
        .last()?;

    let value = input[..digit_len].parse::<usize>().ok()?;
    Some((value, &input[digit_len..]))
}

fn find_rust_source_location(mlir: &str, mlir_line: usize) -> Option<RustSourceLocation> {
    if mlir_line == 0 {
        return None;
    }

    let preceding_lines: Vec<&str> = mlir.lines().take(mlir_line.saturating_sub(1)).collect();
    preceding_lines
        .into_iter()
        .rev()
        .find_map(parse_rust_source_comment)
}

fn parse_rust_source_comment(line: &str) -> Option<RustSourceLocation> {
    let (_, rest) = line.split_once("// triton-rs-source:")?;
    let mut parts = rest.trim().rsplitn(3, ':');
    let column = parts.next()?.parse().ok()?;
    let line = parts.next()?.parse().ok()?;
    let file = parts.next()?.trim().to_string();

    if file.is_empty() {
        return None;
    }

    Some(RustSourceLocation { file, line, column })
}

fn format_mlir_context(mlir: &str, line: usize, column: usize) -> String {
    if line == 0 {
        return String::new();
    }

    let lines: Vec<&str> = mlir.lines().collect();
    if line > lines.len() {
        return String::new();
    }

    let start = line.saturating_sub(2).max(1);
    let end = (line + 2).min(lines.len());
    let width = end.to_string().len();
    let mut out = String::new();

    for current in start..=end {
        let marker = if current == line { ">" } else { " " };
        let source = lines[current - 1];
        out.push_str(&format!(
            "{marker} {current:>width$} | {source}\n",
            width = width
        ));

        if current == line {
            let caret_column = column.saturating_sub(1);
            out.push_str(&format!(
                "  {:>width$} | {}^\n",
                "",
                " ".repeat(caret_column),
                width = width
            ));
        }
    }

    out.trim_end().to_string()
}

fn format_rust_source_context(location: &RustSourceLocation) -> Option<String> {
    if location.line == 0 {
        return None;
    }

    let source = std::fs::read_to_string(&location.file).ok()?;
    let lines: Vec<&str> = source.lines().collect();
    if location.line > lines.len() {
        return None;
    }

    let start = location.line.saturating_sub(2).max(1);
    let end = (location.line + 2).min(lines.len());
    let width = end.to_string().len();
    let mut out = String::new();

    for current in start..=end {
        let marker = if current == location.line { ">" } else { " " };
        let source = lines[current - 1];
        out.push_str(&format!(
            "{marker} {current:>width$} | {source}\n",
            width = width
        ));

        if current == location.line {
            let caret_column = location.column.saturating_sub(1);
            out.push_str(&format!(
                "  {:>width$} | {}^\n",
                "",
                " ".repeat(caret_column),
                width = width
            ));
        }
    }

    Some(out.trim_end().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn formats_compiler_errors_with_mlir_line_context() {
        let mlir = "module {\n  tt.func public @bad() {\n    tt.return\n  }\n}\n";
        let raw =
            "Failed to parse MLIR module:\ntriton-rs-kernel.mlir:3:5: error: expected operation";

        let formatted = format_compilation_error(mlir, raw);

        assert!(formatted.contains("triton-rs-kernel.mlir:3:5"));
        assert!(formatted.contains("Generated MLIR context:"));
        assert!(formatted.contains("> 3 |     tt.return"));
        assert!(formatted.contains("|     ^"));
    }

    #[test]
    fn leaves_errors_without_mlir_location_unchanged() {
        let raw = "Triton MLIR pass pipeline failed";

        assert_eq!(format_compilation_error("module {}", raw), raw);
    }

    #[test]
    fn formats_pass_pipeline_errors_with_quoted_mlir_locations() {
        let mlir =
            "module {\n  tt.func public @bad() {\n    %0 = bad.op : i32\n    tt.return\n  }\n}\n";
        let raw = "Triton MLIR pass pipeline failed. Diagnostics:\n\
                   loc(\"triton-rs-kernel.mlir\":3:10): error: failed to legalize operation";

        let formatted = format_compilation_error(mlir, raw);

        assert!(formatted.contains("loc(\"triton-rs-kernel.mlir\":3:10)"));
        assert!(formatted.contains("Generated MLIR context:"));
        assert!(formatted.contains("> 3 |     %0 = bad.op : i32"));
        assert!(formatted.contains("|          ^"));
    }

    #[test]
    fn maps_mlir_errors_to_nearest_rust_source_comment() {
        let mlir = "module {\n  tt.func public @bad() {\n    // triton-rs-source: src/kernels.rs:42:17\n    %0 = bad.op : i32\n    tt.return\n  }\n}\n";
        let raw =
            "Failed to parse MLIR module:\ntriton-rs-kernel.mlir:4:10: error: expected operation";

        let formatted = format_compilation_error(mlir, raw);

        assert!(formatted.contains("Generated MLIR context:"));
        assert!(formatted.contains("Rust source location:"));
        assert!(formatted.contains("src/kernels.rs:42:17"));
    }

    #[test]
    fn formats_rust_source_snippet_when_source_file_is_available() {
        let source_path = write_temp_source(
            "kernel.rs",
            concat!(
                "fn helper() {}\n",
                "#[kernel]\n",
                "fn bad_kernel() {\n",
                "    let x = triton::bad_intrinsic();\n",
                "    triton::store(out, x);\n",
                "}\n"
            ),
        );
        let mlir = format!(
            "module {{\n  tt.func public @bad() {{\n    // triton-rs-source: {}:4:13\n    %0 = bad.op : i32\n    tt.return\n  }}\n}}\n",
            source_path.display()
        );
        let raw =
            "Failed to parse MLIR module:\ntriton-rs-kernel.mlir:4:10: error: expected operation";

        let formatted = format_compilation_error(&mlir, raw);

        assert!(formatted.contains("Rust source context:"));
        assert!(formatted.contains("> 4 |     let x = triton::bad_intrinsic();"));
        assert!(formatted.contains("|             ^"));

        std::fs::remove_file(source_path).ok();
    }

    #[test]
    fn omits_rust_source_snippet_when_source_file_is_unavailable() {
        let mlir = "module {\n  tt.func public @bad() {\n    // triton-rs-source: /path/that/does/not/exist.rs:4:13\n    %0 = bad.op : i32\n    tt.return\n  }\n}\n";
        let raw =
            "Failed to parse MLIR module:\ntriton-rs-kernel.mlir:4:10: error: expected operation";

        let formatted = format_compilation_error(mlir, raw);

        assert!(formatted.contains("Rust source location:"));
        assert!(formatted.contains("/path/that/does/not/exist.rs:4:13"));
        assert!(!formatted.contains("Rust source context:"));
    }

    #[test]
    fn parses_rust_source_comments_with_colons_in_file_path() {
        assert_eq!(
            parse_rust_source_comment("    // triton-rs-source: C:\\repo\\kernel.rs:7:3"),
            Some(RustSourceLocation {
                file: "C:\\repo\\kernel.rs".into(),
                line: 7,
                column: 3,
            })
        );
    }

    fn write_temp_source(file_name: &str, contents: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before Unix epoch")
            .as_nanos();
        path.push(format!("triton-rs-error-test-{unique}-{file_name}"));
        std::fs::write(&path, contents).expect("write temp source file");
        path
    }
}
