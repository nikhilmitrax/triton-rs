#!/usr/bin/env python3
"""
Generate flash attention test fixtures for the Rust kernel tests.

Computes reference attention:
    O = softmax(Q @ K^T) @ V

Note: NO sqrt(head_dim) scaling — matches the Rust kernel which also omits it.

Kernel constraints (must be satisfied by every case):
    HEAD_DIM == 32   (kernel constant HEAD_DIM=32)
    SEQ_LEN  %  64 == 0  (multiple of BLOCK_M=64 and BLOCK_N=32)

Outputs one subdirectory per case under:
    examples/tests/fixtures/flash_attention/case_NN/

Usage:
    python examples/tests/gen_flash_attn_fixtures.py
"""

import numpy as np
import os
import shutil

HEAD_DIM = 32  # must equal kernel's HEAD_DIM=32

FIXTURE_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "fixtures", "flash_attention")


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Standard attention: softmax(Q @ K^T) @ V, no sqrt(d) scaling."""
    # q, k, v: [BH, M, D]  (float64 for reference precision)
    q = q.astype(np.float64)
    k = k.astype(np.float64)
    v = v.astype(np.float64)
    scores = q @ k.transpose(0, 2, 1)               # [BH, M, N]
    scores -= scores.max(axis=-1, keepdims=True)     # numerical stability
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return (weights @ v).astype(np.float32)          # [BH, M, D]


def save_case(case_dir: str, q: np.ndarray, k: np.ndarray,
              v: np.ndarray, batch_heads: int, seq_len: int,
              seed: int, description: str) -> None:
    os.makedirs(case_dir, exist_ok=True)

    ref = attention(q, k, v)

    for name, arr in [("q", q), ("k", k), ("v", v), ("output", ref)]:
        path = os.path.join(case_dir, f"{name}.bin")
        arr.astype(np.float32).flatten().tofile(path)

    with open(os.path.join(case_dir, "meta.txt"), "w") as f:
        f.write(f"batch_heads={batch_heads}\n")
        f.write(f"seq_len={seq_len}\n")
        f.write(f"head_dim={HEAD_DIM}\n")
        f.write(f"seed={seed}\n")
        f.write(f"description={description}\n")

    total = batch_heads * seq_len * HEAD_DIM
    rel = os.path.relpath(case_dir)
    print(f"  {rel}/ — {description}")
    print(f"    shape=({batch_heads},{seq_len},{HEAD_DIM})  total={total} f32 values")


def main():
    # Wipe and recreate so stale cases don't linger
    if os.path.exists(FIXTURE_ROOT):
        shutil.rmtree(FIXTURE_ROOT)

    print("Generating flash attention fixtures:")
    print()

    # ── case_00: standard random, moderate size ──────────────────────────
    # 4 heads × 256 seq: gives 4 M-blocks, 8 KV-blocks each → 32 block pairs.
    seed, bh, sl = 0, 4, 256
    rng = np.random.default_rng(seed)
    shape = (bh, sl, HEAD_DIM)
    save_case(
        os.path.join(FIXTURE_ROOT, "case_00"),
        rng.standard_normal(shape).astype(np.float32) * 0.5,
        rng.standard_normal(shape).astype(np.float32) * 0.5,
        rng.standard_normal(shape).astype(np.float32) * 0.5,
        bh, sl, seed,
        "standard random, scale=0.5",
    )

    # ── case_01: different seed, same shape ──────────────────────────────
    seed = 1
    rng = np.random.default_rng(seed)
    save_case(
        os.path.join(FIXTURE_ROOT, "case_01"),
        rng.standard_normal(shape).astype(np.float32) * 0.5,
        rng.standard_normal(shape).astype(np.float32) * 0.5,
        rng.standard_normal(shape).astype(np.float32) * 0.5,
        bh, sl, seed,
        "standard random, scale=0.5, seed=1",
    )

    # ── case_02: high-variance inputs ────────────────────────────────────
    # Large QK dot products → softmax becomes very peaked.
    # Tests numerical stability of exp() in online softmax.
    seed = 2
    rng = np.random.default_rng(seed)
    save_case(
        os.path.join(FIXTURE_ROOT, "case_02"),
        rng.standard_normal(shape).astype(np.float32) * 2.0,
        rng.standard_normal(shape).astype(np.float32) * 2.0,
        rng.standard_normal(shape).astype(np.float32) * 1.0,
        bh, sl, seed,
        "high-variance QK (scale=2.0), peaked softmax",
    )

    # ── case_03: near-zero scores → uniform attention ────────────────────
    # All scores ≈ 0, softmax ≈ 1/N.  Tests the other extreme.
    seed = 3
    rng = np.random.default_rng(seed)
    save_case(
        os.path.join(FIXTURE_ROOT, "case_03"),
        rng.standard_normal(shape).astype(np.float32) * 0.01,
        rng.standard_normal(shape).astype(np.float32) * 0.01,
        rng.standard_normal(shape).astype(np.float32) * 0.5,
        bh, sl, seed,
        "near-zero QK scores, near-uniform softmax",
    )

    # ── case_04: block-structured — first KV block dominates ─────────────
    # First 32 keys are highly aligned with every query (scores ≫ later blocks).
    # After the kernel processes block 0 (high max), every subsequent block has
    # a lower max → exercises the exp(m_old − m_new) path with m_new < m_old.
    seed = 4
    rng = np.random.default_rng(seed)
    q4 = rng.standard_normal(shape).astype(np.float32) * 0.5
    k4 = rng.standard_normal(shape).astype(np.float32) * 0.1   # low baseline
    # Make first BLOCK_N=32 keys collinear with the queries and amplified
    k4[:, :32, :] = q4[:, :32, :] * 4.0
    v4 = rng.standard_normal(shape).astype(np.float32) * 0.5
    save_case(
        os.path.join(FIXTURE_ROOT, "case_04"),
        q4, k4, v4,
        bh, sl, seed,
        "block-structured: first KV block dominates (exercises m_old > m_new path)",
    )

    # ── case_05: large batch, shorter sequence ────────────────────────────
    # 8 heads × 128 seq — different aspect ratio, still 4 KV blocks.
    seed, bh2, sl2 = 5, 8, 128
    shape2 = (bh2, sl2, HEAD_DIM)
    rng = np.random.default_rng(seed)
    save_case(
        os.path.join(FIXTURE_ROOT, "case_05"),
        rng.standard_normal(shape2).astype(np.float32) * 0.5,
        rng.standard_normal(shape2).astype(np.float32) * 0.5,
        rng.standard_normal(shape2).astype(np.float32) * 0.5,
        bh2, sl2, seed,
        "large batch (8 heads), shorter seq (128)",
    )

    print()
    print("Done.  Run the GPU tests with:")
    print("  cargo test --bin flash_attention -- --ignored")


if __name__ == "__main__":
    main()
