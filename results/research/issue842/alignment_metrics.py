"""Issue #842 independent metrics for the ReSID GAOQ alignment evidence."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq"
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import resid  # noqa: E402


def main() -> None:
    tokens = np.load(Path(__file__).resolve().parent / "author_free_fit.npz")["tokens"]
    metrics: dict[str, float] = {}

    # 1. balanced Level-1 sizes: every bucket is floor/ceil(N/b1)
    counts = np.bincount(tokens[:, 0] - 1, minlength=32)
    base, rem = divmod(len(tokens), 32)
    allowed = {base, base + 1}
    metrics["level1_balanced_size_deviation"] = float(
        max(min(abs(int(count) - value) for value in allowed) for count in counts))

    # 2. QR anchors are orthonormal and deterministic
    anchors = resid.orthogonal_anchors(768, 64)
    gram = anchors @ anchors.T
    metrics["anchor_orthogonality"] = float(np.abs(gram - np.eye(64)).max())
    metrics["anchor_determinism"] = float(
        np.abs(anchors - resid.orthogonal_anchors(768, 64)).max())

    # 3. Hungarian matching equals the scipy optimum
    rng = np.random.RandomState(11)
    A, B = rng.randn(6, 32), rng.randn(10, 32)
    got, similarity = resid.match_embeddings_hungarian(A, B)
    S = (A / np.linalg.norm(A, axis=1, keepdims=True)) @ \
        (B / np.linalg.norm(B, axis=1, keepdims=True)).T
    rows, cols = linear_sum_assignment(-S)
    metrics["hungarian_rows"] = float(np.abs(rows - np.arange(6)).max())
    metrics["hungarian_columns"] = float(np.abs(got - cols).max())
    metrics["hungarian_similarity"] = float(np.abs(similarity - S[rows, cols]).max())

    # 4. determinism and uniqueness
    synthetic = np.random.RandomState(5).randn(200, 64)
    first = resid.fit_gaoq(synthetic, b1=4, b2=4, g2=4)["tokens"]
    second = resid.fit_gaoq(synthetic, b1=4, b2=4, g2=4)["tokens"]
    metrics["determinism_synthetic"] = float((first != second).sum())
    metrics["unique_three_codes"] = float(len({tuple(row) for row in tokens}))
    metrics["collision"] = float(1.0 - metrics["unique_three_codes"] / len(tokens))

    # 5. author comparison and reload artifacts
    comparison = json.loads((Path(__file__).resolve().parent / "author_comparison.json").read_text())
    reload_payload = json.loads((Path(__file__).resolve().parent / "run/reload.json").read_text())
    metrics["author_differing_rows"] = float(comparison["differing_rows"])
    metrics["author_differing_cells"] = float(comparison["differing_cells"])
    metrics["reload_differing_items"] = float(reload_payload["differing_items_vs_export"])

    payload = {
        "max_abs_errors": metrics,
        "author_comparison": {
            "differing_rows": comparison["differing_rows"],
            "differing_cells": comparison["differing_cells"],
            "author_b3": comparison["author_b3"],
            "candidate_b3": comparison["candidate_b3"],
            "author_seconds": comparison["author_seconds"],
            "candidate_seconds": comparison["candidate_seconds"],
        },
        "tokens": {
            "items": int(len(tokens)),
            "unique": int(len({tuple(row) for row in tokens})),
            "codes_max": [int(value) for value in tokens.max(axis=0)],
            "level1_counts": [int(value) for value in counts],
            "level2_counts_max": int(max(Counter(map(tuple, tokens[:, :2])).values())),
        },
        "distortion": comparison["candidate_distortion"],
        "diagnostics": comparison["diagnostics"],
        "entry": {
            "sid_shape": json.loads(Path(Path(__file__).resolve().parent / "run/logs/training_metrics.jsonl")
                                     .read_text().splitlines()[-1])["sid_shape"],
            "collision": reload_payload["reported_collision"],
        },
        "inputs": {
            "embedding_path": comparison["inputs"]["path"],
            "embedding_sha256": comparison["inputs"]["sha256"],
            "author_commit": comparison["author_commit"],
        },
        "conclusion": "author labels identical" if comparison["differing_rows"] == 0 else "MISMATCH",
    }
    output = Path(__file__).resolve().parent / "alignment_metrics.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["max_abs_errors"], indent=1))


if __name__ == "__main__":
    main()
