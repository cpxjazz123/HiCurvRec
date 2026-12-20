#!/usr/bin/env python3
"""Compute the RQ2 six-model Top-10 hit-compensation matrix from per-sample NPZ.

Cell (row, column) = number of test events hit by the column model but missed
by the row model, i.e. |H_column \\ H_row|.  Thus the row denotes the reference
supervision and the column denotes the compensating supervision.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


REPO = repo_root()
PER_SAMPLE = REPO / "results" / "research" / "rq2_full_pipeline" / "per_sample"
OUT_JSON = REPO / "results" / "research" / "rq2_full_pipeline" / "hit_compensation.json"
REPORT = REPO / "results" / "research" / "rq2_full_pipeline" / "REPORT_RQ2_FULL_PIPELINE.md"
NAMES = ("full_graph", "p4", "k13", "c4", "uniform_fusion", "task_fusion")
LABELS = {
    "full_graph": "Full Graph",
    "p4": "P4",
    "k13": "K1,3",
    "c4": "C4",
    "uniform_fusion": "Uniform",
    "task_fusion": "Task-guided",
}


def main() -> None:
    hits = {}
    for name in NAMES:
        path = PER_SAMPLE / f"{name}_top10_hits.npz"
        with np.load(path, allow_pickle=False) as data:
            hits[name] = np.asarray(data["hit_top10"], dtype=bool)
    n = len(hits[NAMES[0]])
    if any(len(hits[name]) != n for name in NAMES):
        raise ValueError("per-sample hit array length mismatch")
    matrix = {}
    for row in NAMES:
        matrix[row] = {}
        for col in NAMES:
            matrix[row][col] = (
                None if row == col else int((hits[col] & ~hits[row]).sum())
            )
    pairwise = {}
    for row in NAMES:
        for col in NAMES:
            if row >= col:
                continue
            pairwise[f"{row}_vs_{col}"] = {
                "intersection": int((hits[row] & hits[col]).sum()),
                "union": int((hits[row] | hits[col]).sum()),
                "row_only": int((hits[row] & ~hits[col]).sum()),
                "col_only": int((hits[col] & ~hits[row]).sum()),
                "symmetric_difference": int((hits[row] ^ hits[col]).sum()),
            }
    report = {
        "schema": "genrec.rq2.hit_compensation/1",
        "n_events": int(n),
        "definition": "cell(row,column) = |H_column \\ H_row| = hits by column model missed by row model; diagonal dash",
        "models": list(NAMES),
        "labels": LABELS,
        "matrix": matrix,
        "pairwise": pairwise,
        "source_files": {
            name: {
                "path": str((PER_SAMPLE / f"{name}_top10_hits.npz").relative_to(REPO)),
                "hits_top10": int(hits[name].sum()),
                "sha256": hashlib.sha256(
                    (PER_SAMPLE / f"{name}_top10_hits.npz").read_bytes()
                ).hexdigest(),
            }
            for name in NAMES
        },
    }
    OUT_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    header = "| 原监督方式 \\ 对照方式 | " + " | ".join(LABELS[n] for n in NAMES) + " |"
    sep = "|---|" + "---:|" * len(NAMES)
    rows = []
    for row in NAMES:
        cells = [
            "—" if row == col else str(matrix[row][col])
            for col in NAMES
        ]
        rows.append(f"| {LABELS[row]} | " + " | ".join(cells) + " |")
    text = "\n".join([header, sep, *rows])
    print(text)
    marker = "## 表 3：不同结构监督方式之间的 Top-10 命中补偿"
    existing = REPORT.read_text(encoding="utf-8") if REPORT.is_file() else ""
    if marker not in existing:
        note = [
            "",
            marker,
            "",
            "单元格 `(row, column) = |H_column \\ H_row|`：对照方式命中、原监督方式未命中的样本数；对角线为 —。",
            "",
            text,
            "",
            "- 逐样本输入：`results/research/rq2_full_pipeline/per_sample/<group>_top10_hits.npz`。",
            "- 结构化输出：`results/research/rq2_full_pipeline/hit_compensation.json`；"
            "脚本 `tools/research/rq2_hit_compensation.py`。",
            "",
        ]
        REPORT.write_text(existing + "\n".join(note), encoding="utf-8")


if __name__ == "__main__":
    main()
