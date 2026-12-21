#!/usr/bin/env python3
"""Parse Stage4 prediction dumps into per-sample Top-10 hit NPZ arrays (#1206)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.research.rq2_continuous_report import parse_prediction_file

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/research/rq2_continuous_fusion"
PRED_ROOT = BASE / "stage3_predictions"
OUT = BASE / "per_sample"
ARMS = {
    "G1_uniform": "TIGER_2018_motifgraphsid_G1_uniform_rq",
    "G1": "TIGER_2018_motifgraphsid_G1_rq",
    "G2": "TIGER_2018_motifgraphsid_G2_rq",
    "G1_G2": "TIGER_2018_motifgraphsid_G1_G2_rq",
}
CONTROL_SOURCES = {
    "G_full": ROOT / "results/research/rq2_continuous/per_sample/full_graph_top10_hits.npz",
    "G_uniform": ROOT / "results/research/rq2_continuous/per_sample/uniform_fusion_top10_hits.npz",
    "G": ROOT / "results/research/rq2_continuous/per_sample/task_fusion_top10_hits.npz",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test_targets = pd.read_parquet(
        ROOT / "results/stage0_build_parquet_2018/test.parquet",
        columns=["target"],
    )["target"].astype(np.int64).to_numpy()
    summary = {}
    for name, arm in ARMS.items():
        root = PRED_ROOT / arm / "logs/Amazon_2018_Instruments"
        files = sorted(root.glob("*/predictions/rank0.jsonl"))
        if not files:
            raise FileNotFoundError(f"no rank0.jsonl for {name} under {root}")
        pred = files[-1]
        global_row, target_item, hit10, ranks = parse_prediction_file(pred)
        if len(global_row) != len(test_targets):
            raise ValueError(f"length mismatch {name}")
        if not np.array_equal(target_item, test_targets):
            raise ValueError(f"target order mismatch {name}")
        npz = OUT / f"{name}_top10_hits.npz"
        np.savez_compressed(
            npz,
            global_row=global_row,
            target_item=target_item,
            hit_top10=hit10,
            target_rank=ranks,
        )
        summary[name] = {
            "prediction_path": str(pred.relative_to(ROOT)),
            "npz_path": str(npz.relative_to(ROOT)),
            "hit_top10": int(hit10.sum()),
            "n": int(len(hit10)),
        }
        print(name, summary[name])
    for name, src in CONTROL_SOURCES.items():
        if not src.is_file():
            raise FileNotFoundError(f"missing existing control per-sample array: {src}")
        with np.load(src, allow_pickle=False) as z:
            payload = {k: np.asarray(z[k]) for k in z.files}
        targets = pd.read_parquet(
            ROOT / "results/stage0_build_parquet_2018/test.parquet",
            columns=["target"],
        )["target"].astype(np.int64).to_numpy()
        if "target_item" in payload and not np.array_equal(payload["target_item"], targets):
            raise ValueError(f"target order mismatch for existing control {name}")
        npz = OUT / f"{name}_top10_hits.npz"
        np.savez_compressed(npz, **payload)
        summary[name] = {
            "prediction_path": str(src.relative_to(ROOT)),
            "npz_path": str(npz.relative_to(ROOT)),
            "hit_top10": int(np.asarray(payload["hit_top10"]).sum()),
            "n": int(len(payload["hit_top10"])),
            "source": "existing_rq2_continuous_per_sample_reused_no_retraining",
        }
        print(name, summary[name])
    (BASE / "per_sample_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
