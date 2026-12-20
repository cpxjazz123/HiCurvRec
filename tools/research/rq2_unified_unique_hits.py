#!/usr/bin/env python3
"""Compute unified per-sample unique Top-10 hits for RQ2 models.

Five-group unified unique means a sample hit by model g and by none of the
other four models in {p4, k13, c4, uniform_fusion, task_fusion}.  Seven-group
unified unique adds full_graph and tiger to the "other models" exclusion set.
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
OUT_JSON = REPO / "results" / "research" / "rq2_full_pipeline" / "unified_unique_hits.json"
REPORT = REPO / "results" / "research" / "rq2_full_pipeline" / "REPORT_RQ2_FULL_PIPELINE.md"
NAMES = (
    "tiger",
    "full_graph",
    "p4",
    "k13",
    "c4",
    "uniform_fusion",
    "task_fusion",
)
FIVE_GROUPS = ("p4", "k13", "c4", "uniform_fusion", "task_fusion")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_hits():
    hits = {}
    global_row = None
    target_item = None
    files = {}
    for name in NAMES:
        path = PER_SAMPLE / f"{name}_top10_hits.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as data:
            row = np.asarray(data["global_row"], dtype=np.int64)
            target = np.asarray(data["target_item"], dtype=np.int64)
            hit = np.asarray(data["hit_top10"], dtype=bool)
        if global_row is None:
            global_row = row
            target_item = target
        else:
            if not np.array_equal(global_row, row) or not np.array_equal(target_item, target):
                raise ValueError(f"event alignment mismatch for {name}")
        hits[name] = hit
        files[name] = {
            "path": str(path.relative_to(REPO)),
            "sha256": sha256(path),
            "n_events": int(row.size),
            "hits_top10": int(hit.sum()),
        }
    return hits, files, global_row, target_item


def main() -> None:
    hits, files, global_row, target_item = load_hits()
    n_events = int(global_row.size)
    hit_matrix = np.stack([hits[name] for name in NAMES], axis=0)
    hit_count_per_event = hit_matrix.sum(axis=0)
    per_model = {}
    for name in NAMES:
        mask_hit = hits[name]
        others_five = np.stack(
            [hits[other] for other in FIVE_GROUPS if other != name], axis=0
        ).any(axis=0) if name in FIVE_GROUPS else None
        others_seven = np.stack(
            [hits[other] for other in NAMES if other != name], axis=0
        ).any(axis=0)
        per_model[name] = {
            "total_hits_top10": int(mask_hit.sum()),
            "five_group_unified_unique_hits": (
                int((mask_hit & ~others_five).sum()) if others_five is not None else None
            ),
            "five_group_unified_unique_rate": (
                float((mask_hit & ~others_five).mean()) if others_five is not None else None
            ),
            "seven_group_unified_unique_hits": int((mask_hit & ~others_seven).sum()),
            "seven_group_unified_unique_rate": float((mask_hit & ~others_seven).mean()),
        }
    # Also report the analogous "five" restricted to the five models excluding
    # tiger, for transparency about the non-single structural groups.
    structural_names = ("full_graph", "p4", "k13", "c4", "uniform_fusion", "task_fusion")
    structural_unified = {}
    for name in structural_names:
        others = np.stack(
            [hits[other] for other in structural_names if other != name], axis=0
        ).any(axis=0)
        structural_unified[name] = int((hits[name] & ~others).sum())
    report = {
        "schema": "genrec.rq2.unified_unique_hits/1",
        "n_events": n_events,
        "any_model_hits": int((hit_count_per_event > 0).sum()),
        "all_seven_hit": int((hit_count_per_event == 7).sum()),
        "events_with_exactly_one_model_hit": int((hit_count_per_event == 1).sum()),
        "definitions": {
            "five_group": (
                "hit by this model and by none of the other four models in "
                "{p4, k13, c4, uniform_fusion, task_fusion}"
            ),
            "seven_group": (
                "hit by this model and by none of the other six models in "
                "{tiger, full_graph, p4, k13, c4, uniform_fusion, task_fusion}"
            ),
        },
        "per_model": per_model,
        "structural_six_unified_unique_hits": structural_unified,
        "per_sample_files": files,
        "test_event_identity": {
            "global_row_sha256": hashlib.sha256(global_row.tobytes()).hexdigest(),
            "target_item_sha256": hashlib.sha256(target_item.tobytes()).hexdigest(),
        },
    }
    OUT_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))

    # Append the unified table to the RQ2 report if not already present.
    marker = "## 七组统一独有命中数（每模型命中且其余模型均未命中）"
    text = REPORT.read_text(encoding="utf-8") if REPORT.is_file() else ""
    if marker not in text:
        lines = [
            "",
            marker,
            "",
            "| 模型 | Top-10 总命中 | 五组统一独有命中 | 七组统一独有命中 |",
            "|---|---:|---:|---:|",
        ]
        labels = {
            "tiger": "TIGER",
            "full_graph": "完整共购图",
            "p4": "四节点链 P4",
            "k13": "三叶星形 K1,3",
            "c4": "无弦四环 C4",
            "uniform_fusion": "多模体均匀融合",
            "task_fusion": "多模体任务导向融合",
        }
        for name in NAMES:
            row = per_model[name]
            five = row["five_group_unified_unique_hits"]
            lines.append(
                f"| {labels[name]} | {row['total_hits_top10']} | "
                f"{'—' if five is None else five} | "
                f"{row['seven_group_unified_unique_hits']} |"
            )
        lines.extend([
            "",
            "- 五组定义：在 `{p4, k13, c4, uniform_fusion, task_fusion}` 中仅本模型命中；TIGER/完整共购图不属于该五组，故不填。",
            "- 七组定义：在 `{tiger, full_graph, p4, k13, c4, uniform_fusion, task_fusion}` 七组中仅本模型命中。",
            "- 逐样本 NPZ：`results/research/rq2_full_pipeline/per_sample/<group>_top10_hits.npz`（7 个文件已入库）。",
            "- 结构化重算 JSON：`results/research/rq2_full_pipeline/unified_unique_hits.json`；"
            "脚本 `tools/research/rq2_unified_unique_hits.py`。",
            "",
        ])
        REPORT.write_text(text + "\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
