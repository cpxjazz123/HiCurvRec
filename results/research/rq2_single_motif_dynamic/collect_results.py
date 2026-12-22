#!/usr/bin/env python3
"""Issue 1208: collect native dynamic-vocab single-motif Stage4 results and RQ2 table."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research.rq2_continuous_report import parse_prediction_file

HERE = Path(__file__).resolve().parent
MOTIFS = {
    "p4": {
        "arm": "TIGER_2018_motifgraphsid_G_p4_rq",
        "label": "四节点链 P4",
    },
    "k13": {
        "arm": "TIGER_2018_motifgraphsid_G_k13_rq",
        "label": "三叶星形 K1,3",
    },
    "c4": {
        "arm": "TIGER_2018_motifgraphsid_G_c4_rq",
        "label": "无弦四环 C4",
    },
}
METRIC_KEYS = (
    "test_recall@5",
    "test_recall@10",
    "test_ndcg@5",
    "test_ndcg@10",
    "n_eval",
    "layer_hits",
    "stage3_checkpoint_sha256",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_dynamic_test_final(arm: str, vocab_size: int, eos: int) -> Path:
    candidates = []
    root = ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments"
    for path in root.glob("*/test_final.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = data.get("stage3_input_config") or {}
        if int(cfg.get("vocab_size", -1)) == int(vocab_size) and int(cfg.get("eos_token_id", -1)) == int(eos):
            candidates.append((path.stat().st_mtime, path))
    if not candidates:
        raise FileNotFoundError(f"no native dynamic test_final for {arm} vocab={vocab_size} eos={eos}")
    return sorted(candidates, key=lambda item: item[0])[-1][1]


def years_metrics(data: dict) -> dict:
    return {key: data.get(key) for key in METRIC_KEYS if key in data}


def main() -> None:
    layout = json.loads((HERE / "layout_verification.json").read_text(encoding="utf-8"))
    historical = json.loads((ROOT / "results/research/rq2_continuous/official_results.json").read_text(encoding="utf-8"))
    test_targets = pd.read_parquet(
        ROOT / "results/stage0_build_parquet_2018/test.parquet", columns=["target"]
    )["target"].astype(np.int64).to_numpy()
    results = {}
    for key, cfg in MOTIFS.items():
        info = layout[key]
        dynamic_layout = info["token_layout"]
        tf_path = latest_dynamic_test_final(
            cfg["arm"], dynamic_layout["vocab_size"], dynamic_layout["eos_token_id"]
        )
        tf = json.loads(tf_path.read_text(encoding="utf-8"))
        fixed = historical["groups"][key]["formal"]
        metrics = years_metrics(tf)
        fixed_metrics = fixed["metrics"]
        deltas = {
            name: 100.0 * (float(metrics[dyn_key]) - float(fixed_metrics[fixed_key]))
            for name, dyn_key, fixed_key in (
                ("recall@5_pp", "test_recall@5", "R@5"),
                ("recall@10_pp", "test_recall@10", "R@10"),
                ("ndcg@5_pp", "test_ndcg@5", "NDCG@5"),
                ("ndcg@10_pp", "test_ndcg@10", "NDCG@10"),
            )
        }
        # per-sample top10 array from diagnostic prediction dump
        pred_root = HERE / "predictions" / cfg["arm"] / "logs/Amazon_2018_Instruments"
        pred_files = sorted(pred_root.glob("*/predictions/rank0.jsonl"), key=lambda p: p.stat().st_mtime)
        per_sample = {
            "available": False,
            "reason": "diagnostic test-only prediction dump not found",
        }
        if pred_files:
            pred = pred_files[-1]
            global_row, target_item, hit10, ranks = parse_prediction_file(pred)
            if len(global_row) != len(test_targets) or not np.array_equal(target_item, test_targets):
                raise ValueError(f"{key}: prediction target ordering/length mismatch")
            out_dir = HERE / "per_sample"
            out_dir.mkdir(parents=True, exist_ok=True)
            npz = out_dir / f"{key}_top10_hits.npz"
            np.savez_compressed(
                npz,
                global_row=global_row,
                target_item=target_item,
                hit_top10=hit10,
                target_rank=ranks,
            )
            per_sample = {
                "available": True,
                "prediction_path": str(pred.relative_to(ROOT)),
                "per_sample_npz": str(npz.relative_to(ROOT)),
                "per_sample_sha256": sha256(npz),
                "hits_top10": int(np.asarray(hit10).sum()),
                "n": int(len(hit10)),
                "same_test_sample_order": True,
                "test_target_sha256": sha256(ROOT / "results/stage0_build_parquet_2018/test.parquet"),
            }
        results[key] = {
            "label": cfg["label"],
            "arm": cfg["arm"],
            "stage2_run_id": info["stage2_run_id"],
            "sid_path": info["sid_path"],
            "sid_sha256": info["sid_sha256"],
            "stage3_checkpoint_sha256": info["stage3_checkpoint_sha256"],
            "raw_sid_max_by_col": info["raw_sid_max_by_col"],
            "max_raw_token": info["max_raw_token"],
            "token_layout": dynamic_layout,
            "test_final": str(tf_path.relative_to(ROOT)),
            "test_final_sha256": sha256(tf_path),
            "stage3_run_id": tf.get("stage3_run_id"),
            "metrics": metrics,
            "fixed_vocab_reference": {
                "test_final": fixed["test_final"],
                "metrics": fixed_metrics,
                "sid_sha256": fixed["sid_sha256"],
            },
            "dynamic_minus_fixed_pp": deltas,
            "per_sample": per_sample,
        }
        print(key, metrics["test_recall@10"], dynamic_layout["vocab_size"], deltas)

    # RQ2 same-protocol comparison table (native dynamic vocab only; traceable existing arms)
    table = {}
    fusion_path = ROOT / "results/research/rq2_continuous_fusion/stage4_results.json"
    if fusion_path.is_file():
        fusion = json.loads(fusion_path.read_text(encoding="utf-8"))
        for name, rec in fusion.get("arms", {}).items():
            table[name] = {
                "category": "multi_motif_fusion",
                "source": "results/research/rq2_continuous_fusion/stage4_results.json",
                "arm": rec.get("arm"),
                "test_final": rec.get("test_final"),
                "layout": rec.get("layout") or rec.get("token_layout"),
                "metrics": rec.get("metrics"),
                "sid_sha256": rec.get("sid_sha256"),
            }
    for key in ("p4", "k13", "c4"):
        r = results[key]
        table[key] = {
            "category": "single_motif",
            "source": r["test_final"],
            "arm": r["arm"],
            "test_final": r["test_final"],
            "layout": r["token_layout"],
            "metrics": r["metrics"],
            "sid_sha256": r["sid_sha256"],
        }
    # Add dynamic G9/G_direct_uniform completed in issue1207/round157
    extra = {
        "G9": (
            "TIGER_2018_motifgraphsid_G9_attention_kl_anchor_rq",
            "results/stage3_T5Train/TIGER_2018_motifgraphsid_G9_attention_kl_anchor_rq/logs/Amazon_2018_Instruments/Dec-22-2026_06-23-28/test_final.json",
            "round157",
        ),
        "G_direct_uniform": (
            "TIGER_2018_motifgraphsid_G_direct_uniform_rq",
            "results/research/issue1207/stage4_test_final.json",
            "issue1207",
        ),
    }
    for name, (arm, rel, source) in extra.items():
        p = ROOT / rel
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            cfg = data.get("stage3_input_config") or {}
            table[name] = {
                "category": "multi_motif_fusion",
                "source": source,
                "arm": arm,
                "test_final": rel,
                "layout": {
                    "vocab_size": cfg.get("vocab_size"),
                    "eos_token_id": cfg.get("eos_token_id"),
                },
                "metrics": years_metrics(data),
                "sid_sha256": data.get("sid_sha256"),
            }
    table["TIGER_native_dynamic"] = {
        "category": "no_structure",
        "status": "MISSING",
        "reason": "No traceable native dynamic-vocab TIGER Stage4 result; legacy TIGER 808/807 is historical reference only and excluded from formal table.",
    }
    out = {
        "schema": "genrec.issue1208.results/1",
        "issue": 1208,
        "mode": "native_dynamic_vocab_stage4_only",
        "single_motifs": results,
        "rq2_same_protocol_table": table,
        "fixed_vocab_comparison_note": "Deltas compare each native dynamic rerun to its historical fixed 791/790 Stage4 result; SID unchanged.",
        "token_layout_test_receipt": str((HERE / "token_layout_test.txt").relative_to(ROOT)),
        "layout_verification": str((HERE / "layout_verification.json").relative_to(ROOT)),
    }
    (HERE / "RESULTS.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {HERE / 'RESULTS.json'}")


if __name__ == "__main__":
    main()
