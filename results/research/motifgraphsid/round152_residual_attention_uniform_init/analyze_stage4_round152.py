#!/usr/bin/env python3
"""Round 152: collect G4 Stage4 test metrics and optional per-sample comparisons."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[4]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research.rq2_continuous_report import parse_prediction_file

HERE = Path(__file__).resolve().parent
ARM = "TIGER_2018_motifgraphsid_G4_residual_uniform_init_frozen_proj_rq"
G3_ARM = "TIGER_2018_motifgraphsid_G3_uniform_init_frozen_proj_rq"
G_UNIFORM_ARM = "TIGER_2018_motifgraphsid_G_uniform_rq"
G3_PER_SAMPLE = (
    ROOT
    / "results/research/motifgraphsid/round151_adaptive_uniform_init"
    / f"{G3_ARM}_top10_hits.npz"
)
CONTROL_PER_SAMPLE = {
    "G_full": ROOT / "results/research/rq2_continuous_fusion/per_sample/G_full_top10_hits.npz",
    "G_uniform": ROOT / "results/research/rq2_continuous_fusion/per_sample/G_uniform_top10_hits.npz",
    "G": ROOT / "results/research/rq2_continuous_fusion/per_sample/G_top10_hits.npz",
    "G1_uniform": ROOT / "results/research/rq2_continuous_fusion/per_sample/G1_uniform_top10_hits.npz",
    "G1": ROOT / "results/research/rq2_continuous_fusion/per_sample/G1_top10_hits.npz",
    "G2": ROOT / "results/research/rq2_continuous_fusion/per_sample/G2_top10_hits.npz",
    "G1_G2": ROOT / "results/research/rq2_continuous_fusion/per_sample/G1_G2_top10_hits.npz",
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


def mcnemar_and_bootstrap(a: np.ndarray, b: np.ndarray, *, seed: int = 42, reps: int = 4000) -> dict:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"hit vector shape mismatch {a.shape} vs {b.shape}")
    plus = int(np.sum(a & ~b))
    minus = int(np.sum(~a & b))
    discordant = plus + minus
    p = 1.0 if discordant == 0 else float(binomtest(plus, discordant, 0.5).pvalue)
    n = a.size
    delta = float(np.mean(a) - np.mean(b))
    rng = np.random.default_rng(int(seed))
    counts = rng.multinomial(n, [plus / n, minus / n, (n - plus - minus) / n], size=int(reps))
    boot = 100.0 * (counts[:, 0] - counts[:, 1]) / n
    return {
        "n": int(n),
        "hits_a": int(a.sum()),
        "hits_b": int(b.sum()),
        "a_only": plus,
        "b_only": minus,
        "delta_pp": delta * 100.0,
        "mcnemar_exact_p": p,
        "bootstrap_ci95_pp": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "bootstrap_reps": int(reps),
        "bootstrap_seed": int(seed),
    }


def latest_test_final(arm: str) -> Path:
    files = sorted(
        (ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments").glob(
            "*/test_final.json"
        ),
        key=lambda p: p.stat().st_mtime,
    )
    if not files:
        raise FileNotFoundError(f"test_final missing for {arm}")
    return files[-1]


def main() -> None:
    tf_path = latest_test_final(ARM)
    tf = json.loads(tf_path.read_text())
    metrics = {k: tf[k] for k in METRIC_KEYS if k in tf}
    g3_tf_path = latest_test_final(G3_ARM)
    g3_tf = json.loads(g3_tf_path.read_text())
    uniform_candidates = []
    for p in (
        ROOT
        / "results/stage3_T5Train"
        / G_UNIFORM_ARM
        / "logs/Amazon_2018_Instruments"
    ).glob("*/test_final.json"):
        data = json.loads(p.read_text())
        cfg = data.get("stage3_input_config") or {}
        if (
            int(cfg.get("vocab_size", -1)) == 791
            and int(cfg.get("eos_token_id", -1)) == 790
            and data.get("sid_sha256")
            == "7a67459e16696e500bc3df5911ffaaf65889e48d555199b07095a4cb772d6fb0"
        ):
            uniform_candidates.append((p.stat().st_mtime, p, data))
    if not uniform_candidates:
        raise FileNotFoundError("native dynamic G_uniform test_final missing")
    _, uniform_tf_path, uniform_tf = sorted(
        uniform_candidates, key=lambda item: item[0]
    )[-1]

    pred_files = sorted(
        (HERE / "stage4_predictions" / ARM / "logs/Amazon_2018_Instruments").glob(
            "*/predictions/rank0.jsonl"
        )
    )
    per_sample = {
        "available": bool(pred_files),
        "reason": None
        if pred_files
        else "Stage4 MCP launched count-only (GENREC_COUNT_ONLY=1); predictions/trace not emitted by policy.",
        "prediction_path": None,
        "per_sample_npz": None,
        "hits_top10": None,
        "comparisons": None,
    }
    if pred_files:
        test_targets = pd.read_parquet(
            ROOT / "results/stage0_build_parquet_2018/test.parquet", columns=["target"]
        )["target"].astype(np.int64).to_numpy()
        pred = pred_files[-1]
        global_row, target_item, hit10, ranks = parse_prediction_file(pred)
        if len(global_row) != len(test_targets) or not np.array_equal(target_item, test_targets):
            raise ValueError("G4 prediction target ordering mismatch")
        npz_out = HERE / f"{ARM}_top10_hits.npz"
        np.savez_compressed(
            npz_out,
            global_row=global_row,
            target_item=target_item,
            hit_top10=hit10,
            target_rank=ranks,
        )
        g4_hits = np.asarray(hit10, dtype=bool)
        controls = {}
        for name, path in CONTROL_PER_SAMPLE.items():
            with np.load(path, allow_pickle=False) as z:
                controls[name] = np.asarray(z["hit_top10"], dtype=bool)
        with np.load(G3_PER_SAMPLE, allow_pickle=False) as z:
            controls["G3"] = np.asarray(z["hit_top10"], dtype=bool)
        per_sample = {
            "available": True,
            "reason": None,
            "prediction_path": str(pred.relative_to(ROOT)),
            "per_sample_npz": str(npz_out.relative_to(ROOT)),
            "hits_top10": int(g4_hits.sum()),
            "comparisons": {
                f"G4_vs_{name}": mcnemar_and_bootstrap(g4_hits, hits)
                for name, hits in controls.items()
            },
        }

    result = {
        "schema": "genrec.round152.stage4/1",
        "g4": {
            "arm": ARM,
            "test_final": str(tf_path.relative_to(ROOT)),
            "test_final_sha256": sha256(tf_path),
            "metrics": metrics,
            "count_only": bool(tf.get("stage3_count_only")),
            "layout": {
                "vocab_size": tf["stage3_input_config"]["vocab_size"],
                "eos_token_id": tf["stage3_input_config"]["eos_token_id"],
            },
            "per_sample": per_sample,
        },
        "G3": {
            "arm": G3_ARM,
            "test_final": str(g3_tf_path.relative_to(ROOT)),
            "metrics": {k: g3_tf[k] for k in METRIC_KEYS if k in g3_tf},
            "layout": {
                "vocab_size": g3_tf["stage3_input_config"]["vocab_size"],
                "eos_token_id": g3_tf["stage3_input_config"]["eos_token_id"],
            },
        },
        "G_uniform": {
            "arm": G_UNIFORM_ARM,
            "test_final": str(uniform_tf_path.relative_to(ROOT)),
            "metrics": {k: uniform_tf[k] for k in METRIC_KEYS if k in uniform_tf},
            "layout": {
                "vocab_size": uniform_tf["stage3_input_config"]["vocab_size"],
                "eos_token_id": uniform_tf["stage3_input_config"]["eos_token_id"],
            },
        },
        "aggregate_deltas_pp": {
            "G4_minus_G_uniform": {
                key: 100.0 * (float(metrics[key]) - float(uniform_tf[key]))
                for key in ("test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10")
            },
            "G4_minus_G3": {
                key: 100.0 * (float(metrics[key]) - float(g3_tf[key]))
                for key in ("test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10")
            },
        },
        "stage5_collect": json.loads((HERE / "stage5_collect.log").read_text())
        if (HERE / "stage5_collect.log").is_file()
        else None,
    }
    out = HERE / "stage4_round152_results.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "G4": {
                    "r5": metrics["test_recall@5"],
                    "r10": metrics["test_recall@10"],
                    "ndcg5": metrics["test_ndcg@5"],
                    "ndcg10": metrics["test_ndcg@10"],
                    "count_only": per_sample["available"] is False,
                },
                "G3": {"r10": g3_tf["test_recall@10"]},
                "G_uniform": {
                    "r5": uniform_tf["test_recall@5"],
                    "r10": uniform_tf["test_recall@10"],
                    "ndcg5": uniform_tf["test_ndcg@5"],
                    "ndcg10": uniform_tf["test_ndcg@10"],
                },
                "deltas_pp": result["aggregate_deltas_pp"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
