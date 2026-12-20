#!/usr/bin/env python3
"""P4: formal Stage3 comparison for the RMS-normalized radial candidate."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results/research/rq3_revision2"
HYPER_ARM = "TIGER_2018_motifgraphsid_rq3rev2_rms_rq"
HYPER_RUN_ID = "stage2_52bfe52ecff5430b818fb512d055c2fd"
HYPER_SID_SHA = "9caf95a7c5dc2a1cc320616bc163d049d78424b3dd6830d5e30a592e5336e7b0"
HYPER_SID = (
    REPO / "results/stage2_RQ-VAE/_runs" / HYPER_RUN_ID
    / HYPER_ARM / "result/item_sids.json"
)
HYPER_METRIC = (
    REPO / "results/stage2_RQ-VAE" / HYPER_ARM / "stage2_metrics"
    / f"{HYPER_SID_SHA}.json"
)
DIAG_ROOT = OUT_DIR / "stage3_predictions"
PER_SAMPLE_DIR = OUT_DIR / "per_sample"
EUCLID_RQ2 = REPO / "results/research/rq2_full_pipeline/rq2_full_results.json"
EUCLID_PER_SAMPLE = (
    REPO / "results/research/rq2_full_pipeline/per_sample/task_fusion_top10_hits.npz"
)
TRAIN_PATH = REPO / "results/stage0_build_parquet_2018/train.parquet"
N_ITEMS = 9922


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def latest_path(folder: Path, name: str) -> Path:
    matches = sorted(folder.glob("*/" + name))
    if not matches:
        raise FileNotFoundError(f"no {name} under {folder}")
    return matches[-1]


def parse_predictions(path: Path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            rank = item.get("target_rank")
            rows.append((
                int(item["global_row"]), int(item["target_item"]),
                -1 if rank is None else int(rank),
            ))
    rows.sort(key=lambda row: row[0])
    global_rows = np.asarray([row[0] for row in rows], dtype=np.int64)
    target_items = np.asarray([row[1] for row in rows], dtype=np.int64)
    ranks = np.asarray([row[2] for row in rows], dtype=np.int32)
    if not np.array_equal(global_rows, np.arange(len(rows), dtype=np.int64)):
        raise ValueError(f"non-contiguous global_row in {path}")
    return global_rows, target_items, (ranks >= 0) & (ranks < 10), ranks


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    discordant = a_only + b_only
    p = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5).pvalue)
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return {
        "a_hits": int(a.sum()),
        "b_hits": int(b.sum()),
        "a_only": a_only,
        "b_only": b_only,
        "discordant": discordant,
        "intersection": inter,
        "union": union,
        "jaccard": float(inter / union) if union else None,
        "delta_pp": float(100.0 * (a.mean() - b.mean())),
        "mcnemar_exact_p": p,
        "n_events": int(a.size),
    }


def bootstrap_delta_ci(a: np.ndarray, b: np.ndarray, *, seed: int = 42,
                       n_boot: int = 2000) -> dict:
    diff = a.astype(np.int8) - b.astype(np.int8)
    n = int(diff.size)
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot, dtype=np.float64)
    chunk = 100
    for start in range(0, n_boot, chunk):
        count = min(chunk, n_boot - start)
        indices = rng.integers(0, n, size=(count, n))
        estimates[start:start + count] = diff[indices].mean(axis=1)
    return {
        "bootstrap_samples": int(n_boot),
        "seed": int(seed),
        "delta_pp_ci95_low": float(100.0 * np.quantile(estimates, 0.025)),
        "delta_pp_ci95_high": float(100.0 * np.quantile(estimates, 0.975)),
    }


def item_behavior_counts():
    frame = pd.read_parquet(TRAIN_PATH)
    last = frame.groupby("user", sort=False).tail(1)
    support = Counter()
    popularity = Counter()
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(x) for x in history] + [int(target)]
        for left, right in zip(sequence[:-1], sequence[1:]):
            if left == right:
                continue
            support[left] += 1
            popularity[right] += 1
    return (
        np.asarray([support[i] for i in range(N_ITEMS)], dtype=np.int64),
        np.asarray([popularity[i] for i in range(N_ITEMS)], dtype=np.int64),
    )


def strata_eval(name: str, values: np.ndarray, edges, labels,
                euclid_hit10: np.ndarray, hyper_hit10: np.ndarray):
    rows = []
    for idx, label_text in enumerate(labels):
        if idx == 0:
            mask = values <= edges[0]
        elif idx == len(labels) - 1:
            mask = values > edges[-1]
        else:
            mask = (values > edges[idx - 1]) & (values <= edges[idx])
        if not mask.any():
            rows.append({"bin": label_text, "events": 0})
            continue
        row = {"bin": label_text, "events": int(mask.sum())}
        for model_name, hit in (
            ("euclidean", euclid_hit10), ("radial_hyperbolic", hyper_hit10)
        ):
            row[f"{model_name}_hits"] = int(hit[mask].sum())
            row[f"{model_name}_rate"] = float(hit[mask].mean())
        row["delta_pp"] = float(
            100.0 * (hyper_hit10[mask].mean() - euclid_hit10[mask].mean())
        )
        row["mcnemar_p"] = mcnemar_exact(hyper_hit10[mask], euclid_hit10[mask])[
            "mcnemar_exact_p"
        ]
        rows.append(row)
    return {"stratum": name, "bins": rows}


def formal_info(variant: str, sid_sha: str, metric: Path, run_id: str):
    tf = latest_path(
        REPO / "results/stage3_T5Train" / variant / "logs/Amazon_2018_Instruments",
        "test_final.json",
    )
    data = json.loads(tf.read_text(encoding="utf-8"))
    metric_data = json.loads(metric.read_text(encoding="utf-8"))
    return {
        "variant": variant,
        "stage2_run_id": run_id,
        "sid_sha256": sid_sha,
        "stage2_metrics": {
            key: metric_data.get(key) for key in (
                "items", "l1_distinct", "distinct_l2_prefixes",
                "distinct_l3_triples", "l1_collision", "l2_collision",
                "l3_collision", "l4_collision", "conditional_g3_bits",
                "l1_hard_er", "l1_positive_hit_rate",
                "l1_negative_hit_probability", "max_bucket_by_level",
                "codebook_occupancy", "entropy_bits",
            )
        },
        "test_final": str(tf),
        "test_final_sha256": sha256(tf),
        "metrics": {
            "R@5": float(data["test_recall@5"]),
            "R@10": float(data["test_recall@10"]),
            "NDCG@5": float(data["test_ndcg@5"]),
            "NDCG@10": float(data["test_ndcg@10"]),
        },
        "n_eval": int(data["n_eval"]),
        "checkpoint": data["best_checkpoint"],
        "checkpoint_sha256": data["stage3_checkpoint_sha256"],
        "count_only": bool(data.get("stage3_count_only", False)),
        "layer_hits": data.get("layer_hits"),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    rq2 = json.loads(EUCLID_RQ2.read_text(encoding="utf-8"))
    euclid_group = rq2["groups"]["task_fusion"]
    euclid_formal_raw = euclid_group["formal"]
    euclid_info = {
        "variant": euclid_group["variant"],
        "stage2_run_id": euclid_group["stage2_run_id"],
        "sid_sha256": euclid_group["sid_sha256"],
        "stage2_metrics": json.loads(
            (REPO / "results/stage2_RQ-VAE" / euclid_group["variant"]
             / "stage2_metrics" / f"{euclid_group['sid_sha256']}.json").read_text()
        ),
        "test_final": euclid_formal_raw["test_final"],
        "test_final_sha256": euclid_formal_raw["test_final_sha256"],
        "metrics": euclid_formal_raw["metrics"],
        "n_eval": euclid_formal_raw["n_eval"],
        "checkpoint": euclid_formal_raw["checkpoint"],
        "checkpoint_sha256": euclid_formal_raw["checkpoint_sha256"],
        "count_only": euclid_formal_raw["count_only"],
        "layer_hits": euclid_formal_raw["layer_hits"],
    }
    hyper_info = formal_info(
        HYPER_ARM, HYPER_SID_SHA, HYPER_METRIC, HYPER_RUN_ID
    )
    diag_base = DIAG_ROOT / HYPER_ARM / "logs/Amazon_2018_Instruments"
    hyper_diag_tf = latest_path(diag_base, "test_final.json")
    hyper_pred_path = hyper_diag_tf.parent / "predictions" / "rank0.jsonl"
    hyper_diag_data = json.loads(hyper_diag_tf.read_text(encoding="utf-8"))
    hyper_diag_metrics = {
        key: float(hyper_diag_data[key]) for key in (
            "test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10"
        )
    }
    global_rows, target_items_hyper, hyper_hit10, hyper_ranks = parse_predictions(
        hyper_pred_path
    )
    np.savez_compressed(
        PER_SAMPLE_DIR / "rq3rev2_rms_top10_hits.npz",
        global_row=global_rows,
        target_item=target_items_hyper,
        hit_top10=hyper_hit10,
        target_rank=hyper_ranks,
    )
    with np.load(EUCLID_PER_SAMPLE, allow_pickle=False) as data:
        euclid_global = np.asarray(data["global_row"], dtype=np.int64)
        target_items_euclid = np.asarray(data["target_item"], dtype=np.int64)
        euclid_hit10 = np.asarray(data["hit_top10"], dtype=bool)
    if not np.array_equal(euclid_global, global_rows):
        raise ValueError("global_row mismatch between Euclidean and radial diagnostics")
    if not np.array_equal(target_items_euclid, target_items_hyper):
        raise ValueError("target_item mismatch between Euclidean and radial diagnostics")
    formal_expected = int(round(hyper_info["metrics"]["R@10"] * hyper_info["n_eval"]))
    layer_full = (
        hyper_info["layer_hits"].get("full")
        if isinstance(hyper_info.get("layer_hits"), dict) else None
    )
    diag_metrics_match = all(
        abs(hyper_info["metrics"][key] - hyper_diag_metrics[metric_key]) <= 1e-12
        for key, metric_key in (
            ("R@5", "test_recall@5"), ("R@10", "test_recall@10"),
            ("NDCG@5", "test_ndcg@5"), ("NDCG@10", "test_ndcg@10"),
        )
    )
    diag_hit_match = int(hyper_hit10.sum()) == formal_expected and (
        layer_full is None or int(hyper_hit10.sum()) == int(layer_full)
    )
    if not diag_metrics_match or not diag_hit_match:
        raise RuntimeError("diagnostic Stage3 predictions disagree with formal test_final")
    paired = mcnemar_exact(hyper_hit10, euclid_hit10)
    paired_ci = bootstrap_delta_ci(hyper_hit10, euclid_hit10)
    support, popularity = item_behavior_counts()
    event_support = support[target_items_hyper]
    event_popularity = popularity[target_items_hyper]
    strata = [
        strata_eval(
            "target_outgoing_transition_support",
            event_support,
            [0, 4, 19, 99],
            ["support=0", "support 1-4", "support 5-19", "support 20-99", "support >=100"],
            euclid_hit10, hyper_hit10,
        ),
        strata_eval(
            "target_incoming_popularity",
            event_popularity,
            [49, 199, 499],
            ["popularity <=49", "popularity 50-199", "popularity 200-499",
             "popularity >=500"],
            euclid_hit10, hyper_hit10,
        ),
    ]
    # 3.9 compensation matrix for the two models (row missed, column hit).
    compensation = {
        "hyper_minus_euclid": {
            "hyper_only": int((hyper_hit10 & ~euclid_hit10).sum()),
            "euclid_only": int((~hyper_hit10 & euclid_hit10).sum()),
            "both": int((hyper_hit10 & euclid_hit10).sum()),
            "neither": int((~hyper_hit10 & ~euclid_hit10).sum()),
        },
        "matrix": {
            "euclidean": {
                "euclidean": None,
                "radial_hyperbolic": int((hyper_hit10 & ~euclid_hit10).sum()),
            },
            "radial_hyperbolic": {
                "euclidean": int((euclid_hit10 & ~hyper_hit10).sum()),
                "radial_hyperbolic": None,
            },
        },
    }
    report = {
        "schema": "genrec.rq3rev2.p4_stage3/1",
        "dataset": "Amazon_2018_Instruments",
        "n_eval": hyper_info["n_eval"],
        "euclidean": euclid_info,
        "radial_hyperbolic": {
            **hyper_info,
            "stage2_metrics_record": str(HYPER_METRIC.relative_to(REPO)),
            "diagnostic_test_final": str(hyper_diag_tf),
            "diagnostic_metrics": hyper_diag_metrics,
            "diagnostic_metrics_match_formal": bool(diag_metrics_match),
            "diagnostic_predictions": str(hyper_pred_path),
            "diagnostic_predictions_sha256": sha256(hyper_pred_path),
            "diagnostic_top10_hit_count_match": bool(diag_hit_match),
        },
        "paired_significance": {
            "direction": "radial_hyperbolic vs euclidean",
            **paired,
            **paired_ci,
        },
        "hit_compensation": compensation,
        "strata": strata,
    }
    out_path = OUT_DIR / "p4_stage3_results.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "out": str(out_path),
        "euclid": euclid_info["metrics"],
        "radial_hyperbolic": hyper_info["metrics"],
        "paired": report["paired_significance"],
        "diag_metrics_match": diag_metrics_match,
        "diag_hit_match": diag_hit_match,
        "strata": strata,
        "compensation": compensation,
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
