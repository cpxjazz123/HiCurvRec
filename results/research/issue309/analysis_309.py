"""Issue #309: retained item relations and paired Stage3 hits across the 2018 SIDs.

Read-only. Recomputes each published R@10 from the archived per-sample predictions, then splits
samples by whether the anchor->target relation shares the L1 (and L2) prefix under each SID, and
reconciles the four-class contributions to the high-vs-low recall difference.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, ".")
from tools.issue252.final_evaluation import load_sid

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
TEST = REPO / "results/stage0_build_parquet_2018/test.parquet"
N_ITEMS = 9922
TEST_ROWS = 24772
BOOTSTRAP = 2000
SEED = 42

MODELS = {
    "base": ("TIGER_2018_base_rq", "stage2_d53fd9d9f0424bf7aa96268ca69b4f39",
             "TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44"),
    "rq": ("TIGER_2018_rq", "stage2_efc25b9de1ce4b22aa1479fd507ae298",
           "TIGER_2018_rq/logs/Amazon_2018_Instruments/Nov-29-2026_16-13-18"),
    "beh2ad": ("TIGER_2018_beh_rq", "stage2_2ad97bf6f33e4fdc855d67efa98de7b5",
               "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_18-06-33"),
    "behdcb": ("TIGER_2018_beh_rq", "stage2_dcb688995daf439fa1d4dbf6e7784253",
               "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18"),
    "rgeo": ("TIGER_2018_rgeo_rq", "stage2_c50035b661664f96aac6c2edfb6e0978",
             "TIGER_2018_rgeo_rq/logs/Amazon_2018_Instruments/Nov-29-2026_21-00-13"),
    "brM2": ("TIGER_2018_brM2_rq", "stage2_c9e24823fa7e492d9cfe6d2e12600734",
             "TIGER_2018_brM2_rq/logs/Amazon_2018_Instruments/Nov-30-2026_00-36-35"),
    "brLH": ("TIGER_2018_brLH_rq", "stage2_64407d56c4ee4e8c9c79146e3bc62115",
             "TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13"),
}
CLASSES = ("both", "high_only", "low_only", "neither")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(name: str) -> dict:
    arm, run_id, generation = MODELS[name]
    result = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result"
    sid = load_sid(result / "item_sids.json", N_ITEMS, (256, 256, 256))
    final = json.loads((REPO / "results/stage3_T5Train" / generation / "test_final.json").read_text())
    predictions = [json.loads(line) for line in
                   (REPO / "results/stage3_T5Train" / generation / "predictions/rank0.jsonl").open()
                   if line.strip()]
    assert len(predictions) == TEST_ROWS
    hits = np.array([row["target_rank"] is not None for row in predictions])
    published = float(final["test_recall@10"])
    recomputed = float(hits.mean())
    assert abs(recomputed - published) < 1e-9, (name, recomputed, published)
    return {"sid": sid, "hits": hits, "r10": published, "sid_sha256": sha(result / "item_sids.json"),
            "targets": np.array([row["target_item"] for row in predictions]),
            "global_rows": np.array([row["global_row"] for row in predictions])}


def prefix_classes(a_sid, b_sid, examples, level):
    shared_a = np.zeros(len(examples), dtype=bool)
    shared_b = np.zeros(len(examples), dtype=bool)
    anchors = np.zeros(len(examples), dtype=np.int64)
    targets = np.zeros(len(examples), dtype=np.int64)
    for index, example in enumerate(examples):
        history = list(example["history"])
        if not history:
            continue
        anchor, target = int(history[-1]), int(example["target"])
        anchors[index], targets[index] = anchor, target
        shared_a[index] = tuple(a_sid[anchor][:level]) == tuple(a_sid[target][:level])
        shared_b[index] = tuple(b_sid[anchor][:level]) == tuple(b_sid[target][:level])
    return shared_a, shared_b, anchors, targets


def main() -> int:
    table = pq.read_table(TEST, columns=["user", "history", "seen_history", "target"]).to_pylist()
    users = np.array([row["user"] for row in table])
    models = {name: load_model(name) for name in MODELS}
    report = {"schema": "genrec.issue309.analysis/1", "test_sha256": sha(TEST),
              "models": {name: {"r10": record["r10"], "sid_sha256": record["sid_sha256"]}
                         for name, record in models.items()},
              "reconciliation": {name: {"published": record["r10"],
                                        "recomputed": float(record["hits"].mean())}
                                 for name, record in models.items()}}

    high, low = "behdcb", "brLH"
    h_hits, l_hits = models[high]["hits"], models[low]["hits"]

    def class_frames(level: int, high_name: str, low_name: str) -> dict:
        shared_high, shared_low, _, _ = prefix_classes(
            models[high_name]["sid"], models[low_name]["sid"], table, level)
        both = shared_high & shared_low
        high_only = shared_high & ~shared_low
        low_only = ~shared_high & shared_low
        neither = ~shared_high & ~shared_low
        hits_high, hits_low = models[high_name]["hits"], models[low_name]["hits"]
        out = {}
        for label, mask in (("both", both), ("high_only", high_only),
                            ("low_only", low_only), ("neither", neither)):
            n = int(mask.sum())
            out[label] = {
                "n": n,
                "coverage": n / len(table),
                "high_hit_rate": float(hits_high[mask].mean()) if n else None,
                "low_hit_rate": float(hits_low[mask].mean()) if n else None,
                "high_only_hits": int((hits_high & ~hits_low & mask).sum()),
                "low_only_hits": int((hits_low & ~hits_high & mask).sum()),
                "delta_contribution": float((hits_high[mask].sum() - hits_low[mask].sum()) / len(table)),
            }
        out["total"] = {
            "n": len(table),
            "high_r10": float(hits_high.mean()), "low_r10": float(hits_low.mean()),
            "delta": float((hits_high.sum() - hits_low.sum()) / len(table)),
            "high_hits": int(hits_high.sum()), "low_hits": int(hits_low.sum()),
            "high_only_hit_samples": int((hits_high & ~hits_low).sum()),
            "low_only_hit_samples": int((hits_low & ~hits_high).sum()),
            "both_hit_samples": int((hits_high & hits_low).sum()),
        }
        return out

    report["main_L1"] = class_frames(1, high, low)
    report["main_L2"] = class_frames(2, high, low)

    # paired user-level bootstrap of delta R@10 and the class contributions
    rng = np.random.default_rng(SEED)
    unique_users = np.unique(users)
    user_index = {user: np.where(users == user)[0] for user in unique_users}
    _, _, _, _ = prefix_classes(models[high]["sid"], models[low]["sid"], table, 1)
    shared_high, shared_low, _, _ = prefix_classes(models[high]["sid"], models[low]["sid"], table, 1)
    masks = {"both": shared_high & shared_low, "high_only": shared_high & ~shared_low,
             "low_only": ~shared_high & shared_low, "neither": ~shared_high & ~shared_low}
    boot_delta, boot_class = [], {label: [] for label in CLASSES}
    for _ in range(BOOTSTRAP):
        drawn = rng.choice(unique_users, len(unique_users), replace=True)
        rows = np.concatenate([user_index[user] for user in drawn])
        diff = (h_hits[rows].astype(float) - l_hits[rows].astype(float))
        boot_delta.append(diff.mean())
        for label, mask in masks.items():
            boot_class[label].append(diff[mask[rows]].mean() if mask[rows].any() else 0.0)
    report["bootstrap"] = {
        "draws": BOOTSTRAP, "users": int(len(unique_users)),
        "delta_ci95": [float(np.quantile(boot_delta, 0.025)), float(np.quantile(boot_delta, 0.975))],
        "class_ci95": {label: [float(np.quantile(values, 0.025)),
                               float(np.quantile(values, 0.975))]
                       for label, values in boot_class.items()},
    }

    # replication over the other five models vs the same low arm
    replication = {}
    for name in ("base", "rq", "beh2ad", "rgeo", "brM2"):
        replication[name] = class_frames(1, name, low)
        replication[name]["delta"] = float(
            (models[name]["hits"].mean() - l_hits.mean()))
    report["replication_vs_brLH"] = replication

    # exploratory: earlier-history sharing
    exploratory = {}
    for name in (high, low):
        sid = models[name]["sid"]
        any_shared = np.zeros(len(table), dtype=bool)
        for index, example in enumerate(table):
            history = list(example["history"])
            if len(history) < 2:
                continue
            target = int(example["target"])
            target_prefix = sid[target][:1]
            any_shared[index] = any(
                tuple(sid[int(item)][:1]) == target_prefix for item in history[:-1])
        exploratory[name] = {"earlier_history_l1_shared": float(any_shared.mean())}
    report["exploratory_earlier_history"] = exploratory

    (OUT / "ANALYSIS_309.json").write_text(json.dumps(report, indent=1, default=str))
    print("== reconciliation (published vs recomputed R@10)")
    for name, record in report["reconciliation"].items():
        print(f"  {name:6s} {record['published']:.6f} == {record['recomputed']:.6f}")
    print("== main L1 (behdcb vs brLH)")
    for label in (*CLASSES, "total"):
        entry = report["main_L1"][label]
        if label == "total":
            print(f"  total n={entry['n']} H={entry['high_r10']:.6f} L={entry['low_r10']:.6f} "
                  f"delta={entry['delta']:+.6f} H-only hits={entry['high_only_hit_samples']} "
                  f"L-only hits={entry['low_only_hit_samples']} both={entry['both_hit_samples']}")
        else:
            print(f"  {label:9s} n={entry['n']:5d} cov={entry['coverage']:.3f} "
                  f"H={entry['high_hit_rate']:.4f} L={entry['low_hit_rate']:.4f} "
                  f"contrib={entry['delta_contribution']:+.6f} H-only={entry['high_only_hits']} "
                  f"L-only={entry['low_only_hits']}")
    print("== main L2")
    for label in (*CLASSES, "total"):
        entry = report["main_L2"][label]
        if label != "total":
            print(f"  {label:9s} n={entry['n']:5d} H={entry['high_hit_rate']:.4f} "
                  f"L={entry['low_hit_rate']:.4f} contrib={entry['delta_contribution']:+.6f}")
    print("== bootstrap CI95")
    print("  delta", [round(v, 6) for v in report["bootstrap"]["delta_ci95"]])
    for label, ci in report["bootstrap"]["class_ci95"].items():
        print(f"  {label:9s}", [round(v, 6) for v in ci])
    print("== replication vs brLH (L1)")
    for name, frame in replication.items():
        total = frame["total"]
        print(f"  {name:6s} H={total['high_r10']:.6f} L={total['low_r10']:.6f} d={total['delta']:+.6f} "
              f"classes both={frame['both']['n']} high_only={frame['high_only']['n']} "
              f"low_only={frame['low_only']['n']} neither={frame['neither']['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
