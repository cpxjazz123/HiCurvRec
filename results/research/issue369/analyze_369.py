"""Issue #369 Stage3 analysis from frozen predictions (no retraining)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "ANALYSIS_369.json"
RUNS = {
    "hop2diff": REPO / "results/stage3_T5Train/TIGER_2018_hop2diff_rq",
    "base": REPO / "results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44",
    "beh": REPO / "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18",
}


def latest_test_final(root: Path) -> Path:
    if (root / "test_final.json").is_file():
        return root / "test_final.json"
    files = sorted(root.glob("logs/Amazon_2018_Instruments/*/test_final.json"))
    if not files:
        raise FileNotFoundError("no test_final.json under " + str(root))
    return files[-1]


def load_rows(run_dir: Path):
    final = latest_test_final(run_dir)
    payload = json.loads(final.read_text(encoding="utf-8"))
    predictions = Path(payload["predictions"])
    shards = sorted(predictions.parent.glob(predictions.name.replace("rank0", "rank*")))
    rows = []
    for shard in shards:
        rows.extend(json.loads(line) for line in shard.open(encoding="utf-8"))
    rows.sort(key=lambda row: row["global_row"])
    if len(rows) != 24772:
        raise SystemExit(f"expected 24772 rows, found {len(rows)} under {predictions.parent}")
    return final, payload, rows


def row_flags(row):
    target_sid = row["target_sid"]
    top = [c for c in row["topk"] if c.get("sid_generated")]
    l1 = any(c["sid_generated"][0] == target_sid[0] for c in top)
    l2 = any(c["sid_generated"][:2] == target_sid[:2] for c in top)
    l3 = any(c["sid_generated"][:3] == target_sid[:3] for c in top)
    full = any(c["item"] == row["target_item"] for c in top)
    return {"l1": l1, "l2": l2, "l3": l3, "full": full}


def summarize(rows):
    flags = [row_flags(row) for row in rows]
    total = len(flags)
    l1 = sum(f["l1"] for f in flags)
    l2 = sum(f["l2"] for f in flags)
    l3 = sum(f["l3"] for f in flags)
    full = sum(f["full"] for f in flags)
    first = {"L1": 0, "L2": 0, "L3": 0, "FULL": 0}
    for f in flags:
        if not f["l1"]:
            first["L1"] += 1
        elif not f["l2"]:
            first["L2"] += 1
        elif not f["l3"]:
            first["L3"] += 1
        elif not f["full"]:
            first["FULL"] += 1
    return {
        "rows": total,
        "recall@10": full / total,
        "l1_in_final_top10": l1,
        "l2_in_final_top10": l2,
        "l3_in_final_top10": l3,
        "full_in_final_top10": full,
        "l2_given_l1": l2 / l1 if l1 else None,
        "l3_given_l2": l3 / l2 if l2 else None,
        "first_dropout": first,
        "first_dropout_rate": {key: value / total for key, value in first.items()},
    }


def paired(rows_a, rows_b, users):
    hit_a = np.asarray([row_flags(row)["full"] for row in rows_a], dtype=np.float64)
    hit_b = np.asarray([row_flags(row)["full"] for row in rows_b], dtype=np.float64)
    diff = hit_a - hit_b
    rng = np.random.default_rng(369)
    unique = np.unique(users)
    index = {user: np.flatnonzero(users == user) for user in unique}
    means = np.empty(2000)
    for draw in range(2000):
        sample = rng.choice(unique, size=len(unique), replace=True)
        means[draw] = np.mean(np.concatenate([diff[index[user]] for user in sample]))
    return {
        "mean_difference": float(diff.mean()),
        "ci95_user_cluster": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "rows_a": int(hit_a.sum()), "rows_b": int(hit_b.sum()),
        "both": int((hit_a * hit_b).sum()),
        "only_a": int(((hit_a == 1) & (hit_b == 0)).sum()),
        "only_b": int(((hit_a == 0) & (hit_b == 1)).sum()),
    }


def main() -> None:
    test = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/test.parquet", columns=["user"])
    users = test["user"].to_numpy()
    report = {"issue": 369, "runs": {}, "paired": {}}
    loaded = {}
    for name, root in RUNS.items():
        final, payload, rows = load_rows(root)
        loaded[name] = rows
        report["runs"][name] = {
            "test_final": str(final),
            "predictions": payload["predictions"],
            "test_final_recall@10": payload.get("test_recall@10"),
            **summarize(rows),
        }
    report["paired"]["hop2diff_vs_base"] = paired(loaded["hop2diff"], loaded["base"], users)
    report["paired"]["hop2diff_vs_beh"] = paired(loaded["hop2diff"], loaded["beh"], users)
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
