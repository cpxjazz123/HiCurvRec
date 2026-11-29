"""Issue #292: the 4-arm evaluation (native, candidate, co-occurrence control, shuffled control).

P/N/C via the frozen #277 evaluator on the 2018 validation population; the paired anchor bootstrap
resamples the effective rows once (shared across arms) and reports every pairwise delta with a 95 %
interval. Writes EVAL_292.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, ".")
from tools.issue252 import layer_metrics as lm
from tools.issue252.final_evaluation import load_sid

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
VALID = REPO / "results/stage0_build_parquet_2018/valid.parquet"
N_ITEMS = 9922
BOOTSTRAP = 2000
SEED = 42


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def per_row(rows, examples):
    size = len(rows)
    prefixes = [[tuple(row[:level]) for row in rows] for level in (1, 2, 3)]
    counts = [Counter(values) for values in prefixes]
    positive, negative = [], []
    for example in examples:
        history, seen = list(example["history"]), list(example.get("seen_history", []))
        target = int(example["target"])
        if not history:
            continue
        anchor = int(history[-1])
        excluded = set(map(int, history)) | set(map(int, seen)) | {anchor, target}
        population = size - len(excluded)
        if population <= 0:
            continue
        positive.append(1.0 if prefixes[0][anchor] == prefixes[0][target] else 0.0)
        prefix = prefixes[0][anchor]
        remaining = counts[0][prefix] - sum(prefixes[0][item] == prefix for item in excluded)
        negative.append(remaining / population)
    return np.asarray(positive), np.asarray(negative)


def main() -> int:
    names = ["native", "candidate", "cooc", "shuffled"]
    base_run = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
    paths = {
        "native": base_run,
        "candidate": REPO / "results/stage2_RQ-VAE/_runs/stage2_948a74755cbe40bda836656e484294de/TIGER_2018_initc_rq/result/item_sids.json",
        "cooc": REPO / "results/stage2_RQ-VAE/_runs/stage2_73ea71a4d2bb4c9e97bfb12d621c28f9/TIGER_2018_initk_rq/result/item_sids.json",
        "shuffled": REPO / "results/stage2_RQ-VAE/_runs/stage2_9712ee4c4d1149858fcdcdde3b09d6a9/TIGER_2018_initx_rq/result/item_sids.json",
    }
    examples = pq.read_table(VALID, columns=["history", "seen_history", "target"]).to_pylist()
    rows = {name: load_sid(paths[name], N_ITEMS, (256, 256, 256)) for name in names}
    per = {name: per_row(value, examples) for name, value in rows.items()}
    stats = {}
    for name in names:
        pos, neg = per[name]
        canonical = lm.validation_metrics(rows[name], examples)
        cat = lm.catalogue_metrics(rows[name])
        stats[name] = {"P": float(canonical["l1_positive_hit_rate"]),
                       "N": float(canonical["l1_negative_hit_probability"]),
                       "C": float(cat["l3_collision"]),
                       "effective_rows": int(canonical["effective_rows"]),
                       "distinct_l2_prefixes": int(cat["distinct_l2_prefixes"]),
                       "distinct_l3_triples": int(cat["distinct_l3_triples"]),
                       "sid_sha256": sha(paths[name])}
    rng = np.random.default_rng(SEED)
    base = per["native"][0]
    n = len(base)
    draws = rng.integers(0, n, size=(BOOTSTRAP, n))
    comparisons = {}
    for name in ("candidate", "cooc", "shuffled"):
        diff = per[name][0] - base
        boot = diff[draws].mean(axis=1)
        comparisons[f"{name}_vs_native"] = {
            "dP": float(stats[name]["P"] - stats["native"]["P"]),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "dN": float(stats[name]["N"] - stats["native"]["N"]),
            "dC": float(stats[name]["C"] - stats["native"]["C"]),
        }
    for name in ("cooc", "shuffled"):
        diff = per["candidate"][0] - per[name][0]
        boot = diff[draws].mean(axis=1)
        comparisons[f"candidate_vs_{name}"] = {
            "dP": float(stats["candidate"]["P"] - stats[name]["P"]),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "dN": float(stats["candidate"]["N"] - stats[name]["N"]),
            "dC": float(stats["candidate"]["C"] - stats[name]["C"]),
        }
    verdict = {
        "K6_primary": {k: comparisons["candidate_vs_native"][k] for k in ("dP", "ci95", "dN", "dC")},
        "K6_pass": bool(comparisons["candidate_vs_native"]["ci95"][0] > 0
                        and comparisons["candidate_vs_native"]["dN"] <= 0
                        and comparisons["candidate_vs_native"]["dC"] <= 0),
        "K7_vs_cooc": comparisons["candidate_vs_cooc"],
        "K7_vs_shuffled": comparisons["candidate_vs_shuffled"],
        "K7_pass": bool(comparisons["candidate_vs_cooc"]["ci95"][0] > 0
                        and comparisons["candidate_vs_shuffled"]["ci95"][0] > 0),
    }
    out = {"schema": "genrec.issue296.eval/1", "valid_sha256": sha(VALID),
           "evaluator": {"path": str(Path(lm.__file__)), "sha256": sha(Path(lm.__file__))},
           "stats": stats, "comparisons": comparisons, "verdict": verdict,
           "bootstrap": BOOTSTRAP, "seed": SEED}
    (OUT / "EVAL_296.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stats": {k: {kk: v[kk] for kk in ("P", "N", "C")} for k, v in stats.items()},
                      "verdict": verdict}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
