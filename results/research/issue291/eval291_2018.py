"""Issue #291 C7-C10: the paired #277 evaluation of the control and candidate SIDs.

For each SID: P = L1 positive hit rate, N = L1 negative hit probability, C = L3 collision, using
``tools.issue252.layer_metrics`` on the frozen 57,439-row validation population. The paired
bootstrap resamples the effective anchors (both SIDs see the same anchors) and reports the 95 %
interval of ΔP = P_candidate - P_control, plus the point ΔN / ΔC.

Usage:  python3.9 eval291.py <control_sid> <candidate_sid>
Writes results/research/issue291/EVAL_291.json.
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
THRESHOLDS = {"P_gt": None, "N_lt": None, "C_lt": None, "note": "the #290 absolute gate is a 2023-population quantity; not transferable to the 2018 population (owner-directed dataset change)"}
BOOTSTRAP = 2000
SEED = 42


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def per_row(rows, examples):
    """The frozen P/N definitions, row by row (the exact loop of layer_metrics)."""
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


def catalogue(rows):
    cat = lm.catalogue_metrics(rows)
    return cat


def main() -> int:
    control_path, candidate_path = Path(sys.argv[1]), Path(sys.argv[2])
    examples = pq.read_table(VALID, columns=["history", "seen_history", "target"]).to_pylist()
    rows = {name: load_sid(path, N_ITEMS, (256, 256, 256))
            for name, path in (("control", control_path), ("candidate", candidate_path))}
    per = {name: per_row(value, examples) for name, value in rows.items()}
    stats = {}
    for name, (pos, neg) in per.items():
        canonical = lm.validation_metrics(rows[name], examples)
        stats[name] = {"P": float(canonical["l1_positive_hit_rate"]),
                       "N": float(canonical["l1_negative_hit_probability"]),
                       "effective_rows": int(canonical["effective_rows"]),
                       "per_row_P": float(pos.mean()), "per_row_N": float(neg.mean())}
    cat = {name: catalogue(value) for name, value in rows.items()}
    for name in stats:
        stats[name]["C"] = float(cat[name]["l3_collision"])
        stats[name]["diagnostics"] = {
            "distinct_l2_prefixes": cat[name]["distinct_l2_prefixes"],
            "distinct_l3_triples": cat[name]["distinct_l3_triples"],
            "prefix_entropy_bits": cat[name]["prefix_entropy_bits"],
            "codebook_occupancy": cat[name]["codebook_occupancy"],
        }
    rng = np.random.default_rng(SEED)
    diff = per["candidate"][0] - per["control"][0]
    n = len(diff)
    draws = rng.integers(0, n, size=(BOOTSTRAP, n))
    boot = diff[draws].mean(axis=1)
    delta = {"dP": float(stats["candidate"]["P"] - stats["control"]["P"]),
             "dN": float(stats["candidate"]["N"] - stats["control"]["N"]),
             "dC": float(stats["candidate"]["C"] - stats["control"]["C"]),
             "dP_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
             "bootstrap": BOOTSTRAP, "seed": SEED, "effective_rows": n}
    verdict = {
        "C8_dP_lower_gt_zero": bool(delta["dP_ci95"][0] > 0.0),
        "C9_dN_le_zero": bool(delta["dN"] <= 0.0),
        "C9_dC_le_zero": bool(delta["dC"] <= 0.0),
        "C10_absolute_gate_candidate": {
            "status": "NOT_APPLICABLE",
            "reason": THRESHOLDS["note"],
        },
    }
    out = {
        "schema": "genrec.issue291.eval/1",
        "thresholds": THRESHOLDS,
        "valid_sha256": sha(VALID),
        "evaluator": {"path": str(Path(lm.__file__)), "sha256": sha(Path(lm.__file__))},
        "sids": {"control": {"path": str(control_path), "sha256": sha(control_path)},
                  "candidate": {"path": str(candidate_path), "sha256": sha(candidate_path)}},
        "stats": stats, "delta": delta, "verdict": verdict,
    }
    (OUT / "EVAL_291_2018.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stats": {k: {kk: v[kk] for kk in ("P", "N", "C")} for k, v in stats.items()},
                      "delta": delta, "verdict": verdict}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
