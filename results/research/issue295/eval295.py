"""Issue #295: the conditional L2 evaluation (fixed native L1 shared, L2 prefix sharing).

Primary: among the validation anchors whose native L1 prefix is shared with the target, the L2
prefix sharing rate; every arm shares the identical L1 (checked item by item). The paired anchor
bootstrap resamples those rows and reports the ΔLR2 intervals. Also the standard P/N/C, the L2
positive/negative retention and the L2 code occupancy.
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


def conditional_l2(rows, examples):
    """The L2 sharing indicators among the rows with the L1 prefix shared."""
    indicators = []
    l1_shared = 0
    for example in examples:
        history, seen = list(example["history"]), list(example.get("seen_history", []))
        target = int(example["target"])
        if not history:
            continue
        anchor = int(history[-1])
        if tuple(rows[anchor][:1]) != tuple(rows[target][:1]):
            continue
        l1_shared += 1
        indicators.append(1.0 if tuple(rows[anchor][:2]) == tuple(rows[target][:2]) else 0.0)
    return np.asarray(indicators), l1_shared


def main() -> int:
    names = ["native", "candidate", "cooc", "shuffled"]
    paths = {name: OUT / f"sid_{name}.json" for name in names}
    examples = pq.read_table(VALID, columns=["history", "seen_history", "target"]).to_pylist()
    rows = {name: load_sid(paths[name], N_ITEMS, (256, 256, 256)) for name in names}
    l1_equal = {name: bool(np.array_equal(rows[name][:, :1], rows["native"][:, :1])) for name in names}
    per = {name: conditional_l2(rows[name], examples) for name in names}
    stats = {}
    for name in names:
        indicators, l1_shared = per[name]
        canonical = lm.validation_metrics(rows[name], examples)
        cat = lm.catalogue_metrics(rows[name])
        stats[name] = {
            "LR2": float(indicators.mean()), "L1_shared_rows": int(l1_shared),
            "P": float(canonical["l1_positive_hit_rate"]),
            "N": float(canonical["l1_negative_hit_probability"]),
            "C": float(cat["l3_collision"]),
            "l2_positive_hit": float(canonical["positive_hit_rates_by_level"][1]),
            "l2_negative_hit": float(canonical["negative_hit_probabilities_by_level"][1]),
            "l2_occupancy": int(cat["codebook_occupancy"][1]),
            "l1_equal_native": l1_equal[name],
            "sid_sha256": sha(paths[name]),
        }
    rng = np.random.default_rng(SEED)
    base = per["native"][0]
    n = len(base)
    draws = rng.integers(0, n, size=(BOOTSTRAP, n))
    def _cmp(left: str, right: str):
        diff = per[left][0] - per[right][0]
        boot = diff[draws].mean(axis=1)
        return {
            "dLR2": float(stats[left]["LR2"] - stats[right]["LR2"]),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "dP": float(stats[left]["P"] - stats[right]["P"]),
            "dN": float(stats[left]["N"] - stats[right]["N"]),
            "dC": float(stats[left]["C"] - stats[right]["C"]),
            "dL2neg": float(stats[left]["l2_negative_hit"] - stats[right]["l2_negative_hit"]),
        }
    comparisons = {"candidate_vs_cooc": _cmp("candidate", "cooc"),
                   "candidate_vs_shuffled": _cmp("candidate", "shuffled")}
    for name in ("candidate", "cooc", "shuffled"):
        diff = per[name][0] - base
        boot = diff[draws].mean(axis=1)
        comparisons[f"{name}_vs_native"] = {
            "dLR2": float(stats[name]["LR2"] - stats["native"]["LR2"]),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "dP": float(stats[name]["P"] - stats["native"]["P"]),
            "dN": float(stats[name]["N"] - stats["native"]["N"]),
            "dC": float(stats[name]["C"] - stats["native"]["C"]),
            "dL2neg": float(stats[name]["l2_negative_hit"] - stats["native"]["l2_negative_hit"]),
        }
    verdict = {
        "PASS_N2_l1_identical": all(stats[n]["l1_equal_native"] for n in names),
        "PASS_N3_C_not_risen": bool(comparisons["candidate_vs_native"]["dC"] <= 0.0),
        "PASS_N4_ci_vs_cooc": bool(comparisons["candidate_vs_cooc"]["ci95"][0] > 0.0),
        "PASS_N4_ci_vs_shuffled": bool(comparisons["candidate_vs_shuffled"]["ci95"][0] > 0.0),
        "PASS_N4_l2neg_not_risen": bool(comparisons["candidate_vs_native"]["dL2neg"] <= 0.0),
    }
    out = {"schema": "genrec.issue295.eval/1", "valid_sha256": sha(VALID),
           "evaluator": {"path": str(Path(lm.__file__)), "sha256": sha(Path(lm.__file__))},
           "stats": stats, "comparisons": comparisons, "verdict": verdict,
           "bootstrap": BOOTSTRAP, "seed": SEED}
    (OUT / "EVAL_295.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stats": {k: {kk: v[kk] for kk in ("LR2", "P", "N", "C", "l2_positive_hit", "l2_negative_hit")}
                                for k, v in stats.items()},
                      "verdict": verdict}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
