"""Issue #301: the five-arm evaluation with the paired bootstrap, the Holm correction and the
E non-inferiority test."""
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
ALPHA = 0.05
P_MARGIN = -0.002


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


def holm(pvalues: dict[str, float], alpha: float = ALPHA) -> dict:
    order = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(order)
    decisions = {}
    rejected_so_far = True
    for index, (name, p) in enumerate(order):
        threshold = alpha / (m - index)
        rejected = rejected_so_far and p <= threshold
        decisions[name] = {"p": p, "threshold": threshold, "rejected": bool(rejected)}
        rejected_so_far = rejected
    return decisions


def main() -> int:
    runs = {
        "A_native": "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json",
        "B_cooc": "results/stage2_RQ-VAE/_runs/stage2_f426afd915a4471f806cdadb04cf52d9/TIGER_2018_brco_rq/result/item_sids.json",
        "C_recency": "results/stage2_RQ-VAE/_runs/stage2_42e14a8fdb154318ba2bf5e5d8b12951/TIGER_2018_brC_rq/result/item_sids.json",
        "D_cover": "results/stage2_RQ-VAE/_runs/stage2_86d94e418c0d47059cde2f76a1327650/TIGER_2018_brD_rq/result/item_sids.json",
        "E_hard": "results/stage2_RQ-VAE/_runs/stage2_0bca0eca8011477fa6f7a5b08b453acb/TIGER_2018_brE_rq/result/item_sids.json",
    }
    examples = pq.read_table(VALID, columns=["history", "seen_history", "target"]).to_pylist()
    rows = {name: load_sid(Path(path), N_ITEMS, (256, 256, 256)) for name, path in runs.items()}
    per = {name: per_row(value, examples) for name, value in rows.items()}
    stats = {}
    for name, (pos, neg) in per.items():
        canonical = lm.validation_metrics(rows[name], examples)
        cat = lm.catalogue_metrics(rows[name])
        stats[name] = {"P": float(canonical["l1_positive_hit_rate"]),
                       "N": float(canonical["l1_negative_hit_probability"]),
                       "C": float(cat["l3_collision"]),
                       "effective_rows": int(canonical["effective_rows"]),
                       "distinct_l2_prefixes": int(cat["distinct_l2_prefixes"]),
                       "sid_sha256": sha(Path(runs[name]))}
    rng = np.random.default_rng(SEED)
    n = len(per["A_native"][0])
    draws = rng.integers(0, n, size=(BOOTSTRAP, n))
    boot = {name: {"P": per[name][0][draws].mean(axis=1), "N": per[name][1][draws].mean(axis=1)}
            for name in per}
    comparisons = {}
    for left, right in (("B_cooc", "A_native"), ("C_recency", "B_cooc"), ("D_cover", "B_cooc"),
                        ("E_hard", "B_cooc")):
        dP = boot[left]["P"] - boot[right]["P"]
        dN = boot[left]["N"] - boot[right]["N"]
        comparisons[f"{left}_vs_{right}"] = {
            "dP": float(stats[left]["P"] - stats[right]["P"]),
            "dP_ci95": [float(np.quantile(dP, 0.025)), float(np.quantile(dP, 0.975))],
            "dN": float(stats[left]["N"] - stats[right]["N"]),
            "dN_ci95": [float(np.quantile(dN, 0.025)), float(np.quantile(dN, 0.975))],
            "dC": float(stats[left]["C"] - stats[right]["C"]),
        }
    pvalues = {
        "C_vs_B_P_up": float((boot["C_recency"]["P"] - boot["B_cooc"]["P"] <= 0).mean()),
        "D_vs_B_P_up": float((boot["D_cover"]["P"] - boot["B_cooc"]["P"] <= 0).mean()),
        "E_vs_B_N_down": float((boot["E_hard"]["N"] - boot["B_cooc"]["N"] >= 0).mean()),
    }
    decisions = holm(pvalues)
    verdict = {
        "B_vs_A": comparisons["B_cooc_vs_A_native"],
        "C_vs_B": comparisons["C_recency_vs_B_cooc"],
        "D_vs_B": comparisons["D_cover_vs_B_cooc"],
        "E_vs_B": comparisons["E_hard_vs_B_cooc"],
        "holm": decisions,
        "E_P_non_inferior": bool(comparisons["E_hard_vs_B_cooc"]["dP_ci95"][0] >= P_MARGIN),
        "E_C_not_risen": bool(comparisons["E_hard_vs_B_cooc"]["dC"] <= 0),
    }
    out = {"schema": "genrec.issue301.eval/1", "valid_sha256": sha(VALID),
           "evaluator": {"path": str(Path(lm.__file__)), "sha256": sha(Path(lm.__file__))},
           "stats": stats, "comparisons": comparisons, "pvalues": pvalues,
           "holm": decisions, "verdict": verdict, "bootstrap": BOOTSTRAP, "seed": SEED,
           "p_margin": P_MARGIN}
    (OUT / "EVAL_301.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stats": {k: {kk: v[kk] for kk in ("P", "N", "C")} for k, v in stats.items()},
                      "holm": decisions, "verdict": {k: verdict[k] for k in ("E_P_non_inferior", "E_C_not_risen")}},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
