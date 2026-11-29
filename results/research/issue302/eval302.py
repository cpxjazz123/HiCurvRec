"""Issue #302: the two-arm evaluation (P/N/C + the frozen-B missed-retention repair rates)."""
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
TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
N_ITEMS = 9922
BOOTSTRAP = 2000
SEED = 42
B_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_f426afd915a4471f806cdadb04cf52d9/TIGER_2018_brco_rq/result/item_sids.json"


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


def repair_rate(rows, edges, b_l1):
    missed = [(a, t) for a, t in edges if int(b_l1[a]) != int(b_l1[t])]
    if not missed:
        return None, 0
    fixed = sum(1 for a, t in missed if int(rows[a][0]) == int(rows[t][0]))
    return fixed / len(missed), len(missed)


def main() -> int:
    runs = {
        "M1_cooc": REPO / "results/stage2_RQ-VAE/_runs/stage2_7485dcb39d0a49e99202b68c2ef37fcd/TIGER_2018_brM1_rq/result/item_sids.json",
        "M2_curv": REPO / "results/stage2_RQ-VAE/_runs/stage2_c9e24823fa7e492d9cfe6d2e12600734/TIGER_2018_brM2_rq/result/item_sids.json",
    }
    examples = pq.read_table(VALID, columns=["history", "seen_history", "target"]).to_pylist()
    rows = {name: load_sid(path, N_ITEMS, (256, 256, 256)) for name, path in runs.items()}
    b_sid = json.loads(B_SID.read_text())
    b_l1 = np.array([b_sid[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    per = {name: per_row(value, examples) for name, value in rows.items()}
    stats = {}
    for name in runs:
        canonical = lm.validation_metrics(rows[name], examples)
        cat = lm.catalogue_metrics(rows[name])
        stats[name] = {"P": float(canonical["l1_positive_hit_rate"]),
                       "N": float(canonical["l1_negative_hit_probability"]),
                       "C": float(cat["l3_collision"]),
                       "sid_sha256": sha(runs[name])}
    train_pairs = []
    for history, target in zip(pq.read_table(TRAIN, columns=["seen_history"]).column(0).to_pylist(),
                               pq.read_table(TRAIN, columns=["target"]).column(0).to_pylist()):
        if history is None or len(history) == 0 or target is None:
            continue
        train_pairs.append((int(history[-1]), int(target)))
    validation_edges = [(int(e["history"][-1]), int(e["target"])) for e in examples if e["history"]]
    repair = {}
    for name in runs:
        rate_train, n_train = repair_rate(rows[name], train_pairs, b_l1)
        rate_valid, n_valid = repair_rate(rows[name], validation_edges, b_l1)
        repair[name] = {"train_edges": n_train, "train_repair": rate_train,
                        "validation_edges": n_valid, "validation_repair": rate_valid}
    rng = np.random.default_rng(SEED)
    n = len(per["M1_cooc"][0])
    draws = rng.integers(0, n, size=(BOOTSTRAP, n))
    dP = per["M2_curv"][0][draws].mean(axis=1) - per["M1_cooc"][0][draws].mean(axis=1)
    dN = per["M2_curv"][1][draws].mean(axis=1) - per["M1_cooc"][1][draws].mean(axis=1)
    comparison = {
        "dP": float(stats["M2_curv"]["P"] - stats["M1_cooc"]["P"]),
        "dP_ci95": [float(np.quantile(dP, 0.025)), float(np.quantile(dP, 0.975))],
        "dN": float(stats["M2_curv"]["N"] - stats["M1_cooc"]["N"]),
        "dN_ci95": [float(np.quantile(dN, 0.025)), float(np.quantile(dN, 0.975))],
        "dC": float(stats["M2_curv"]["C"] - stats["M1_cooc"]["C"]),
    }
    verdict = {"PASS_S3_P": bool(comparison["dP_ci95"][0] > 0.0),
               "PASS_S3_N": bool(comparison["dN"] <= 0.0),
               "PASS_S3_C": bool(comparison["dC"] <= 0.0)}
    out = {"schema": "genrec.issue302.eval/1", "valid_sha256": sha(VALID),
           "evaluator": {"path": str(Path(lm.__file__)), "sha256": sha(Path(lm.__file__))},
           "stats": stats, "repair": repair, "comparison": comparison, "verdict": verdict,
           "bootstrap": BOOTSTRAP, "seed": SEED}
    (OUT / "EVAL_302.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stats": {k: {kk: v[kk] for kk in ("P", "N", "C")} for k, v in stats.items()},
                      "repair": repair, "comparison": comparison, "verdict": verdict}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
