"""Issue #320: co-occurrence vs curvature ranking of the true L2 among the step-2 competitors."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
AUX = REPO / "results/research/issue312/AUX_TABLE_312.npz"
N_ITEMS = 9922
BOOTSTRAP = 2000
SEED = 42
MODELS = ("base", "rq", "beh2ad", "behdcb", "rgeo", "brM2", "brLH")


def main() -> int:
    table = np.load(AUX)
    keys = table["pair_keys"]
    t_l1 = table["l1"]
    t_l2 = table["l2"]
    w_c = table["w_curv"]
    w_m = table["w_cooc"]
    # per-anchor prefix weights (mean over the anchor's pairs with that L2 code)
    per_anchor = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))
    for key, l1, l2, wc, wm in zip(keys, t_l1, t_l2, w_c, w_m):
        anchor = int(key // N_ITEMS)
        entry = per_anchor[anchor][int(l2)]
        entry[0] += float(wc)
        entry[1] += float(wm)
        entry[2] += 1
    examples = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                             columns=["user", "history", "seen_history", "target"]).to_pylist()
    users = np.array([row["user"] for row in examples])
    anchors = np.array([int(row["seen_history"][-1]) if row["seen_history"] else -1
                        for row in examples])
    rng = np.random.default_rng(SEED)
    report = {"schema": "genrec.issue320.analysis/1", "rows": len(examples),
              "aux_table": str(AUX), "seed": SEED, "models": {}}
    for name in MODELS:
        path = OUT / f"CANDS_320_{name}.npz"
        if not path.is_file():
            report["models"][name] = {"status": "MISSING"}
            continue
        data = np.load(path)
        cands = data["candidates"]
        l2_rank = data["l2_rank"]
        target_l2_token = data["target_l2_token"]
        rows = []
        for index in range(len(l2_rank)):
            anchor = int(anchors[index])
            pairs = per_anchor.get(anchor)
            if not pairs:
                continue
            true_code = int(target_l2_token[index]) - 1
            competitors = [int(c) - 1 for c in cands[index] if c > 0]
            codes = list(dict.fromkeys([true_code] + competitors))
            curv = {}
            cooc = {}
            for code in codes:
                entry = pairs.get(code)
                if entry is None:
                    curv[code] = None
                    cooc[code] = 0.0
                else:
                    curv[code] = entry[0] / entry[2]
                    cooc[code] = entry[1] / entry[2]
            anchor_curv = np.mean([v[0] / v[2] for v in pairs.values()])
            anchor_cooc = np.mean([v[1] / v[2] for v in pairs.values()])
            def rank_of(values: dict, fallback: float) -> int:
                true_value = values[true_code] if values[true_code] is not None else fallback
                better = sum(1 for code in competitors
                             if (values[code] if values[code] is not None else fallback) > true_value)
                return better
            rank_cooc = rank_of(cooc, 0.0)
            rank_curv = rank_of(curv, anchor_curv)
            rows.append({"index": index, "l2_rank": int(l2_rank[index]),
                         "rank_cooc": int(rank_cooc), "rank_curv": int(rank_curv),
                         "covered": all(code in pairs for code in [true_code])})
        if not rows:
            report["models"][name] = {"status": "NO_COVERAGE"}
            continue
        frame = np.array([[r["rank_cooc"], r["rank_curv"], r["l2_rank"], r["covered"],
                           r["index"]] for r in rows])
        diff = frame[:, 1] - frame[:, 0]
        user_index = {user: np.where(users == user)[0] for user in np.unique(users)}
        draws = []
        for _ in range(BOOTSTRAP):
            drawn = rng.choice(list(user_index), len(user_index), replace=True)
            idx = np.concatenate([user_index[u] for u in drawn])
            keep = idx[idx < len(frame)]
            draws.append(float(diff[keep].mean()) if len(keep) else 0.0)
        pruned = frame[frame[:, 2] >= 20]
        report["models"][name] = {
            "rows": len(rows),
            "coverage": float(frame[:, 3].mean()),
            "rank_cooc_mean": float(frame[:, 0].mean()),
            "rank_curv_mean": float(frame[:, 1].mean()),
            "diff_curv_minus_cooc": float(diff.mean()),
            "diff_ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
            "pairs_curv_better": float((diff < 0).mean()),
            "pairs_cooc_better": float((diff > 0).mean()),
            "l2_pruned_rows": int(len(pruned)),
            "pruned_rank_cooc_mean": float(pruned[:, 0].mean()) if len(pruned) else None,
            "pruned_rank_curv_mean": float(pruned[:, 1].mean()) if len(pruned) else None,
        }
        print(name, report["models"][name], flush=True)
    (OUT / "ANALYSIS_320.json").write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
