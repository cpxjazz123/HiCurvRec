"""Issue #342 C8: the pre-registered paired test (real vs permuted) and the stepwise reconciliation.

Primary: the paired per-row test Recall@10 difference (candidate − control) with a user-block
bootstrap 95 % CI; the pre-registered rule is that the lower bound must exceed zero.  The vs-native
baseline comparison is descriptive (it was not frozen as a confirmatory comparison before training,
so no multiple-comparison correction is applied to it).  The stepwise reconciliation uses the
decode traces produced by results/research/issue139/decode_trace.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SEED = 42
ARMS = {
    "midpoint": REPO / "results/stage3_T5Train/TIGER_2018_midpoint_rq",
    "midpointP": REPO / "results/stage3_T5Train/TIGER_2018_midpointP_rq",
}
BASELINE = REPO / "results/stage3_T5Train/TIGER_2018_beh_rq"


def newest_generation(root: Path) -> Path:
    found = sorted(root.glob("logs/Amazon_2018_Instruments/*/test_final.json"))
    if not found:
        raise SystemExit("no test_final under %s" % root)
    return found[-1].parent


def load_predictions(gen: Path) -> dict[int, int]:
    rows: dict[int, int] = {}
    for path in sorted((gen / "predictions").glob("rank*.jsonl")):
        for line in path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            rows[int(r["global_row"])] = r["target_rank"]
    return rows


def hits(gen: Path, n: int) -> np.ndarray:
    pred = load_predictions(gen)
    out = np.full(n, -1, dtype=np.int64)
    for k, v in pred.items():
        out[k] = -1 if v is None else int(v)
    return out


def user_boot(diff: np.ndarray, users: np.ndarray, draws: int = 2000) -> list[float]:
    uniq, inv = np.unique(users, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq))
    rng = np.random.default_rng(SEED + 1)
    means = np.empty(draws)
    for d in range(draws):
        pick = rng.integers(0, len(uniq), len(uniq))
        means[d] = sums[pick].sum() / max(1, counts[pick].sum())
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> int:
    test = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                         columns=["user", "seen_history", "target"]).to_pylist()
    users = np.array([str(r["user"]) for r in test])
    n = len(test)
    gens = {arm: newest_generation(root) for arm, root in ARMS.items()}
    finals = {arm: json.loads((g / "test_final.json").read_text()) for arm, g in gens.items()}
    rk = {arm: hits(g, n) for arm, g in gens.items()}
    hit = {arm: (rk[arm] >= 0) for arm in ARMS}
    diff = hit["midpoint"].astype(np.int64) - hit["midpointP"].astype(np.int64)
    report = {"schema": "genrec.issue342.analysis/1", "rows": n,
              "generations": {a: str(g.relative_to(REPO)) for a, g in gens.items()},
              "r10": {a: float(hit[a].mean()) for a in ARMS},
              "test_final_r10": {a: float(finals[a]["test_recall@10"]) for a in ARMS},
              "primary": {
                  "delta": float(diff.mean()),
                  "ci95_user_bootstrap": user_boot(diff, users),
                  "net_hits": int(diff.sum()),
                  "cand_only": int((diff > 0).sum()), "ctrl_only": int((diff < 0).sum()),
                  "rule": "the user-bootstrap 95% CI lower bound must be > 0",
                  "passes": bool(user_boot(diff, users)[0] > 0),
              }}
    # the vs-native descriptive comparison
    if (BASELINE / "logs/Amazon_2018_Instruments").is_dir():
        bgen = newest_generation(BASELINE)
        brk = hits(bgen, n)
        bhit = brk >= 0
        bdiff = hit["midpoint"].astype(np.int64) - bhit.astype(np.int64)
        report["vs_native"] = {"generation": str(bgen.relative_to(REPO)),
                               "r10_native": float(bhit.mean()),
                               "delta": float(bdiff.mean()),
                               "ci95_user_bootstrap": user_boot(bdiff, users),
                               "confirmatory": False,
                               "note": "descriptive only; no multiple-comparison correction was frozen"}
    # the stepwise reconciliation from the traces (if present)
    step = {}
    for arm, g in gens.items():
        trace_path = g / "decode_trace.npz"
        if not trace_path.is_file():
            step[arm] = {"decode_trace": "missing"}
            continue
        tr = np.load(trace_path, allow_pickle=False)
        order = np.argsort(tr["global_row"])
        entry = {"decode_trace": str(trace_path.relative_to(REPO)),
                 "rank_mismatches": int(json.loads(str(tr["identity_json"]))["rank_mismatches"]),
                 "l1_in_beam": float(tr["L1_survived"][order].mean()),
                 "l2_in_beam": float(tr["L2_survived"][order].mean()),
                 "l3_in_beam": float(tr["L3_survived"][order].mean()),
                 "sid_in_final": float(tr["sid_in_final"][order].mean()),
                 "item_top10": float(hit[arm].mean())}
        stage = np.full(n, -1, dtype=np.int64)
        alive = np.ones(n, dtype=bool)
        survived = {k: tr[k][order].astype(bool) for k in ("L1_survived", "L2_survived", "L3_survived")}
        for i, key in enumerate(("L1_survived", "L2_survived", "L3_survived"), start=1):
            lost = alive & ~survived[key]
            stage[lost] = i - 1
            alive &= ~lost
        stage[alive & ~tr["sid_in_final"][order].astype(bool)] = 3
        entry["first_drop"] = {"step1": int((stage == 0).sum()), "step2": int((stage == 1).sum()),
                               "step3": int((stage == 2).sum()), "final20": int((stage == 3).sum()),
                               "survived": int((stage == -1).sum())}
        step[arm] = entry
    report["stepwise"] = step
    (OUT / "ANALYSIS_342.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
