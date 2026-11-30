"""Issue #348: does the training next-item context explain the dcb68899 L1 beam advantage?"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SEED = 42
N = 24772
SID2 = {"dcb": REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json",
        "base": REPO / "results/stage2_RQ-VAE/_runs/stage2_d53fd9d9f0424bf7aa96268ca69b4f39/TIGER_2018_base_rq/result/item_sids.json"}
GEN = {"dcb": REPO / "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18",
       "base": REPO / "results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44"}
MIN_SUPPORT = 20
DRAWS = 2000


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_sid(path: Path) -> np.ndarray:
    d = json.loads(path.read_text())
    return np.array([[int(d[str(i)][j]) for j in range(4)] for i in range(9922)], dtype=np.int64)


def load_trace(gen: Path) -> dict:
    tr = np.load(gen / "decode_trace.npz", allow_pickle=False)
    order = np.argsort(tr["global_row"])
    e = {"l1_survived": tr["L1_survived"][order].astype(bool)}
    if "L1_rank" in tr:
        e["l1_rank"] = tr["L1_rank"][order]
    if "target_rank" in tr:
        e["target_rank"] = tr["target_rank"][order]
    e["identity"] = json.loads(str(tr["identity_json"]))
    return e


def load_hits(gen: Path) -> np.ndarray:
    rows = {}
    for path in sorted((gen / "predictions").glob("rank*.jsonl")):
        for line in path.open():
            if line.strip():
                r = json.loads(line)
                rows[int(r["global_row"])] = r["target_rank"]
    out = np.full(N, -1, dtype=np.int64)
    for k, v in rows.items():
        out[k] = -1 if v is None else int(v)
    return out


def user_boot(diff: np.ndarray, users: np.ndarray) -> list[float]:
    uniq, inv = np.unique(users, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq))
    rng = np.random.default_rng(SEED + 1)
    means = np.empty(DRAWS)
    for d in range(DRAWS):
        pick = rng.integers(0, len(uniq), len(uniq))
        means[d] = sums[pick].sum() / max(1, counts[pick].sum())
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> int:
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    test = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                         columns=["user", "seen_history", "target"]).to_pylist()
    assert len(test) == N, len(test)
    s2 = defaultdict(Counter)
    s1 = defaultdict(Counter)
    tgt_freq = Counter()
    for r in train:
        h = r["seen_history"]; t = r["target"]
        if h is None or t is None or len(h) == 0:
            continue
        t = int(t); tgt_freq[t] += 1
        s1[int(h[-1])][t] += 1
        if len(h) >= 2:
            s2[(int(h[-2]), int(h[-1]))][t] += 1
    sid = {k: load_sid(v) for k, v in SID2.items()}
    l1 = {k: v[:, 0] for k, v in sid.items()}
    pop = {k: np.bincount(v, minlength=256).astype(np.float64) / 9922.0 for k, v in l1.items()}
    trace = {k: load_trace(v) for k, v in GEN.items()}
    hits = {k: load_hits(v) for k, v in GEN.items()}
    users = np.array([str(r["user"]) for r in test])
    # C2: reproduce the headline numbers
    repro = {}
    for k in sid:
        repro[k] = {"test_final_r10": json.loads((GEN[k] / "test_final.json").read_text())["test_recall@10"],
                    "recomputed_r10": float((hits[k] >= 0).mean()),
                    "l1_in_beam": float(trace[k]["l1_survived"].mean()),
                    "identity_rank_mismatches": trace[k]["identity"].get("rank_mismatches"),
                    "sid_sha256": sha(SID2[k])}
    mass = {k: np.zeros(N) for k in sid}
    mass_excl = {k: np.zeros(N) for k in sid}
    rank_c = {k: np.full(N, -1, dtype=np.int64) for k in sid}
    top_wrong = {k: np.zeros(N) for k in sid}
    correct_l1 = {k: np.full(N, -1, dtype=np.int64) for k in sid}
    support = np.zeros(N, dtype=np.int64)
    fallback = np.zeros(N, dtype=bool)
    covered = np.zeros(N, dtype=bool)
    for i, r in enumerate(test):
        h = r["seen_history"]; t = int(r["target"])
        if h is None or len(h) == 0:
            continue
        dist = None
        if len(h) >= 2:
            c = s2.get((int(h[-2]), int(h[-1])))
            if c is not None and sum(c.values()) >= MIN_SUPPORT:
                dist = c
        if dist is None:
            c = s1.get(int(h[-1]))
            if c is not None and sum(c.values()) >= MIN_SUPPORT:
                dist = c
                fallback[i] = True
        if dist is None:
            continue
        covered[i] = True
        items = np.fromiter(dist.keys(), dtype=np.int64, count=len(dist))
        counts = np.fromiter(dist.values(), dtype=np.float64, count=len(dist))
        support[i] = int(counts.sum())
        for k in sid:
            m = np.bincount(l1[k][items], weights=counts, minlength=256)
            c = int(l1[k][t])
            correct_l1[k][i] = c
            mass[k][i] = m[c] / support[i]
            own = float(counts[items == t].sum()) / support[i]
            mass_excl[k][i] = max(0.0, mass[k][i] - own)
            rank_c[k][i] = 1 + int((m > m[c]).sum())
            mw = m.copy(); mw[c] = -1.0
            top_wrong[k][i] = float(mw.max() / support[i])
    groups = {"both": covered & trace["dcb"]["l1_survived"] & trace["base"]["l1_survived"],
              "only_dcb": covered & trace["dcb"]["l1_survived"] & ~trace["base"]["l1_survived"],
              "only_base": covered & ~trace["dcb"]["l1_survived"] & trace["base"]["l1_survived"],
              "neither": covered & ~trace["dcb"]["l1_survived"] & ~trace["base"]["l1_survived"]}
    delta = mass["dcb"] - mass["base"]
    delta_excl = mass_excl["dcb"] - mass_excl["base"]
    report = {"schema": "genrec.issue348.analysis/1",
              "issue_body_sha256": "5eaf2dc25260baeb",
              "protocol": {"min_support": MIN_SUPPORT, "suffix": "ordered last two, fallback last one",
                           "bootstrap": {"draws": DRAWS, "seed": SEED, "cluster": "user"},
                           "rows": N},
              "reproduction": repro,
              "coverage": {"covered": int(covered.sum()),
                           "fallback_to_last_one": int((covered & fallback).sum()),
                           "uncovered": int((~covered).sum()),
                           "support_median": float(np.median(support[covered]))},
              "mass": {}, "groups": {}, "popularity": {}, "examples": []}
    for k in sid:
        report["mass"][k] = {"correct_l1_mass_mean": float(mass[k][covered].mean()),
                             "correct_l1_mass_median": float(np.median(mass[k][covered])),
                             "top_wrong_mass_mean": float(top_wrong[k][covered].mean()),
                             "correct_l1_rank_median": float(np.median(rank_c[k][covered])),
                             "l1_beam_share": float(trace[k]["l1_survived"][covered].mean()),
                             "correct_l1_mass_excl_own_mean": float(mass_excl[k][covered].mean()),
                             "correct_l1_mass_excl_own_median": float(np.median(mass_excl[k][covered]))}
    for g, msk in groups.items():
        n_g = int(msk.sum())
        d = delta[msk]
        report["groups"][g] = {"rows": n_g,
                               "dcb_mass": float(mass["dcb"][msk].mean()) if n_g else None,
                               "base_mass": float(mass["base"][msk].mean()) if n_g else None,
                               "delta_mean": float(d.mean()) if n_g else None,
                               "delta_ci95_user_bootstrap": user_boot(d, users[msk]) if n_g else None,
                               "dcb_mass_excl_own": float(mass_excl["dcb"][msk].mean()) if n_g else None,
                               "base_mass_excl_own": float(mass_excl["base"][msk].mean()) if n_g else None,
                               "delta_excl_target_mean": float(delta_excl[msk].mean()) if n_g else None}
    # popularity / target-frequency strata
    def strata(key: np.ndarray, name: str) -> dict:
        vals = key[covered].astype(np.float64)
        if vals.size == 0:
            return {}
        qs = np.quantile(vals, [0.25, 0.5, 0.75])
        out = {}
        for j, tag in enumerate(("q1", "q2", "q3", "q4")):
            lo = -np.inf if j == 0 else qs[j - 1]
            hi = np.inf if j == 3 else qs[j]
            msk = covered & (key >= lo) & (key <= hi)
            if j == 0:
                msk = covered & (key <= hi)
            if j == 3:
                msk = covered & (key > lo)
            if int(msk.sum()) == 0:
                continue
            out[tag] = {"rows": int(msk.sum()),
                        "dcb_mass": float(mass["dcb"][msk].mean()),
                        "base_mass": float(mass["base"][msk].mean()),
                        "delta_mean": float(delta[msk].mean()),
                        "delta_ci95": user_boot(delta[msk], users[msk])}
        out["quantiles"] = [float(q) for q in qs]
        return out
    pop_of_correct = {"dcb": pop["dcb"][np.maximum(correct_l1["dcb"], 0)],
                      "base": pop["base"][np.maximum(correct_l1["base"], 0)]}
    report["popularity"] = {
        "by_correct_l1_popularity_dcb": strata(pop_of_correct["dcb"], "pop"),
        "by_target_train_frequency": strata(np.array([tgt_freq.get(int(r["target"]), 0) for r in test]), "freq"),
        "by_suffix_support": strata(support, "support"),
        "adjusted_dcb": float((mass["dcb"][covered] / np.maximum(pop_of_correct["dcb"][covered], 1e-12)).mean()),
        "adjusted_base": float((mass["base"][covered] / np.maximum(pop_of_correct["base"][covered], 1e-12)).mean()),
        "adjusted_dcb_median": float(np.median(mass["dcb"][covered] / np.maximum(pop_of_correct["dcb"][covered], 1e-12))),
        "adjusted_base_median": float(np.median(mass["base"][covered] / np.maximum(pop_of_correct["base"][covered], 1e-12))),
        "note": "mean of mass/popularity is heavy-tailed; the median is reported beside it",
    }
    # anonymous representative samples: the median |delta| row of only_dcb / only_base
    for g in ("only_dcb", "only_base"):
        msk = np.flatnonzero(groups[g])
        if msk.size == 0:
            continue
        order = msk[np.argsort(np.abs(delta[msk]))]
        for row in order[len(order) // 2: len(order) // 2 + 2]:
            report["examples"].append({"group": g, "global_row": int(row),
                                       "history_len": len(test[row]["seen_history"]),
                                       "suffix_support": int(support[row]),
                                       "dcb_mass": float(mass["dcb"][row]), "base_mass": float(mass["base"][row]),
                                       "dcb_rank": int(rank_c["dcb"][row]), "base_rank": int(rank_c["base"][row]),
                                       "dcb_l1_rank_in_beam": int(trace["dcb"].get("l1_rank", np.zeros(N))[row])
                                       if "l1_rank" in trace["dcb"] else None,
                                       "base_l1_rank_in_beam": int(trace["base"].get("l1_rank", np.zeros(N))[row])
                                       if "l1_rank" in trace["base"] else None})
    (OUT / "ANALYSIS_348.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("reproduction", "coverage", "mass", "groups")}, indent=1, default=str))
    print("popularity adjusted:", report["popularity"]["adjusted_dcb"], report["popularity"]["adjusted_base"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
