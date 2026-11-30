"""Issue #349: paired Stage3 comparison vs dcb68899 plus the four closed-triangle bands."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SEED = 42
N = 24772
CAND = REPO / "results/stage3_T5Train/TIGER_2018_jaccard_rq"
BASE = REPO / "results/stage3_T5Train/TIGER_2018_beh_rq"
BASE_GEN = "Nov-29-2026_19-23-18"
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

BANDS = [("1-5", 1, 5), ("6-20", 6, 20), ("21-100", 21, 100), (">100", 101, 10**9)]


def newest_generation(root: Path) -> Path:
    found = sorted(root.glob("logs/Amazon_2018_Instruments/*/test_final.json"))
    if not found:
        raise SystemExit("no test_final under %s" % root)
    return found[-1].parent


def load_ranks(gen: Path) -> np.ndarray:
    out = np.full(N, -1, dtype=np.int64)
    for path in sorted((gen / "predictions").glob("rank*.jsonl")):
        for line in path.open():
            if line.strip():
                r = json.loads(line)
                out[int(r["global_row"])] = -1 if r["target_rank"] is None else int(r["target_rank"])
    return out


def load_trace(gen: Path) -> dict:
    tr = np.load(gen / "decode_trace.npz", allow_pickle=False)
    order = np.argsort(tr["global_row"])
    out = {k: tr[k][order] for k in ("global_row", "L1_survived", "L2_survived", "L3_survived", "sid_in_final", "hit")}
    out["identity"] = json.loads(str(tr["identity_json"]))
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


def band_of(cn: np.ndarray) -> np.ndarray:
    out = np.full(len(cn), "other", dtype=object)
    for name, lo, hi in BANDS:
        out[(cn >= lo) & (cn <= hi)] = name
    return out


def main() -> int:
    test = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                         columns=["user", "seen_history", "target"]).to_pylist()
    assert len(test) == N
    users = np.array([str(r["user"]) for r in test])
    anchors = np.array([int(r["seen_history"][-1]) if r["seen_history"] else -1 for r in test])
    targets = np.array([int(r["target"]) for r in test])
    graph = load_graph()
    und = graph.undirected.tocsr()
    fwd = graph.forward.tocsr()
    has = anchors >= 0
    direct = np.zeros(N, dtype=bool)
    cn = np.zeros(N, dtype=np.int64)
    idx = np.flatnonzero(has)
    direct[idx] = (und[anchors[idx], targets[idx]] > 0).ravel()
    for i in idx:
        a, t = anchors[i], targets[i]
        na = set(und.indices[und.indptr[a]:und.indptr[a + 1]].tolist())
        nt = set(und.indices[und.indptr[t]:und.indptr[t + 1]].tolist())
        cn[i] = len(na & nt)
    closed = has & direct & (cn > 0)
    bands = band_of(cn)
    cand_gen = newest_generation(CAND)
    base_gen = BASE / "logs/Amazon_2018_Instruments" / BASE_GEN
    rc, rb = load_ranks(cand_gen), load_ranks(base_gen)
    tc, tb = load_trace(cand_gen), load_trace(base_gen)
    assert tc["identity"]["rank_mismatches"] == 0 and tb["identity"]["rank_mismatches"] == 0
    hc = (rc >= 0) & (rc < 10)
    hb = (rb >= 0) & (rb < 10)
    diff = hc.astype(np.int64) - hb.astype(np.int64)
    report = {"schema": "genrec.issue351.analysis/1", "rows": N,
              "generations": {"candidate": str(cand_gen.relative_to(REPO)),
                              "baseline": str(base_gen.relative_to(REPO))},
              "reproduction": {"candidate_r10": float(hc.mean()), "baseline_r10": float(hb.mean()),
                               "baseline_test_final": json.loads((base_gen / "test_final.json").read_text())["test_recall@10"],
                               "candidate_test_final": json.loads((cand_gen / "test_final.json").read_text())["test_recall@10"]},
              "primary": {"r10_candidate": float(hc.mean()), "r10_baseline": float(hb.mean()),
                          "delta": float(diff.mean()), "net_hits": int(diff.sum()),
                          "cand_only": int((diff > 0).sum()), "base_only": int((diff < 0).sum()),
                          "ci95_user_bootstrap": user_boot(diff, users),
                          "rule": "95% CI lower > 0",
                          "passes": bool(user_boot(diff, users)[0] > 0)},
              "bands": {}}
    for name, lo, hi in BANDS:
        msk = closed & (bands == name)
        n_b = int(msk.sum())
        d = diff[msk]
        entry = {"rows": n_b, "cand_only": int((d > 0).sum()), "base_only": int((d < 0).sum()),
                 "net": int(d.sum()), "r10_candidate": float(hc[msk].mean()) if n_b else None,
                 "r10_baseline": float(hb[msk].mean()) if n_b else None,
                 "delta_mean": float(d.mean()) if n_b else None,
                 "ci95_user_bootstrap": user_boot(d, users[msk]) if n_b else None,
                 "l1_in_beam": {"candidate": float(tc["L1_survived"][msk].mean()) if n_b else None,
                                "baseline": float(tb["L1_survived"][msk].mean()) if n_b else None},
                 "both_l1_l2": {"rows": int((tc["L1_survived"][msk] & tb["L1_survived"][msk]).sum()),
                                "candidate": float(tc["L2_survived"][msk & tc["L1_survived"] & tb["L1_survived"]].mean()) if n_b else None,
                                "baseline": float(tb["L2_survived"][msk & tc["L1_survived"] & tb["L1_survived"]].mean()) if n_b else None},
                 "l3_in_beam": {"candidate": float(tc["L3_survived"][msk].mean()) if n_b else None,
                                "baseline": float(tb["L3_survived"][msk].mean()) if n_b else None},
                 "sid_in_final": {"candidate": float(tc["sid_in_final"][msk].mean()) if n_b else None,
                                  "baseline": float(tb["sid_in_final"][msk].mean()) if n_b else None}}
        report["bands"][name] = entry
    # the issue's extra stratum: no direct edge but a common neighbour
    nd = has & (~direct) & (cn > 0)
    n_nd = int(nd.sum())
    d_nd = diff[nd]
    report["no_direct_common_neighbour"] = {
        "rows": n_nd,
        "cand_only": int((d_nd > 0).sum()), "base_only": int((d_nd < 0).sum()),
        "net": int(d_nd.sum()),
        "r10_candidate": float(hc[nd].mean()) if n_nd else None,
        "r10_baseline": float(hb[nd].mean()) if n_nd else None,
        "delta_mean": float(d_nd.mean()) if n_nd else None,
        "ci95_user_bootstrap": user_boot(d_nd, users[nd]) if n_nd else None,
        "l1_in_beam": {"candidate": float(tc["L1_survived"][nd].mean()) if n_nd else None,
                       "baseline": float(tb["L1_survived"][nd].mean()) if n_nd else None},
    }
    report["closed_triangles"] = int(closed.sum())
    (OUT / "ANALYSIS_351.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({"reproduction": report["reproduction"], "primary": report["primary"],
                      "closed": report["closed_triangles"],
                      "bands": {k: {kk: vv for kk, vv in v.items() if kk in ("rows", "cand_only", "base_only", "net", "delta_mean", "ci95_user_bootstrap")}
                                for k, v in report["bands"].items()}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
