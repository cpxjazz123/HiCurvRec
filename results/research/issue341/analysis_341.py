"""Issue #341 C5/C6: training negatives vs the real beam competitors.

Uses only frozen artifacts: the branch tables, the trained SIDs, the test pairs, the replay
competitors (competitors_341.py) and the graph labels. Builds the per-arm overlap tables between
the training negatives' trained SID prefixes and the same-parent L2 competitors, the deterministic
frequency-matched ordinary-negative reference, the per-user bootstrap intervals and the
reconciliation categories from CONTRACT_341.md. No training, no SID change.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

N_ITEMS = 9922
K_HARD = 2
SEED = 42
SIDS = {
    "ref": REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json",
    "hardT": REPO / "results/stage2_RQ-VAE/_runs/stage2_ad6cf8fc08f44262aca9d3812e49d471/TIGER_2018_hardT_rq/result/item_sids.json",
    "hardC": REPO / "results/stage2_RQ-VAE/_runs/stage2_4ef9375e1c054275bf1c083e09039b45/TIGER_2018_hardC_rq/result/item_sids.json",
}
TABLES = {
    "hardT": REPO / "results/research/issue340/branch_table340_cand.npz",
    "hardC": REPO / "results/research/issue340/branch_table340_ctrl.npz",
}
GEN = {
    "hardT": REPO / "results/stage3_T5Train/TIGER_2018_hardT_rq/logs/Amazon_2018_Instruments/Nov-30-2026_15-14-00",
    "hardC": REPO / "results/stage3_T5Train/TIGER_2018_hardC_rq/logs/Amazon_2018_Instruments/Nov-30-2026_15-15-39",
}
RNG = np.random.default_rng(SEED)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_sid(p: Path) -> np.ndarray:
    d = json.loads(p.read_text())
    return np.array([[int(d[str(i)][j]) for j in range(3)] for i in range(N_ITEMS)], dtype=np.int64)


def user_boot(per_row: np.ndarray, users: np.ndarray, draws: int = 2000) -> list[float]:
    """The user-block bootstrap of the mean of a per-row statistic."""
    uniq, inv = np.unique(users, return_inverse=True)
    sums = np.bincount(inv, weights=per_row, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq))
    rng = np.random.default_rng(SEED + 1)
    means = np.empty(draws)
    total = len(per_row)
    for d in range(draws):
        pick = rng.integers(0, len(uniq), len(uniq))
        means[d] = sums[pick].sum() / max(1, counts[pick].sum())
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> int:
    match = np.load(OUT / "TABLE_MATCH_341.npz")
    row_of = match["row_of"].astype(np.int64)
    exact = match["exact"].astype(bool)
    mining = match["mining"].astype(np.int64)
    t_anchor = match["t_anchor"].astype(np.int64)
    t_target = match["t_target"].astype(np.int64)
    test = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                         columns=["user", "seen_history", "target"]).to_pylist()
    users = np.array([str(r["user"]) for r in test])
    n_test = len(test)
    graph = load_graph()
    fwd = graph.forward.tocsr(); und = graph.undirected.tocsr()
    direct = np.asarray(fwd[t_anchor, t_target]).ravel() > 0
    tri = (und @ und).tocsr()
    triangle = np.asarray(tri[t_anchor, t_target]).ravel() > 0
    closed = direct & triangle
    sid = {k: load_sid(p) for k, p in SIDS.items()}
    code = {k: v + 1 for k, v in sid.items()}
    arms = {}
    boots = {}
    for arm, tpath in TABLES.items():
        table = np.load(tpath)
        hard = table["hard"].astype(np.int64)
        ordinary = table["negatives"].astype(np.int64)
        comp = np.load(OUT / ("COMPETITORS_%s.npz" % {"hardT": "TIGER_2018_hardT_rq", "hardC": "TIGER_2018_hardC_rq"}[arm]))
        l1_in = comp["l1_in_beam"].astype(bool)
        l2_in = comp["l2_in_beam"].astype(bool)
        occ_tokens = comp["occ_tokens"].astype(np.int64)
        near_tokens = comp["near_tokens"].astype(np.int64)
        l2_rank = comp["l2_rank"].astype(np.int64)
        tie_n = comp["tie_n"].astype(np.int64)
        true_l1 = comp["true_l1"].astype(np.int64)
        true_l2 = comp["true_l2"].astype(np.int64)
        hit = comp["hit"].astype(bool)
        tr = code[arm]
        # the prefix -> item map in the trained SID
        prefix_items: dict[tuple[int, int], list[int]] = {}
        for i in range(N_ITEMS):
            prefix_items.setdefault((int(tr[i, 0]), int(tr[i, 1])), []).append(i)
        # the frequency: the training out-degree of the item
        freq = np.bincount(t_anchor, minlength=N_ITEMS)
        train_pairs = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                                    columns=["seen_history", "target"]).to_pylist()
        seen = {}
        for r in train_pairs:
            if r["seen_history"] and r["target"] is not None:
                seen.setdefault(int(r["seen_history"][-1]), set()).add(int(r["target"]))
        # the legal pool per mining target (same L1 / different L2, excluding the anchor's observed
        # and direct neighbours) -- identical to the #340 build
        by_l1 = {v: np.flatnonzero(sid["ref"][:, 0] == v) for v in np.unique(sid["ref"][:, 0])}
        by_l1_l2 = {(int(a), int(b)): np.flatnonzero((sid["ref"][:, 0] == a) & (sid["ref"][:, 1] == b))
                    for a, b in sid["ref"][:, :2]}
        rev = fwd.T.tocsr()

        def pool_for(anchor: int, target: int) -> np.ndarray:
            cand = np.setdiff1d(by_l1[int(sid["ref"][target, 0])],
                                by_l1_l2[(int(sid["ref"][target, 0]), int(sid["ref"][target, 1]))],
                                assume_unique=True)
            drop = seen.get(anchor, set()) | {anchor}
            dcols = set(fwd[anchor].indices) | set(rev[anchor].indices)
            if len(cand) == 0:
                return cand
            mask = np.array([(int(x) not in drop and int(x) not in dcols) for x in cand], dtype=bool)
            return cand[mask]
        pool_cache = {}

        def get_pool(a: int, t: int):
            key = (a, t)
            if key not in pool_cache:
                pool_cache[key] = pool_for(a, t)
            return pool_cache[key]

        # per-row overlap indicators
        rows = {}
        for name in ("hard_prefix", "hard_prefix_near", "hard_item", "ref_prefix", "ord_prefix",
                     "hard_same_l1", "ref_l1_aligned", "hard_same_ref_l1"):
            rows[name] = np.zeros(n_test, dtype=np.float64)
        # the reference (mining) SID tokens for the test targets
        t_ref_l1 = code["ref"][t_target, 0]
        n_occ = np.zeros(n_test, dtype=np.int64)
        n_hard = np.zeros(n_test, dtype=np.int64)
        n_ref = np.zeros(n_test, dtype=np.int64)
        for j in np.flatnonzero(row_of >= 0):
            i = int(row_of[j])
            a = int(t_anchor[j]); t = int(t_target[j]); tl1 = int(tr[t, 0])
            comp_prefixes = set()
            near_prefixes = set()
            for tok in occ_tokens[j]:
                if tok < 0:
                    continue
                comp_prefixes.add((int(true_l1[j]), int(tok)))
            for tok in near_tokens[j]:
                if tok < 0:
                    continue
                near_prefixes.add((int(true_l1[j]), int(tok)))
            n_occ[j] = int((occ_tokens[j] >= 0).sum())
            # the trained hard negatives of the mining row
            negs = [int(x) for x in hard[i] if x >= 0]
            n_hard[j] = len(negs)
            for x in negs:
                if int(tr[x, 0]) == tl1:
                    rows["hard_same_l1"][j] = 1.0
                if int(code["ref"][x, 0]) == int(t_ref_l1[j]):
                    rows["hard_same_ref_l1"][j] = 1.0
                if (int(tr[x, 0]), int(tr[x, 1])) in comp_prefixes:
                    rows["hard_prefix"][j] = 1.0
                if (int(tr[x, 0]), int(tr[x, 1])) in near_prefixes:
                    rows["hard_prefix_near"][j] = 1.0
                items = prefix_items.get((int(tr[x, 0]), int(tr[x, 1])), [])
                if len(items) == 1 and items[0] == x:
                    rows["hard_item"][j] = 1.0
            rows["ref_l1_aligned"][j] = float(any(int(code["ref"][x, 0]) == int(t_ref_l1[j])
                                                  for x in negs))
            # the actual ordinary negatives (the baseline pool) for reference
            for x in ordinary[i]:
                if x < 0:
                    continue
                if (int(tr[x, 0]), int(tr[x, 1])) in comp_prefixes:
                    rows["ord_prefix"][j] = 1.0
            # the frequency-matched ordinary-negative reference: same budget/pool/parent/frequency
            pool = get_pool(a, t)
            if len(pool) and negs:
                n_ref[j] = min(K_HARD, len(pool))
                fneg = [int(freq[x]) for x in negs]
                order = sorted((min(abs(int(freq[x]) - f) for f in fneg), int(x)) for x in pool)
                picked = []
                for _, x in order:
                    if x in negs:
                        continue
                    picked.append(x)
                    if len(picked) == n_ref[j]:
                        break
                for x in picked:
                    if (int(tr[x, 0]), int(tr[x, 1])) in comp_prefixes:
                        rows["ref_prefix"][j] = 1.0
        # the subsets and the overlap tables
        base = row_of >= 0
        groups = {
            "all_matched": base,
            "exact": exact,
            "same_training_l1": base & np.array([
                bool(mining[int(row_of[j])] >= 0)
                and int(code["ref"][mining[int(row_of[j])], 0]) == int(t_ref_l1[j])
                for j in range(n_test)]),
            "l1_in_beam": base & l1_in,
            "both_arms_l1": None,
            "closed_triangle": base & closed,
            "closed_both_l1": base & closed & l1_in,
            "closed_l2_pruned": base & closed & l1_in & (~l2_in),
        }
        arms[arm] = {"rows": rows, "l1_in": l1_in, "l2_in": l2_in, "l2_rank": l2_rank,
                     "tie_n": tie_n, "hit": hit, "n_occ": n_occ, "n_hard": n_hard,
                     "n_ref": n_ref, "true_l1": true_l1, "true_l2": true_l2}
        table_out = {}
        for gname, g in groups.items():
            if g is None or g.sum() == 0:
                continue
            entry = {"rows": int(g.sum())}
            for name in ("hard_prefix", "hard_prefix_near", "hard_item", "ref_prefix", "ord_prefix",
                         "hard_same_l1", "hard_same_ref_l1"):
                entry[name + "_rate"] = float(rows[name][g].mean())
                entry[name + "_n"] = int(rows[name][g].sum())
            entry["preemption_rate"] = float((n_occ[g] > 0).mean())
            entry["occ_mean"] = float(n_occ[g].mean())
            entry["l2_survived"] = float(l2_in[g].mean())
            entry["hit"] = float(hit[g].mean())
            entry["l2_rank_median"] = float(np.median(l2_rank[g])) if (l2_rank[g] >= 0).any() else None
            table_out[gname] = entry
        # the per-user paired interval: the hard-prefix minus the reference-prefix overlap
        diff = rows["hard_prefix"] - rows["ref_prefix"]
        diff_o = rows["hard_prefix"] - rows["ord_prefix"]
        table_out["paired_intervals"] = {
            "hard_minus_ref": {"mean": float(diff[base].mean()),
                               "ci95": user_boot(diff[base], users[base])},
            "hard_minus_ordinary": {"mean": float(diff_o[base].mean()),
                                    "ci95": user_boot(diff_o[base], users[base])},
            "overlap_ci_hard": user_boot(rows["hard_prefix"][base], users[base]),
            "overlap_ci_ref": user_boot(rows["ref_prefix"][base], users[base]),
        }
        arms[arm]["table"] = table_out
        arms[arm]["r10"] = float(hit.mean())
    # the both-arms subsets
    both = row_of >= 0
    both_l1 = arms["hardT"]["l1_in"] & arms["hardC"]["l1_in"] & both
    report = {"schema": "genrec.issue341.analysis/1", "rows": n_test,
              "matched": int((row_of >= 0).sum()), "exact": int(exact.sum()),
              "closed_triangle": int((closed & (row_of >= 0)).sum()),
              "both_l1": int(both_l1.sum()),
              "arms": {}}
    for arm in TABLES:
        a = arms[arm]
        gb = both_l1
        entry = {"r10": a["r10"], "table": a["table"]}
        if gb.sum():
            entry["both_l1"] = {
                "rows": int(gb.sum()),
                "l2_survived": float(a["l2_in"][gb].mean()),
                "hit": float(a["hit"][gb].mean()),
                "hard_prefix_rate": float(a["rows"]["hard_prefix"][gb].mean()),
                "ref_prefix_rate": float(a["rows"]["ref_prefix"][gb].mean()),
                "hard_same_l1_rate": float(a["rows"]["hard_same_l1"][gb].mean()),
                "preemption_rate": float((a["n_occ"][gb] > 0).mean()),
            }
            cl = gb & closed
            if cl.sum():
                entry["closed_both_l1"] = {"rows": int(cl.sum()),
                                           "l2_survived": float(a["l2_in"][cl].mean()),
                                           "hit": float(a["hit"][cl].mean()),
                                           "hard_prefix_rate": float(a["rows"]["hard_prefix"][cl].mean())}
                pr = cl & (~a["l2_in"])
                if pr.sum():
                    entry["closed_both_l1_l2_pruned"] = {
                        "rows": int(pr.sum()),
                        "hard_prefix_rate": float(a["rows"]["hard_prefix"][pr].mean()),
                        "hard_same_l1_rate": float(a["rows"]["hard_same_l1"][pr].mean()),
                        "preemption_rate": float((a["n_occ"][pr] > 0).mean()),
                        "occ_mean": float(a["n_occ"][pr].mean()),
                        "l2_rank_median": float(np.median(a["l2_rank"][pr]))
                        if (a["l2_rank"][pr] >= 0).any() else None,
                    }
        report["arms"][arm] = entry
    # the reconciliation categories (per arm): precedence over the rows with usable beam data
    matched_rows = row_of >= 0
    for arm in TABLES:
        a = arms[arm]
        r = a["rows"]
        m = matched_rows & a["l1_in"]
        unid = ~m
        covered = m & (r["hard_prefix"] > 0)
        cov = covered & (~a["l2_in"])
        eff = covered & a["l2_in"]
        misalign = m & ~covered & (r["hard_same_l1"] > 0)
        post = m & ~covered & (r["hard_same_l1"] == 0) & (r["ref_l1_aligned"] > 0)
        mis = m & ~covered & (r["hard_same_l1"] == 0) & (r["ref_l1_aligned"] == 0)
        cat = {"sampling_mismatch": int(mis.sum()),
               "post_training_prefix_change": int(post.sum()),
               "prefix_misaligned_same_parent": int(misalign.sum()),
               "coverage_without_effect": int(cov.sum()),
               "coverage_with_effect": int(eff.sum()),
               "unidentifiable": int(unid.sum())}
        surv = {}
        for name, g in (("sampling_mismatch", mis), ("post_training_prefix_change", post),
                        ("prefix_misaligned_same_parent", misalign),
                        ("coverage_without_effect", cov), ("coverage_with_effect", eff)):
            if g.sum():
                surv[name] = {"rows": int(g.sum()),
                              "l1_in_beam": float(a["l1_in"][g].mean()),
                              "l2_survived": float(a["l2_in"][g].mean()),
                              "hit": float(a["hit"][g].mean()),
                              "preemption_rate": float((a["n_occ"][g] > 0).mean())}
        report["arms"][arm]["reconciliation"] = {"categories": cat, "subsets": surv}
    (OUT / "ANALYSIS_341.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("rows", "matched", "exact", "closed_triangle", "both_l1")}, indent=1))
    for arm in TABLES:
        print("==", arm)
        for g, e in report["arms"][arm]["table"].items():
            if isinstance(e, dict) and "rows" in e:
                print(" ", g, e["rows"], "hard_pref", round(e["hard_prefix_rate"], 4),
                      "ref_pref", round(e["ref_prefix_rate"], 4), "ord_pref", round(e["ord_prefix_rate"], 4),
                      "l2", round(e["l2_survived"], 4), "hit", round(e["hit"], 4),
                      "preempt", round(e["preemption_rate"], 4))
        print("  paired:", report["arms"][arm]["table"]["paired_intervals"])
        if "both_l1" in report["arms"][arm]:
            print("  both_l1:", report["arms"][arm]["both_l1"])
        print("  recon:", report["arms"][arm]["reconciliation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
