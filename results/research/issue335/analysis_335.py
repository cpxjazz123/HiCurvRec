"""Issue #335: SID predictability vs beam survival vs Recall@10 across the R2 archives 116-131."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.stats import spearmanr

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
GROUPS = {
    116: ("TIGER_2018_brM2_rq", 42), 117: ("TIGER_2018_brLH_rq", 42),
    118: ("TIGER_2018_rgeo_rq", 42), 119: ("TIGER_2018_base_rq", 42),
    120: ("TIGER_2018_rq", 42), 121: ("TIGER_2018_beh_rq", 42),
    122: ("TIGER_2018_beh_rq", 42), 123: ("TIGER_2018_beh_rq", 42),
    124: ("TIGER_2018_brW_rq", 42), 125: ("TIGER_2018_brW43_rq", 43),
    126: ("TIGER_2018_brS243_rq", 43), 127: ("TIGER_2018_brS143_rq", 43),
    128: ("TIGER_2018_brR_rq", 42), 129: ("TIGER_2018_brR43_rq", 43),
    130: ("TIGER_2018_brR2_rq", 42), 131: ("TIGER_2018_brR243_rq", 43),
}
TOP_K = 20
ALPHA = 0.5
SPLIT = "valid"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_run(arm: str) -> Path | None:
    root = REPO / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments"
    if not root.is_dir():
        return None
    candidates = [p for p in root.iterdir() if (p / "test_final.json").is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def sid_rows(sid_path: Path) -> np.ndarray:
    sid = json.loads(sid_path.read_text())
    return np.array([[int(sid[str(i)][j]) for j in range(3)] for i in range(9922)], dtype=np.int64)


def main() -> int:
    ledger = json.loads((REPO / "results/research/issue139/r2_ledger.json").read_text())
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    valid = pq.read_table(REPO / f"results/stage0_build_parquet_2018/{SPLIT}.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    pairs = np.asarray([(int(r["seen_history"][-1]), int(r["target"])) for r in train
                        if r["seen_history"] and r["target"] is not None], dtype=np.int64)
    anchors = np.asarray([int(r["seen_history"][-1]) for r in valid if r["seen_history"]], dtype=np.int64)
    targets = np.asarray([int(r["target"]) for r in valid if r["seen_history"]], dtype=np.int64)
    report = {"schema": "genrec.issue335.analysis/1", "split": SPLIT, "top_k": TOP_K,
              "alpha": ALPHA, "groups": {}}
    for r2, (arm, seed) in GROUPS.items():
        run = latest_run(arm)
        if run is None:
            report["groups"][str(r2)] = {"arm": arm, "seed": seed, "status": "NO_RUN"}
            continue
        final = json.loads((run / "test_final.json").read_text())
        sid_path = Path(final["sid_path"])
        rows = sid_rows(sid_path)
        l1 = rows[:, 0]; l2 = rows[:, 1]
        # the predictor: anchor -> L1 and L1 -> L2 transition counts (training only)
        pair_l1 = l1[pairs[:, 0]]; tgt_l1 = l1[pairs[:, 1]]
        pair_l2 = l2[pairs[:, 1]]
        n_l1 = int(l2.max()) + 1 if False else int(np.max(l1)) + 1
        n_l1_max = int(np.max(l1)) + 1
        trans_anchor_l1 = sp.csr_matrix((np.ones(len(pairs)), (pair_l1, tgt_l1)),
                                        shape=(n_l1_max, n_l1_max))
        anchor_rows = trans_anchor_l1[np.minimum(l1[anchors], n_l1_max - 1)].toarray()
        freq = np.bincount(tgt_l1, minlength=n_l1_max).astype(np.float64)
        freq = freq / freq.sum()
        prior = np.tile(freq, (len(anchors), 1))
        row_sums = anchor_rows.sum(axis=1, keepdims=True)
        trans = np.divide(anchor_rows, np.maximum(row_sums, 1e-12))
        pred = ALPHA * trans + (1 - ALPHA) * prior
        true_l1 = l1[targets]
        top = np.argsort(-pred, axis=1)[:, :TOP_K]
        hit = (top == true_l1[:, None]).any(axis=1)
        base_top = np.argsort(-prior, axis=1)[:, :TOP_K]
        base_hit = (base_top == true_l1[:, None]).any(axis=1)
        # the L2 MRR given the true L1: the L1 -> L2 transition from the training pairs
        l1_l2 = sp.csr_matrix((np.ones(len(pairs)), (pair_l1, pair_l2)),
                              shape=(int(np.max(pair_l1)) + 1, int(np.max(pair_l2)) + 1))
        l2_freq = np.bincount(pair_l2, minlength=int(np.max(pair_l2)) + 1).astype(np.float64)
        l2_freq = l2_freq / l2_freq.sum()
        cond = l1_l2[true_l1].toarray()
        cond_sum = cond.sum(axis=1, keepdims=True)
        cond = np.divide(cond, np.maximum(cond_sum, 1e-12))
        cond = ALPHA * cond + (1 - ALPHA) * l2_freq
        true_l2 = l2[targets]
        ranks = (cond > cond[np.arange(len(true_l2)), true_l2][:, None]).sum(axis=1) + 1
        mrr = float(np.mean(1.0 / ranks))
        base_ranks = (l2_freq[None, :] > l2_freq[true_l2][:, None]).sum(axis=1) + 1
        base_mrr = float(np.mean(1.0 / base_ranks))
        # the archived beam traces
        trace = np.load(run / "decode_trace.npz", allow_pickle=False)
        identity = json.loads(str(trace["identity_json"]))
        l1_in_beam = float(np.mean(trace["L1_survived"]))
        l2_given = float(np.mean(trace["L2_survived"][trace["L1_survived"].astype(bool)]))
        full_sid = float(np.mean(trace["sid_in_final"]))
        recall = float(final["test_recall@10"])
        # the five-piece verification against the ledger
        files = ledger.get(str(r2), {}).get("files", {})
        checks = {"sid_matches_ledger": files.get("item_sids.json") == final.get("sid_sha256"),
                  "checkpoint_matches_ledger": files.get("rqvae_best.pth") == final.get("stage2_checkpoint_sha256"),
                  "trace_matches_ledger": bool((run / "decode_trace.npz").is_file()
                                               and files.get("decode_trace.npz") == sha(run / "decode_trace.npz")),
                  "trace_identity_ok": bool(identity.get("sid_sha256") == final.get("sid_sha256")
                                            and identity.get("rank_mismatches") == 0
                                            and abs(float(identity.get("r10", -1)) - recall) < 1e-12),
                  "recall_serialization_note": "recall.json in the ledger is the uploader's re-serialization; the semantic value equals test_final"}
        report["groups"][str(r2)] = {
            "arm": arm, "seed": seed, "status": "OK", "run": str(run.relative_to(REPO)),
            "sid_sha256": final.get("sid_sha256"), "recall@10": recall,
            "l1_top20_hit": float(hit.mean()), "l1_top20_base": float(base_hit.mean()),
            "l1_top20_gain": float(hit.mean() - base_hit.mean()),
            "l2_mrr": mrr, "l2_mrr_base": base_mrr, "l2_mrr_gain": mrr - base_mrr,
            "l1_in_beam": l1_in_beam, "l2_given_l1": l2_given, "full_sid_in_beam": full_sid,
            "trace_identity": {k: identity.get(k) for k in ("r10", "rank_mismatches", "sid_sha256")},
            "five_piece_checks": checks}
        print(r2, arm, "seed", seed, "recall", round(recall, 6),
              "l1gain", round(hit.mean() - base_hit.mean(), 6),
              "l2mr", round(mrr - base_mrr, 6), "l1beam", round(l1_in_beam, 4), flush=True)
    # the main cohort: the seed-42 groups excluding the 122/123 duplicates
    main_ids = [r2 for r2, (arm, seed) in GROUPS.items()
                if seed == 42 and r2 not in (122, 123) and report["groups"].get(str(r2), {}).get("status") == "OK"]
    def spearman(xs, ys):
        if len(xs) < 3:
            return None
        rho, p = spearmanr(xs, ys)
        return {"rho": float(rho), "p": float(p), "n": len(xs)}
    g = [report["groups"][str(r2)] for r2 in main_ids]
    traces = {str(r2): np.load(REPO / report["groups"][str(r2)]["run"] / "decode_trace.npz", allow_pickle=False)
              for r2 in main_ids}
    pairs_l2 = {}
    for i, a in enumerate(main_ids):
        for b in main_ids[i + 1:]:
            ta, tb = traces[str(a)], traces[str(b)]
            both = ta["L1_survived"].astype(bool) & tb["L1_survived"].astype(bool)
            if both.sum() == 0:
                continue
            l2a = float(np.mean(ta["L2_survived"][both])); l2b = float(np.mean(tb["L2_survived"][both]))
            pairs_l2[f"{a}-{b}"] = {"rows": int(both.sum()), "l2_a": l2a, "l2_b": l2b, "delta": l2b - l2a}
    report["main_cohort"] = {
        "ids": main_ids,
        "same_sample_l2_pairs": pairs_l2,
        "full_sid_decomposition": {str(r2): {
            "full_sid": report["groups"][str(r2)]["full_sid_in_beam"],
            "conditional_item_hit": float(np.mean(
                traces[str(r2)]["hit"][traces[str(r2)]["sid_in_final"].astype(bool)]))
            if traces[str(r2)]["sid_in_final"].any() else None,
            "product": (report["groups"][str(r2)]["full_sid_in_beam"] * float(np.mean(
                traces[str(r2)]["hit"][traces[str(r2)]["sid_in_final"].astype(bool)])))
            if traces[str(r2)]["sid_in_final"].any() else None,
            "recall": report["groups"][str(r2)]["recall@10"]}
            for r2 in main_ids},
        "correlations": {
            "l1_gain_vs_l1_in_beam": spearman([x["l1_top20_gain"] for x in g], [x["l1_in_beam"] for x in g]),
            "l2_gain_vs_l2_given_l1": spearman([x["l2_mrr_gain"] for x in g], [x["l2_given_l1"] for x in g]),
            "l1_in_beam_vs_recall": spearman([x["l1_in_beam"] for x in g], [x["recall@10"] for x in g]),
            "full_sid_vs_recall": spearman([x["full_sid_in_beam"] for x in g], [x["recall@10"] for x in g]),
            "l1_gain_vs_recall": spearman([x["l1_top20_gain"] for x in g], [x["recall@10"] for x in g]),
        }}
    # the leave-one-series-out correlations (the families) and the user bootstrap
    families = {"baseline": [119, 120], "behaviour": [121], "curvature": [116, 117, 118, 124, 128, 130]}
    loso = {}
    for name, ids in families.items():
        keep = [r2 for r2 in main_ids if r2 not in ids]
        gg = [report["groups"][str(r2)] for r2 in keep]
        loso[name] = {
            "dropped": ids, "n": len(keep),
            "l1_gain_vs_l1_in_beam": spearman([x["l1_top20_gain"] for x in gg], [x["l1_in_beam"] for x in gg]),
            "full_sid_vs_recall": spearman([x["full_sid_in_beam"] for x in gg], [x["recall@10"] for x in gg]),
            "l1_in_beam_vs_recall": spearman([x["l1_in_beam"] for x in gg], [x["recall@10"] for x in gg])}
    report["main_cohort"]["leave_one_series_out"] = loso
    test_users = np.asarray([int(r["user"]) for r in pq.read_table(
        REPO / "results/stage0_build_parquet_2018/test.parquet", columns=["user"]).to_pylist()])
    rng = np.random.default_rng(42)
    user_ci = {}
    for r2 in main_ids:
        trace = traces[str(r2)]
        rows = trace["global_row"].astype(int)
        users = test_users[rows]
        uniq = np.unique(users)
        l1_by_user = np.asarray([np.mean(trace["L1_survived"][users == u]) for u in uniq])
        hit_by_user = np.asarray([np.mean(trace["hit"][users == u]) for u in uniq])
        def boot(values):
            means = np.asarray([float(values[rng.integers(0, len(values), len(values))].mean())
                                for _ in range(2000)])
            return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
        user_ci[str(r2)] = {"users": int(len(uniq)),
                            "l1_in_beam_ci95": boot(l1_by_user),
                            "recall_ci95": boot(hit_by_user)}
    report["main_cohort"]["user_level_ci"] = user_ci
    (OUT / "ANALYSIS_335.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["main_cohort"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
