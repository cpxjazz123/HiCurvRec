"""Issue #336: higher-order item relations within L1 and context separation within L2.

The training graph reuses the frozen construction of results/research/behavior_graph/metadata.json
(E = the consecutive tracked pairs of the sequences, in order, undirected, deduplicated; the node id
= the stage 0 item id) applied to the 2018 train.parquet — the infra graph itself is the 2023
generation (its source is results/stage0_build_parquet/train.parquet) and is not mixed here.
The higher-order counts use the sparse matrix powers (no Python adjacency loops).
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
GROUPS = {
    123: {"arm": "TIGER_2018_beh_rq", "stage2": "stage2_dcb688995daf439fa1d4dbf6e7784253",
          "stage3": "Nov-29-2026_19-23-18", "recall": 0.103585},
    121: {"arm": "TIGER_2018_beh_rq", "stage2": "stage2_2ad97bf6f33e4fdc855d67efa98de7b5",
          "stage3": "Nov-29-2026_18-06-33", "recall": 0.077184},
    117: {"arm": "TIGER_2018_brLH_rq", "stage2": "stage2_64407d56c4ee4e8c9c79146e3bc62115",
          "stage3": "Nov-30-2026_01-38-13", "recall": 0.078274},
}
PAIR_CAP = 50_000
RNG = np.random.default_rng(42)
N = 9922


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sid_rows(path: Path) -> np.ndarray:
    sid = json.loads(path.read_text())
    return np.array([[int(sid[str(i)][j]) for j in range(3)] for i in range(N)], dtype=np.int64)


def main() -> int:
    ledger = json.loads((REPO / "results/research/issue139/r2_ledger.json").read_text())
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    pairs = np.asarray([(int(r["seen_history"][-1]), int(r["target"])) for r in train
                        if r["seen_history"] and r["target"] is not None], dtype=np.int64)
    # the frozen behavior-graph construction on the 2018 sequences (in order; the consecutive
    # pairs inside each history plus the last->target pair)
    seq_pairs = []
    for r in train:
        h = [int(x) for x in r["seen_history"]]
        seq_pairs.extend(zip(h[:-1], h[1:]))
        if h and r["target"] is not None:
            seq_pairs.append((h[-1], int(r["target"])))
    seq_pairs = np.asarray(seq_pairs, dtype=np.int64)
    forward = sp.csr_matrix((np.ones(len(seq_pairs)), (seq_pairs[:, 0], seq_pairs[:, 1])), shape=(N, N))
    forward.data[:] = 1.0
    und = (forward + forward.T); und.data[:] = 1.0
    und = und.tocsr()
    deg = np.asarray(und.sum(axis=1)).ravel()
    # the higher-order structures via the sparse powers
    und3 = (und @ und @ und).diagonal()
    triangles = int(und3.sum() // 6)
    fwd3 = (forward @ forward @ forward).diagonal()
    directed_triangles = int(fwd3.sum() // 3)
    two_paths = int(np.sum(deg * (deg - 1) // 2))
    chains = two_paths - 3 * triangles
    outdeg = np.asarray(forward.sum(axis=1)).ravel()
    forks = int(np.sum(outdeg * (outdeg - 1) // 2))
    # the predecessor distributions over the item space (training transitions)
    preds = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 1], pairs[:, 0])), shape=(N, N))
    pred_norm = np.sqrt(np.asarray(preds.multiply(preds).sum(axis=1)).ravel())
    report = {"schema": "genrec.issue336.analysis/1",
              "graph": {"source": "results/stage0_build_parquet_2018/train.parquet",
                        "construction": "behavior_graph metadata definition (consecutive pairs, in order, undirected)",
                        "edges_undirected": int(und.nnz // 2), "triangles": triangles,
                        "directed_triangles": directed_triangles, "open_forks": forks, "chains": chains,
                        "infra_graph_note": "results/research/behavior_graph is the 2023 construction; not mixed"},
              "groups": {}}
    for r2, spec in GROUPS.items():
        sid_path = REPO / "results/stage2_RQ-VAE/_runs" / spec["stage2"] / spec["arm"] / "result/item_sids.json"
        run = REPO / "results/stage3_T5Train" / spec["arm"] / "logs/Amazon_2018_Instruments" / spec["stage3"]
        final = json.loads((run / "test_final.json").read_text())
        rows = sid_rows(sid_path)
        l1, l2 = rows[:, 0], rows[:, 1]
        by_l1 = defaultdict(list)
        for item, code in enumerate(l1):
            by_l1[int(code)].append(item)
        samples = []
        for code, members in by_l1.items():
            if len(members) < 2:
                continue
            take = PAIR_CAP // max(1, len(by_l1))
            idx = RNG.integers(0, len(members), (take, 2))
            for a, b in idx:
                if a != b:
                    samples.append((members[a], members[b]))
            if len(samples) >= PAIR_CAP:
                break
        samples = samples[:PAIR_CAP]
        a_items = np.array([a for a, _ in samples]); b_items = np.array([b for _, b in samples])
        dots = np.asarray(preds[a_items].multiply(preds[b_items]).sum(axis=1)).ravel()
        cos = dots / np.maximum(pred_norm[a_items] * pred_norm[b_items], 1e-12)
        direct = np.asarray(und[a_items, b_items]).ravel() > 0
        same_l2 = l2[a_items] == l2[b_items]
        trace = np.load(run / "decode_trace.npz", allow_pickle=False)
        entry = {"arm": spec["arm"], "stage2": spec["stage2"], "stage3": spec["stage3"],
                 "sid_sha256": sha(sid_path), "recall_reproduced": final["test_recall@10"],
                 "recall_expected": spec["recall"],
                 "l1_distinct": int(len(np.unique(l1))), "l2_distinct": int(len(np.unique(l2))),
                 "pairs_sampled": int(len(samples)),
                 "same_l1_pair_pred_cos": float(np.nanmean(cos)),
                 "same_l1_direct_edge_share": float(direct.mean()),
                 "same_l1_same_l2_share": float(same_l2.mean()),
                 "same_l2_pred_cos": float(np.nanmean(cos[same_l2])) if same_l2.any() else None,
                 "diff_l2_pred_cos": float(np.nanmean(cos[~same_l2])) if (~same_l2).any() else None,
                 "l2_separation_cos_delta": (float(np.nanmean(cos[same_l2]) - np.nanmean(cos[~same_l2]))
                                             if same_l2.any() and (~same_l2).any() else None),
                 "l1_in_beam": float(np.mean(trace["L1_survived"])),
                 "l2_given_l1": float(np.mean(trace["L2_survived"][trace["L1_survived"].astype(bool)])),
                 "full_sid_in_beam": float(np.mean(trace["sid_in_final"])),
                 "trace_identity": {k: json.loads(str(trace["identity_json"])).get(k)
                                    for k in ("r10", "sid_sha256", "rank_mismatches")}}
        files = ledger.get(str(r2), {}).get("files", {})
        entry["five_piece"] = {"sid": files.get("item_sids.json") == entry["sid_sha256"],
                               "trace": files.get("decode_trace.npz") == sha(run / "decode_trace.npz"),
                               "recall_expected_matches": abs(final["test_recall@10"] - spec["recall"]) < 1e-6}
        report["groups"][str(r2)] = entry
        print(r2, spec["arm"], "recall", round(final["test_recall@10"], 6),
              "sameL1cos", round(np.nanmean(cos), 5), "direct", round(float(direct.mean()), 4),
              "sameL2", round(float(same_l2.mean()), 4),
              "l2delta", round(entry["l2_separation_cos_delta"], 4) if entry["l2_separation_cos_delta"] is not None else None,
              flush=True)
    traces = {r2: np.load(REPO / "results/stage3_T5Train" / GROUPS[r2]["arm"] / "logs/Amazon_2018_Instruments" / GROUPS[r2]["stage3"] / "decode_trace.npz", allow_pickle=False)
              for r2 in GROUPS}
    align = {}
    for x, y in ((123, 121), (123, 117), (121, 117)):
        tx, ty = traces[x], traces[y]
        row_x = {int(r): i for i, r in enumerate(tx["global_row"])}
        row_y = {int(r): i for i, r in enumerate(ty["global_row"])}
        both = np.intersect1d(tx["global_row"][tx["L1_survived"].astype(bool)],
                              ty["global_row"][ty["L1_survived"].astype(bool)])
        ix = np.array([row_x[int(r)] for r in both]); iy = np.array([row_y[int(r)] for r in both])
        align[f"{x}-{y}"] = {
            "both_true_l1": int(len(both)),
            "l2_x": float(np.mean(tx["L2_survived"][ix])), "l2_y": float(np.mean(ty["L2_survived"][iy])),
            "full_x": float(np.mean(tx["sid_in_final"][ix])), "full_y": float(np.mean(ty["sid_in_final"][iy])),
            "hit_x": float(np.mean(tx["hit"][ix])), "hit_y": float(np.mean(ty["hit"][iy])),
            "only_x_hit": int(np.sum((tx["hit"][ix] > 0) & (ty["hit"][iy] == 0))),
            "only_y_hit": int(np.sum((ty["hit"][iy] > 0) & (tx["hit"][ix] == 0)))}
        rng = np.random.default_rng(42)
        def boot_diff(xv, yv):
            d = np.asarray(xv, dtype=np.float64) - np.asarray(yv, dtype=np.float64)
            means = np.asarray([float(d[rng.integers(0, len(d), len(d))].mean())
                                for _ in range(2000)])
            return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
        align[f"{x}-{y}"]["l2_delta_ci95"] = boot_diff(tx["L2_survived"][ix], ty["L2_survived"][iy])
        align[f"{x}-{y}"]["full_delta_ci95"] = boot_diff(tx["sid_in_final"][ix], ty["sid_in_final"][iy])
        align[f"{x}-{y}"]["hit_delta_ci95"] = boot_diff(tx["hit"][ix], ty["hit"][iy])
        print("align", x, y, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in align[f"{x}-{y}"].items()})
    report["decode_alignment"] = align
    (OUT / "ANALYSIS_336.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
