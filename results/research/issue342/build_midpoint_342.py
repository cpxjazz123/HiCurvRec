"""Issue #342: freeze the quadruple midpoint data (graph targets, scales, permutation, held-out).

Reads only the frozen 2018 training graph asset and the frozen baseline encoder; writes
``midpoint_342.npz`` (shared) plus the per-arm target files and ``MIDPOINT_342.json``.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

N_ITEMS = 9922
K_PAIRS = 4
SEED = 42
SEED_HELDOUT = 1043
NORM_CLIP = 5.0
BASELINE_TREE = REPO / "stage2_RQ-VAE/baseline/TIGER_2018_beh_rq"
BASELINE_CKPT = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/rqvae_best.pth"
EMB = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_quadruples(rng, und, deg, labels, comp_size, k_pairs: int):
    n = und.shape[0]
    quads = []
    adj = und.tocsr()
    comp_nodes = {int(c): np.flatnonzero(labels == c) for c in np.unique(labels)}
    for m in range(n):
        if deg[m] < 2:
            continue
        neigh = adj.indices[adj.indptr[m]:adj.indptr[m + 1]]
        if len(neigh) < 2:
            continue
        for _ in range(k_pairs):
            pair = rng.choice(len(neigh), size=2, replace=False)
            b, c = int(neigh[pair[0]]), int(neigh[pair[1]])
            same = comp_nodes[int(labels[m])]
            if len(same) < 2:
                continue
            a = int(rng.choice(same))
            while a in (m, b, c):
                a = int(rng.choice(same))
            quads.append((a, m, b, c))
    return np.asarray(quads, dtype=np.int64)


def distances(und, sources: np.ndarray) -> np.ndarray:
    """Unweighted hop distances from the unique sources, chunked."""
    uniq = np.unique(sources)
    index = {int(v): i for i, v in enumerate(uniq)}
    out = np.full((len(uniq), und.shape[0]), np.inf, dtype=np.float32)
    chunk = 1024
    for start in range(0, len(uniq), chunk):
        block = uniq[start:start + chunk]
        d = shortest_path(und, unweighted=True, directed=False, indices=block)
        out[start:start + chunk] = d.astype(np.float32)
    return out, index


def delta_values(quads: np.ndarray, dist: np.ndarray, index: dict) -> tuple[np.ndarray, dict]:
    a, m, b, c = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
    ia = np.array([index[int(v)] for v in a])
    ib = np.array([index[int(v)] for v in b])
    im = np.array([index[int(v)] for v in m])
    ic = np.array([index[int(v)] for v in c])
    n = np.arange(len(quads))
    d_am = dist[ia, m]; d_bc = dist[ib, c]; d_ab = dist[ia, b]; d_ac = dist[ia, c]
    d_bm = dist[ib, m]; d_mc = dist[im, c]
    delta = d_am ** 2 + d_bc ** 2 / 4.0 - (d_ab ** 2 + d_ac ** 2) / 2.0
    finite = np.isfinite(delta) & np.isfinite(d_bm) & np.isfinite(d_mc)
    stats = {
        "rows": int(len(quads)), "finite": int(finite.sum()),
        "dropped_unreachable": int((~finite).sum()),
        "is_mid_M_BC": int((finite & (d_bm + d_mc == d_bc) & (d_bm == d_mc)).sum()),
        "is_mid_A_BC": 0,
    }
    return delta, finite, {"d_am": d_am, "d_bc": d_bc, "d_ab": d_ab, "d_ac": d_ac,
                           "d_bm": d_bm, "d_mc": d_mc}


def main() -> int:
    rng = np.random.default_rng(SEED)
    graph = load_graph()
    und = graph.undirected.tocsr()
    deg = np.diff(und.indptr)
    n_comp, labels = connected_components(und, directed=False)
    comp_size = np.bincount(labels)
    print("graph", und.shape, "edges", und.nnz // 2, "components", n_comp)
    # the item frequency: the training interaction counts (the co-occurrence strength proxy)
    import pyarrow.parquet as pq
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    freq = np.zeros(N_ITEMS, dtype=np.int64)
    for r in train:
        if r["seen_history"]:
            freq[int(r["seen_history"][-1])] += 1
        if r["target"] is not None:
            freq[int(r["target"])] += 1

    quads = build_quadruples(rng, und, deg, labels, comp_size, K_PAIRS)
    print("training quadruples", len(quads))
    rng_h = np.random.default_rng(SEED_HELDOUT)
    q_h = build_quadruples(rng_h, und, deg, labels, comp_size, 2)
    present = set(map(tuple, quads.tolist()))
    q_h = np.array([q for q in q_h.tolist() if tuple(q) not in present], dtype=np.int64)
    sources = np.concatenate([quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3],
                              q_h[:, 0], q_h[:, 1], q_h[:, 2], q_h[:, 3]])
    dist, index = distances(und, sources)
    delta, finite, ds = delta_values(quads, dist, index)
    stats_early = ds.pop("_stats", None)
    quads = quads[finite]; delta = delta[finite]
    ds = {k: v[finite] for k, v in ds.items()}
    # the reference-point midpoint record: A as a geodesic midpoint of (B,C)
    ia = np.array([index[int(v)] for v in quads[:, 0]])
    is_mid_a = (np.array([dist[ia[i], int(quads[i, 2])] for i in range(len(quads))]) +
                np.array([dist[ia[i], int(quads[i, 3])] for i in range(len(quads))])) == ds["d_bc"]
    is_mid_a &= (np.array([dist[ia[i], int(quads[i, 2])] for i in range(len(quads))]) ==
                 np.array([dist[ia[i], int(quads[i, 3])] for i in range(len(quads))]))
    stats = {"rows_after_drop": int(len(quads)),
             "is_mid_M_BC": int((ds["d_bm"] + ds["d_mc"] == ds["d_bc"]).sum()),
             "is_mid_M_BC_equal": int(((ds["d_bm"] + ds["d_mc"] == ds["d_bc"]) & (ds["d_bm"] == ds["d_mc"])).sum()),
             "is_mid_A_BC": int(is_mid_a.sum()),
             "delta_graph_mean": float(delta.mean()), "delta_graph_std": float(delta.std()),
             "delta_graph_min": float(delta.min()), "delta_graph_max": float(delta.max())}
    # the baseline encoder's delta on the same quadruples (the frozen delta_enc scale)
    sys.path.insert(0, str(BASELINE_TREE))
    import torch
    from model import RQVAE
    embeddings = np.load(EMB).astype("float32")
    cfg = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3,
                          codebook_size=(256, 256, 256), codebook_dim=32, dropout=0.0,
                          beta=0.25, vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                          sk_epsilon=0.003, sk_iters=50)
    model = RQVAE(cfg, in_dim=embeddings.shape[1])
    state = torch.load(BASELINE_CKPT, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("state missing", missing, "unexpected", unexpected)
    model.eval()
    with torch.no_grad():
        lat = model.encoder(torch.from_numpy(embeddings)).numpy()
    def enc_delta(q):
        a, m, b, c = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        def sq2(x, y):
            return ((lat[x] - lat[y]) ** 2).sum(axis=1)
        return sq2(a, m) + sq2(b, c) / 4.0 - (sq2(a, b) + sq2(a, c)) / 2.0
    delta_enc = enc_delta(quads)
    mu_g, sd_g = float(delta.mean()), max(float(delta.std()), 1e-12)
    mu_e, sd_e = float(delta_enc.mean()), max(float(delta_enc.std()), 1e-12)
    z_g = np.clip((delta - mu_g) / sd_g, -NORM_CLIP, NORM_CLIP).astype(np.float32)
    # the layer key for the permutation: the degree and frequency quartiles, the closed triangle,
    # and the A-M adjacency (the co-occurrence strength is the deduplicated graph / the frequency)
    def qbucket(values, q=4):
        edges = np.quantile(values, np.linspace(0, 1, q + 1)[1:-1])
        return np.searchsorted(edges, values, side="right")
    dm = deg[quads[:, 1]]; da = deg[quads[:, 0]]
    fm = freq[quads[:, 1]]; fa = freq[quads[:, 0]]
    tri = np.array([und[int(quads[i, 2]), int(quads[i, 3])] > 0 for i in range(len(quads))])
    adj_am = np.array([und[int(quads[i, 0]), int(quads[i, 1])] > 0 for i in range(len(quads))])
    layer = (qbucket(dm) * 4 + qbucket(da)) * 4 + qbucket(fm)
    layer = ((layer * 4 + qbucket(fa)) * 2 + tri.astype(np.int64)) * 2 + adj_am.astype(np.int64)
    perm = np.arange(len(z_g))
    perm_rng = np.random.default_rng(SEED)
    n_layers = int(layer.max()) + 1
    fixed = 0
    moved = []
    for l in range(n_layers):
        idx = np.flatnonzero(layer == l)
        if len(idx) < 2:
            continue
        order = idx[perm_rng.permutation(len(idx))]
        perm[idx] = order
        fixed += int((order == idx).sum())
        moved.append(np.abs(z_g[order] - z_g[idx]).mean())
    z_perm = z_g[perm].astype(np.float32)
    # the held-out quadruples (built before the distances, from a different rng stream)
    dh, fh, dsh = delta_values(q_h, dist, index)
    q_h = q_h[fh]; dh = dh[fh]
    dsh = {k: v[fh] for k, v in dsh.items()}
    de_h = enc_delta(q_h)
    stats.update({
        "heldout_rows": int(len(q_h)), "heldout_overlap_with_train": int(
            len(set(map(tuple, q_h.tolist())) & present)),
        "layers": int(n_layers), "perm_fixed_points": int(fixed),
        "perm_mean_abs_target_change": float(np.mean(moved)) if moved else 0.0,
        "perm_layers_permuted": int(len(moved)),
        "mu_g": mu_g, "sd_g": sd_g, "mu_e": mu_e, "sd_e": sd_e,
        "z_g_mean": float(z_g.mean()), "z_g_std": float(z_g.std()),
        "z_perm_mean": float(z_perm.mean()), "z_perm_std": float(z_perm.std()),
        "graph_sha256": sha(REPO / "assets/behavior_graph_2018/undirected.npz"),
        "baseline_ckpt_sha256": sha(BASELINE_CKPT),
    })
    np.savez_compressed(OUT / "midpoint_342.npz",
                        quad=quads.astype(np.int32), delta_graph=delta.astype(np.float32),
                        delta_enc_ref=delta_enc.astype(np.float32), mu_sd=np.array(
                            [mu_g, sd_g, mu_e, sd_e], dtype=np.float64),
                        layer=layer.astype(np.int64), z_g=z_g, z_perm=z_perm,
                        heldout_quad=q_h.astype(np.int32),
                        heldout_delta_graph=dh.astype(np.float32),
                        heldout_delta_enc_ref=de_h.astype(np.float32),
                        deg=deg.astype(np.int64), freq=freq.astype(np.int64),
                        is_mid_m=(ds["d_bm"] + ds["d_mc"] == ds["d_bc"]).astype(np.int8),
                        is_mid_a=is_mid_a.astype(np.int8))
    np.save(OUT / "target_TIGER_2018_midpoint_rq.npy", z_g)
    np.save(OUT / "target_TIGER_2018_midpointP_rq.npy", z_perm)
    (OUT / "MIDPOINT_342.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
