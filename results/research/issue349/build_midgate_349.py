"""Issue #349: midpoint quadruples constructed only on high-common-neighbour anchors (M->B, CN>100).

Everything else follows the frozen #342 rule: same (A,M,B,C) structure, same delta target, same
normalisation, same layer/permutation control and the same held-out stream. Constants (anchor rule
M->B, CN limit 100, K=60 quads per anchor, seeds 42/1043, clip 5.0) are frozen here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse.csgraph import connected_components, shortest_path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

N_ITEMS = 9922
CN_LIMIT = 100
ANCHOR = "M->B"
K_PER_ANCHOR = 60
SEED = 42
SEED_HELDOUT = 1043
NORM_CLIP = 5.0
BASELINE_TREE = REPO / "stage2_RQ-VAE/baseline/TIGER_2018_beh_rq"
BASELINE_CKPT = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/rqvae_best.pth"
EMB = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
ARM = "TIGER_2018_midgate_rq"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def qualifying_anchors(und):
    """Directed M->B edges with undirected common-neighbour count strictly above the limit."""
    fwd_sets = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(und.shape[0])]
    anchors = []
    for m in range(und.shape[0]):
        for b in sorted(fwd_sets[m]):
            if len(fwd_sets[m] & fwd_sets[b]) > CN_LIMIT:
                anchors.append((m, b))
    return anchors


def build(rng, und, labels, anchors, k_per_anchor):
    adj = und.tocsr()
    comp_nodes = {int(c): np.flatnonzero(labels == c) for c in np.unique(labels)}
    quads = []
    for m, b in anchors:
        neigh = adj.indices[adj.indptr[m]:adj.indptr[m + 1]].tolist()
        cand_c = [c for c in neigh if c != b]
        if not cand_c:
            continue
        same = comp_nodes[int(labels[m])]
        for _ in range(k_per_anchor):
            c = int(cand_c[rng.integers(0, len(cand_c))])
            a = int(rng.choice(same))
            guard = 0
            while a in (m, b, c):
                a = int(rng.choice(same))
                guard += 1
                if guard > 1000:
                    break
            if a in (m, b, c):
                continue
            quads.append((a, m, b, c))
    return np.asarray(quads, dtype=np.int64)


def distances(und, sources):
    uniq = np.unique(sources)
    index = {int(v): i for i, v in enumerate(uniq)}
    out = np.full((len(uniq), und.shape[0]), np.inf, dtype=np.float32)
    chunk = 1024
    for start in range(0, len(uniq), chunk):
        block = uniq[start:start + chunk]
        d = shortest_path(und, unweighted=True, directed=False, indices=block)
        out[start:start + chunk] = d.astype(np.float32)
    return out, index


def delta_values(quads, dist, index):
    a, m, b, c = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
    ia = np.array([index[int(v)] for v in a])
    ib = np.array([index[int(v)] for v in b])
    im = np.array([index[int(v)] for v in m])
    ic = np.array([index[int(v)] for v in c])
    d_am = dist[ia, m]; d_bc = dist[ib, c]; d_ab = dist[ia, b]; d_ac = dist[ia, c]
    d_bm = dist[ib, m]; d_mc = dist[im, c]
    delta = d_am ** 2 + d_bc ** 2 / 4.0 - (d_ab ** 2 + d_ac ** 2) / 2.0
    finite = np.isfinite(delta) & np.isfinite(d_bm) & np.isfinite(d_mc)
    return delta, finite, {"d_bm": d_bm, "d_mc": d_mc, "d_bc": d_bc}


def main() -> int:
    rng = np.random.default_rng(SEED)
    graph = load_graph()
    und = graph.undirected.tocsr()
    deg = np.diff(und.indptr)
    _, labels = connected_components(und, directed=False)
    anchors = qualifying_anchors(und)
    print("qualifying anchors", len(anchors))
    quads = build(rng, und, labels, anchors, K_PER_ANCHOR)
    print("candidate quads", len(quads))
    rng_h = np.random.default_rng(SEED_HELDOUT)
    q_h = build(rng_h, und, labels, anchors, 2)
    present = set(map(tuple, quads.tolist()))
    q_h = np.array([q for q in q_h.tolist() if tuple(q) not in present], dtype=np.int64)
    sources = np.concatenate([quads.reshape(-1), q_h.reshape(-1)])
    dist, index = distances(und, sources)
    delta, finite, ds = delta_values(quads, dist, index)
    quads, delta = quads[finite], delta[finite]
    ds = {k: v[finite] for k, v in ds.items()}
    import torch
    sys.path.insert(0, str(BASELINE_TREE))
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
    model.load_state_dict(state, strict=False)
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
    # the permutation control buckets exactly as #342
    def qbucket(values, q=4):
        edges = np.quantile(values, np.linspace(0, 1, q + 1)[1:-1])
        return np.searchsorted(edges, values, side="right")
    import pyarrow.parquet as pq
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    freq = np.zeros(N_ITEMS, dtype=np.int64)
    for r in train:
        if r["seen_history"]:
            freq[int(r["seen_history"][-1])] += 1
        if r["target"] is not None:
            freq[int(r["target"])] += 1
    dm = deg[quads[:, 1]]; da = deg[quads[:, 0]]
    fm = freq[quads[:, 1]]; fa = freq[quads[:, 0]]
    tri = np.array([und[int(quads[i, 2]), int(quads[i, 3])] > 0 for i in range(len(quads))])
    adj_am = np.array([und[int(quads[i, 0]), int(quads[i, 1])] > 0 for i in range(len(quads))])
    layer = (qbucket(dm) * 4 + qbucket(da)) * 4 + qbucket(fm)
    layer = ((layer * 4 + qbucket(fa)) * 2 + tri.astype(np.int64)) * 2 + adj_am.astype(np.int64)
    perm = np.arange(len(z_g))
    perm_rng = np.random.default_rng(SEED)
    for l in range(int(layer.max()) + 1):
        idx = np.flatnonzero(layer == l)
        if len(idx) >= 2:
            perm[idx] = idx[perm_rng.permutation(len(idx))]
    z_perm = z_g[perm].astype(np.float32)
    dh, fh, _ = delta_values(q_h, dist, index)
    q_h, dh = q_h[fh], dh[fh]
    de_h = enc_delta(q_h)
    cn_kept = np.array([len(set(und.indices[und.indptr[m]:und.indptr[m + 1]].tolist()) &
                          set(und.indices[und.indptr[b]:und.indptr[b + 1]].tolist()))
                        for m, b in zip(quads[:, 1].tolist(), quads[:, 2].tolist())], dtype=np.int64)
    np.savez_compressed(
        OUT / "midgate_349.npz",
        quad=quads.astype(np.int32), cn=cn_kept, delta_graph=delta.astype(np.float32),
        delta_enc_ref=delta_enc.astype(np.float32), layer=layer.astype(np.int64),
        z_g=z_g, z_perm=z_perm, mu_sd=np.array([mu_g, sd_g, mu_e, sd_e]),
        heldout_quad=q_h.astype(np.int32), heldout_delta_graph=dh.astype(np.float32),
        heldout_delta_enc_ref=de_h.astype(np.float32), deg=deg.astype(np.int64),
        freq=freq, cn_limit=np.int64(CN_LIMIT), anchor=np.array([ANCHOR]),
    )
    np.save(OUT / ("target_%s.npy" % ARM), z_g)
    summary = {"schema": "genrec.issue349.midgate/1", "anchor": ANCHOR, "cn_limit": CN_LIMIT,
               "k_per_anchor": K_PER_ANCHOR, "anchors": len(anchors), "quads": int(len(quads)),
               "heldout": int(len(q_h)), "cn_min": int(cn_kept.min()), "cn_max": int(cn_kept.max()),
               "cn_median": float(np.median(cn_kept)),
               "delta_graph_mean": mu_g, "delta_graph_std": sd_g, "delta_enc_mean": mu_e,
               "delta_enc_std": sd_e, "z_g_mean": float(z_g.mean()), "z_g_std": float(z_g.std()),
               "graph_sha256": sha(REPO / "assets/behavior_graph_2018/undirected.npz"),
               "baseline_ckpt_sha256": sha(BASELINE_CKPT),
               "quads_sha256": sha(OUT / "midgate_349.npz")}
    (OUT / "MIDGATE_BUILD.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
