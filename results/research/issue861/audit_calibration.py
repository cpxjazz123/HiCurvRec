"""Issue #861: white-box audit of the five frozen curvdiff calibration inputs (no training).

For each motif, quantifies on the frozen calibration (issue572/553/729/600):
  * block-distance correlation (4 blocks) and block_scales vs sigma = q50(b_k) mismatch
  * per-block variance / effective rank / top-1 share (variance collapse)
  * k-NN fidelity (k=10) of three coordinate variants to the motif adjacency:
      coords   = the calibration's standardised 32-d output
      perblock = per-block z-scored raw coordinates (pure calibration statistics)
      raw      = the stored raw 32-d coordinates
and the 10-d/32-d neighbour overlap against the motif graph.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "results/research/issue855"))
import verify_reference as V  # shared motif adjacency + curvdiff primitives

MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]
K = 10
CHUNK = 1024


def block_metrics(raw, valid):
    x = np.asarray(raw, dtype=np.float64)[valid]
    per = []
    for k in range(4):
        b = x[:, k * 8:(k + 1) * 8]
        b = b - b.mean(axis=0)
        cov = (b.T @ b) / max(len(b) - 1, 1)
        lam = np.linalg.eigvalsh(cov)[::-1]
        lam = np.clip(lam, 0.0, None)
        s = lam.sum()
        per.append({
            "variance": float(s / 8.0),
            "effective_rank": float(s * s / max((lam * lam).sum(), 1e-30)),
            "top1_share": float(lam[0] / max(s, 1e-30)),
        })
    return per


def block_corr(blocks):
    c = np.corrcoef(blocks.T)
    return c


def knn_recall(coords, adjacency, valid, k=K):
    x = np.asarray(coords, dtype=np.float32)[valid]
    idx_valid = np.flatnonzero(valid)
    n = len(x)
    true_sets = []
    for i in idx_valid:
        row = adjacency.indices[adjacency.indptr[i]:adjacency.indptr[i + 1]]
        true_sets.append(set(int(j) for j in row))
    total = 0.0
    count = 0
    x2 = (x * x).sum(axis=1)
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        # squared distances chunk
        d2 = x2[start:stop, None] - 2.0 * (x[start:stop] @ x.T) + x2[None, :]
        for r in range(stop - start):
            d2[r, start + r] = np.inf
        nn = np.argpartition(d2, k, axis=1)[:, :k]
        for r in range(stop - start):
            g = idx_valid[start + r]
            true = true_sets[start + r]
            if not true:
                continue
            hits = sum(1 for j in nn[r] if idx_valid[j] in true)
            total += hits / min(k, len(true))
            count += 1
    return total / max(count, 1), count


def run():
    out = {"schema": "genrec.issue861.calibration_audit/1", "k": K, "motifs": {}}
    for motif in MOTIFS:
        spec = V.MOTIFS[motif]
        tree = REPO / "stage2_RQ-VAE" / spec["tree"]
        sys.path.insert(0, str(tree))
        mod = __import__(spec["module"])
        cal = mod.load_calibration()
        a = V.build_motif_adjacency(motif, spec)
        rows, cols, blocks = V.motif_blocks(a, cal)
        sigmas = np.array([np.quantile(blocks[:, k], 0.5) for k in range(4)])
        scales = np.asarray(cal["block_scales"], dtype=np.float64)
        corr = block_corr(blocks)
        raw = np.asarray(cal["raw"], dtype=np.float64)
        zfile = np.load(REPO.joinpath(*mod.CALIBRATION_REL), allow_pickle=False)
        coords = np.asarray(zfile["coords"], dtype=np.float64)
        valid = np.asarray(zfile["valid"], dtype=bool)
        per_block = block_metrics(raw, valid)
        # per-block z-scored raw
        z = raw.copy()
        for k in range(4):
            sl = slice(k * 8, (k + 1) * 8)
            mu = raw[valid, sl].mean(axis=0)
            sd = raw[valid, sl].std(axis=0)
            z[:, sl] = (raw[:, sl] - mu) / np.where(sd > 0, sd, 1.0)
        r_coords, n_nodes = knn_recall(coords, a, valid)
        r_perblock, _ = knn_recall(z, a, valid)
        r_raw, _ = knn_recall(raw, a, valid)
        out["motifs"][motif] = {
            "tree": spec["tree"],
            "edges": int(a.nnz),
            "valid": int(valid.sum()),
            "block_scales": [float(x) for x in scales],
            "sigmas_q50": [float(x) for x in sigmas],
            "sigma_over_scale": [float(sigmas[k] / scales[k]) for k in range(4)],
            "sigma_rel_mismatch": [float(abs(sigmas[k] - scales[k]) / scales[k]) for k in range(4)],
            "block_corr": corr.tolist(),
            "per_block": per_block,
            "knn_recall_coords": r_coords,
            "knn_recall_perblock": r_perblock,
            "knn_recall_raw": r_raw,
            "knn_nodes": n_nodes,
        }
        print(json.dumps({motif: out["motifs"][motif]}, indent=2), flush=True)
    (OUT / "CALIBRATION_AUDIT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
