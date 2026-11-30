"""Issue #350 activation probe: neighbour reconstruction, zero-degree coverage and neighbourhood SID sharing."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_2a55fdc1ad8b4f4eb0382366d9e07de6/TIGER_2018_nbrvec_rq"
sys.path.insert(0, str(RUN / "src"))
import train_rqvae as t  # noqa: E402
from model import RQVAE  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    matrix = np.load(OUT / "nbr_matrix.npy").astype(np.float32)
    cfg = t._tokenizer_config()
    model = RQVAE(cfg, in_dim=matrix.shape[1])
    ck = torch.load(RUN / "result/rqvae_best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    m = torch.from_numpy(matrix).to(device)
    with torch.no_grad():
        reconstructed, _, _, tokens = model(m)
    logits = reconstructed
    sid = np.load(RUN / "result/sids_for_hgrec.npy")[:, :3]
    deg = matrix.sum(1).astype(np.int64)
    rng = np.random.default_rng(42)
    train_ids = np.unique(__import__("pandas").read_parquet(
        REPO / "results/stage0_build_parquet_2018/train.parquet", columns=["target"])["target"].to_numpy())
    held = np.setdiff1d(np.arange(len(matrix)), train_ids)
    def evaluate_rows(rows):
        rows = rows[deg[rows] > 0]
        if len(rows) == 0:
            return {"rows": 0}
        top = torch.topk(logits[rows], k=int(deg[rows].max()), dim=1).indices.cpu().numpy()
        hits = []
        for i, r in enumerate(rows):
            d = int(deg[r])
            true = np.flatnonzero(matrix[r] > 0)
            pred = set(top[i, :d].tolist())
            hits.append(len(pred & set(true.tolist())) / d)
        return {"rows": int(len(rows)), "neighbour_recall_at_deg": float(np.mean(hits))}
    # neighbourhood SID sharing: direct edges vs random non-edge pairs
    und_rows, und_cols = [], []
    for i in range(len(matrix)):
        nz = np.flatnonzero(matrix[i])
        und_rows.extend([i] * len(nz)); und_cols.extend(nz.tolist())
    und_rows = np.array(und_rows); und_cols = np.array(und_cols)
    pick = rng.choice(len(und_rows), size=20000, replace=False)
    a, b = und_rows[pick], und_cols[pick]
    ra, rb = rng.integers(0, len(matrix), size=20000), rng.integers(0, len(matrix), size=20000)
    mask = ra != rb
    ra, rb = ra[mask], rb[mask]
    record = {
        "schema": "genrec.issue350.activation/1",
        "run_id": "stage2_2a55fdc1ad8b4f4eb0382366d9e07de6",
        "checkpoint_sha256": sha(RUN / "result/rqvae_best.pth"),
        "sid_sha256": sha(RUN / "result/item_sids.json"),
        "input": {"items": int(matrix.shape[0]), "dim": int(matrix.shape[1]),
                  "edges": int(matrix.sum()), "zero_degree_items": int((deg == 0).sum()),
                  "held_out_items_not_in_train_targets": int(len(held))},
        "reconstruction": {"all_items": evaluate_rows(np.arange(len(matrix))),
                           "held_out": evaluate_rows(held)},
        "sid_sharing": {
            "edge_pairs": int(len(a)),
            "edge_same_l1": float((sid[a, 0] == sid[b, 0]).mean()),
            "edge_same_l1l2": float(((sid[a, :2] == sid[b, :2]).all(axis=1)).mean()),
            "random_pairs": int(len(ra)),
            "random_same_l1": float((sid[ra, 0] == sid[rb, 0]).mean()),
            "random_same_l1l2": float(((sid[ra, :2] == sid[rb, :2]).all(axis=1)).mean()),
        },
        "collision": float(1 - len(np.unique(sid, axis=0)) / len(sid)),
    }
    (OUT / "ACTIVATION_350.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
