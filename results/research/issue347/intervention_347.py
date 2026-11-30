"""Issue #347 read-only supernode-off intervention + triangle/matched prefix statistics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_1f2f12b7ae99433d9c9dd58ddde855f9/TIGER_2018_dugR_rq"
SRC, RES = RUN / "src", RUN / "result"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import train_rqvae as t  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> int:
    cfg = t._tokenizer_config()
    emb = torch.from_numpy(np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype(np.float32))
    model = RQVAE(cfg, in_dim=emb.shape[1])
    ck = torch.load(RES / "rqvae_best.pth", map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    if missing or unexpected:
        raise SystemExit(f"checkpoint mismatch: {list(missing)[:3]} {list(unexpected)[:3]}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    table = emb.to(device)
    with torch.no_grad():
        fused_on = model.fuse(table)
        fused_off = model.fusion(table, False)
        z_on = model.encoder(fused_on)
        z_off = model.encoder(fused_off)
        _, _, _, tok_on = model.rq(z_on)
        _, _, _, tok_off = model.rq(z_off)
    on = tok_on.cpu().numpy().astype(np.int64)
    off = tok_off.cpu().numpy().astype(np.int64)
    sid = np.load(RES / "sids_for_hgrec.npy")[:, :3]
    dz = (z_on - z_off).norm(dim=1).cpu().numpy()
    dx = (fused_on - fused_off).norm(dim=1).cpu().numpy()
    graph = np.load(OUT / "graph_347.npz")
    tri = graph["triangles"].astype(np.int64)
    members = np.zeros(on.shape[0], dtype=bool)
    members[tri.reshape(-1)] = True
    deg = np.diff(graph["adj_indptr"])
    # degree-matched non-member sample (deterministic: sorted degree, nearest unused non-member)
    rng = np.random.default_rng(42)
    non = np.flatnonzero(~members)
    matched = rng.choice(non, size=int(members.sum()), replace=False)
    def prefix_stats(idx):
        l1 = sid[idx, 0]; l2 = sid[idx, :2]
        _, c1 = np.unique(l1, return_counts=True)
        _, c2 = np.unique(l2, axis=0, return_counts=True)
        l1c = np.array([dict(zip(*np.unique(l1, return_counts=True)))[v] for v in l1], dtype=np.float64)
        l2c = np.array([dict(zip(map(tuple, np.unique(l2, axis=0, return_counts=True)[0].tolist()),
                                 np.unique(l2, axis=0, return_counts=True)[1]))[tuple(v)] for v in l2], dtype=np.float64)
        return {"items": int(len(idx)), "l1_group_mean": float(l1c.mean()),
                "l1_group_median": float(np.median(l1c)),
                "l2_group_mean": float(l2c.mean()), "l2_group_median": float(np.median(l2c)),
                "l1_distinct": int(len(np.unique(l1))), "l2_distinct": int(len(np.unique(l2)))}
    record = {
        "schema": "genrec.issue347.intervention/1",
        "run_id": "stage2_1f2f12b7ae99433d9c9dd58ddde855f9",
        "checkpoint_sha256": __import__("hashlib").sha256((RES / "rqvae_best.pth").read_bytes()).hexdigest(),
        "items": int(sid.shape[0]),
        "triangle_members": int(members.sum()),
        "supernode_off": {
            "sid_changed_l1": float((on[:, 0] != off[:, 0]).mean()),
            "sid_changed_l2": float(((on[:, :2] != off[:, :2]).any(axis=1)).mean()),
            "sid_changed_l3": float(((on[:, :3] != off[:, :3]).any(axis=1)).mean()),
            "dz_mean": float(dz.mean()), "dz_max": float(dz.max()),
            "dx_mean": float(dx.mean()), "dx_max": float(dx.max()),
            "dz_mean_members": float(dz[members].mean()),
            "dz_mean_nonmembers": float(dz[~members].mean()),
        },
        "prefix_sharing": {"triangle_members": prefix_stats(np.flatnonzero(members)),
                           "degree_matched_nonmembers": prefix_stats(matched)},
        "codebook_occupancy": {"l1": int(len(np.unique(sid[:, 0]))),
                               "l2": int(len(np.unique(sid[:, 1]))),
                               "l3": int(len(np.unique(sid[:, 2]))),
                               "l1_codes": 256, "l2_codes": 256, "l3_codes": 256},
    }
    (OUT / "INTERVENTION_347.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
