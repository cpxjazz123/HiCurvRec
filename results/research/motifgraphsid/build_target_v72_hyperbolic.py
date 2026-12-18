#!/usr/bin/env python3
"""Build the frozen MotifGraphSID v72 Lorentz geodesic-midpoint target of v38 x v41."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v72_hyperbolic_rq"
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402

V38_SHA = "65e60300480bfd1f50cc7cae00c14ad6ad3e0559050c1f4b7d4c7fb3ab8f251e"
V41_SHA = "4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574"
V38_DIGEST = "d92750530021d535257264e36f95b7e9a63e5f7cc576f6b7abd9268e69ea87f2"
V41_DIGEST = "e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    target_path = HERE / "motifgraphsid_target_v72_hyperbolic.npz"
    stats_path = HERE / "motifgraphsid_target_v72_hyperbolic_stats.json"
    v38_path = HERE / "motifgraphsid_target_v38_hyperbolic.npz"
    v41_path = HERE / "motifgraphsid_target_v41_hyperbolic.npz"
    M.verify_file_sha256(v38_path, V38_SHA, "v38 target")
    M.verify_file_sha256(v41_path, V41_SHA, "v41 target")
    with np.load(v38_path, allow_pickle=False) as d38:
        coords38 = np.asarray(d38["coords"], dtype=np.float32)
        valid38 = np.asarray(d38["valid"], dtype=np.uint8).astype(bool)
        item_ids38 = np.asarray(d38["item_ids"], dtype=np.int64)
        digest38 = str(d38["content_digest"].item())
    with np.load(v41_path, allow_pickle=False) as d41:
        coords41 = np.asarray(d41["coords"], dtype=np.float32)
        valid41 = np.asarray(d41["valid"], dtype=np.uint8).astype(bool)
        item_ids41 = np.asarray(d41["item_ids"], dtype=np.int64)
        digest41 = str(d41["content_digest"].item())
        scalar_fields = {
            name: d41[name].copy()
            for name in d41.files
            if name not in ("coords", "valid", "item_ids", "content_digest")
        }
    if digest38 != V38_DIGEST or digest41 != V41_DIGEST:
        raise ValueError("input target content digest mismatch")
    if not np.array_equal(valid38, valid41):
        raise ValueError("v38/v41 target valid masks must match")
    if not np.array_equal(item_ids38, item_ids41):
        raise ValueError("v38/v41 target item ids must match")
    if coords38.shape != coords41.shape or coords38.shape[1] != M.COORD_DIM:
        raise ValueError("input target coordinate shapes mismatch")
    left = torch.from_numpy(coords38)
    right = torch.from_numpy(coords41)
    with torch.no_grad():
        midpoint = M.lorentz_geodesic_midpoint_tangent(left, right, eps=1e-6)
    coords = midpoint.detach().cpu().numpy().astype(np.float32)
    valid = valid41.copy()
    coords[~valid] = 0.0
    if np.any(~np.isfinite(coords)):
        raise ValueError("non-finite midpoint target coordinates")
    valid_norms = np.linalg.norm(coords[valid], axis=1)
    if np.any(valid_norms <= 1e-12):
        raise ValueError("valid midpoint target rows must be nonzero")
    if not np.allclose(valid_norms, 1.0, atol=1e-5, rtol=0.0):
        raise ValueError("valid midpoint target coordinates are not unit norm")
    header = {
        "graph_sha256": str(scalar_fields["graph_sha256"].item()),
        "train_sha256": str(scalar_fields["train_sha256"].item()),
        "items_sha256": str(scalar_fields["items_sha256"].item()),
        "embedding_sha256": str(scalar_fields["embedding_sha256"].item()),
        "seed": int(scalar_fields["seed"].item()),
        "coord_dim": int(scalar_fields["coord_dim"].item()),
        "second_order": float(scalar_fields["second_order"].item()),
        "fusion_epochs": int(scalar_fields["fusion_epochs"].item()),
        "fusion_batch_size": int(scalar_fields["fusion_batch_size"].item()),
        "event_count": int(scalar_fields["event_count"].item()),
        "catalog_size": int(scalar_fields["catalog_size"].item()),
        "target_space": str(scalar_fields["target_space"].item()),
        "curvature": float(scalar_fields["curvature"].item()),
        "base_target_sha256": str(scalar_fields["base_target_sha256"].item()),
        "base_target_digest": str(scalar_fields["base_target_digest"].item()),
    }
    digest = M.compute_target_digest(coords, valid.astype(np.uint8), item_ids41, header)
    payload = {k: v for k, v in scalar_fields.items()}
    payload.update({
        "coords": coords,
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids41,
        "content_digest": np.array(digest),
    })
    np.savez(target_path, **payload)
    target_sha = sha256(target_path)
    valid_coords = coords[valid]
    cov = np.cov(valid_coords, rowvar=False, bias=True)
    eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    eff_rank = float((eig.sum() ** 2) / max((eig ** 2).sum(), 1e-30))
    t38v = coords38[valid].astype(np.float64)
    t41v = coords41[valid].astype(np.float64)
    midv = valid_coords.astype(np.float64)
    t38n = t38v / np.linalg.norm(t38v, axis=1, keepdims=True)
    t41n = t41v / np.linalg.norm(t41v, axis=1, keepdims=True)
    midn = midv / np.linalg.norm(midv, axis=1, keepdims=True)
    stats = {
        "schema": "genrec.motifgraphsid.v72_lorentz_geodesic_midpoint_v38_v41_target_stats/1",
        "method": "equal-weight c=1 Lorentz hyperboloid geodesic midpoint: exp0, Minkowski-normalized sum, log0, unit tangent projection",
        "target_path": str(target_path.relative_to(REPO)),
        "target_sha256": target_sha,
        "content_digest": digest,
        "inputs": {
            "v38_path": str(v38_path.relative_to(REPO)),
            "v38_sha256": V38_SHA,
            "v38_content_digest": V38_DIGEST,
            "v41_path": str(v41_path.relative_to(REPO)),
            "v41_sha256": V41_SHA,
            "v41_content_digest": V41_DIGEST,
        },
        "valid_count": int(valid.sum()),
        "items": int(len(valid)),
        "target_space": header["target_space"],
        "curvature": header["curvature"],
        "weights": {"v38": 0.5, "v41": 0.5},
        "input_cos_mean": float(np.mean(np.sum(t38n * t41n, axis=1))),
        "midpoint_to_v38_cos_mean": float(np.mean(np.sum(midn * t38n, axis=1))),
        "midpoint_to_v41_cos_mean": float(np.mean(np.sum(midn * t41n, axis=1))),
        "coordinates": {
            "norm_mean": float(np.linalg.norm(valid_coords, axis=1).mean()),
            "norm_min": float(np.linalg.norm(valid_coords, axis=1).min()),
            "norm_max": float(np.linalg.norm(valid_coords, axis=1).max()),
            "mean_pairwise_cos": float(
                np.linalg.norm(valid_coords.mean(axis=0)) ** 2
                / max(np.mean(np.linalg.norm(valid_coords, axis=1) ** 2), 1e-30)
            ),
            "effective_rank": eff_rank,
            "top1_variance_fraction": float(eig[0] / max(eig.sum(), 1e-30)),
        },
    }
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
