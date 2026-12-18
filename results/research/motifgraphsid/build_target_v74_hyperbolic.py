#!/usr/bin/env python3
"""Build the frozen MotifGraphSID v74 Hadamard tangent-isometry target from v41."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v74_hyperbolic_rq"
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402

V41_SHA = "4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574"
V41_DIGEST = "e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def topk_indices(coords: np.ndarray, k: int, chunk: int = 256) -> np.ndarray:
    x = coords.astype(np.float32)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    n = x.shape[0]
    idx_out = np.empty((n, k), dtype=np.int64)
    all_arange = np.arange(n)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sim = x[start:end] @ x.T
        rows = np.arange(end - start)
        sim[rows, all_arange[start:end]] = -np.inf
        part = np.argpartition(-sim, kth=k, axis=1)[:, :k]
        row_idx = np.arange(end - start)[:, None]
        vals = sim[row_idx, part]
        order = np.argsort(-vals, axis=1)
        idx_out[start:end] = part[row_idx, order]
    return idx_out


def overlap_fraction(a: np.ndarray, b: np.ndarray, k: int) -> float:
    aa = a[:, :k]
    bb = b[:, :k]
    matches = (aa[:, :, None] == bb[:, None, :]).any(axis=2)
    return float(matches.sum(axis=1).mean() / float(k))


def main() -> None:
    target_path = HERE / "motifgraphsid_target_v74_hyperbolic.npz"
    stats_path = HERE / "motifgraphsid_target_v74_hyperbolic_stats.json"
    v41_path = HERE / "motifgraphsid_target_v41_hyperbolic.npz"
    M.verify_file_sha256(v41_path, V41_SHA, "v41 target")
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
    if digest41 != V41_DIGEST:
        raise ValueError("v41 target content digest mismatch")
    if coords41.shape[1] != M.COORD_DIM:
        raise ValueError("v41 target coordinate dimension mismatch")
    coords_tensor = torch.from_numpy(coords41)
    valid_tensor = torch.from_numpy(valid41)
    with torch.no_grad():
        transformed = M.hadamard_isometry_tangent(coords_tensor, valid=valid_tensor)
    coords = transformed.detach().cpu().numpy().astype(np.float32)
    valid = valid41.copy()
    coords[~valid] = 0.0
    if np.any(~np.isfinite(coords)):
        raise ValueError("non-finite v74 target coordinates")
    if np.any(coords[~valid] != 0.0):
        raise ValueError("invalid v74 target rows must remain zero")
    valid_norms = np.linalg.norm(coords[valid], axis=1)
    if np.any(valid_norms <= 1e-12):
        raise ValueError("valid v74 target rows must be nonzero")
    if not np.allclose(valid_norms, 1.0, atol=1e-5, rtol=0.0):
        raise ValueError("valid v74 target coordinates are not unit norm")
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
    t41v = coords41[valid].astype(np.float64)
    t74v = valid_coords.astype(np.float64)
    t41n = t41v / np.linalg.norm(t41v, axis=1, keepdims=True)
    t74n = t74v / np.linalg.norm(t74v, axis=1, keepdims=True)
    idx41 = topk_indices(t41n, 10)
    idx74 = topk_indices(t74n, 10)
    sample = min(128, int(valid.sum()))
    d41 = M.hyperbolic_distance_tangent_matrix(
        torch.from_numpy(t41n[:sample]), torch.from_numpy(t41n[:sample]), eps=1e-6
    )
    d74 = M.hyperbolic_distance_tangent_matrix(
        torch.from_numpy(t74n[:sample]), torch.from_numpy(t74n[:sample]), eps=1e-6
    )
    q = M.hadamard_isometry_tangent(
        torch.eye(M.COORD_DIM, dtype=torch.float64)
    ).T
    stats = {
        "schema": "genrec.motifgraphsid.v74_hadamard_tangent_isometry_v41_target_stats/1",
        "method": "fixed normalized 32x32 Hadamard orthogonal tangent isometry Q=H_32/sqrt(32), H_32=H_2^{tensor5}; row-wise Q t on valid rows, invalid rows zero",
        "target_path": str(target_path.relative_to(REPO)),
        "target_sha256": target_sha,
        "content_digest": digest,
        "inputs": {
            "v41_path": str(v41_path.relative_to(REPO)),
            "v41_sha256": V41_SHA,
            "v41_content_digest": V41_DIGEST,
        },
        "valid_count": int(valid.sum()),
        "items": int(len(valid)),
        "coverage": float(valid.mean()),
        "target_space": header["target_space"],
        "curvature": header["curvature"],
        "transform": {
            "matrix": "Q=H_32/sqrt(32), H_32=H_2^{tensor5}, H_2=[[1,1],[1,-1]]",
            "dim": int(M.COORD_DIM),
            "trainable_parameters": 0,
            "orthogonality_max_abs_error": float(
                max((q @ q.T - torch.eye(M.COORD_DIM, dtype=torch.float64)).abs().max().item(),
                    (q.T @ q - torch.eye(M.COORD_DIM, dtype=torch.float64)).abs().max().item())
            ),
            "entry_abs": float(q.abs().mean().item()),
            "deterministic_no_grad": True,
        },
        "orientation_vs_v41": {
            "itemwise_cosine_mean": float(np.mean(np.sum(t74n * t41n, axis=1))),
            "is_identity": bool(np.allclose(t74n, t41n, atol=1e-7, rtol=0.0)),
            "top10_neighbor_overlap": overlap_fraction(idx74, idx41, 10),
            "top10_neighbor_overlap_note": "exact neighbor sets preserved up to float roundoff",
        },
        "hyperbolic_distance_check": {
            "sample_pairs_from_first_valid_rows": int(sample),
            "max_abs_error": float((d74 - d41).abs().max().item()),
            "eps": 1e-6,
        },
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
