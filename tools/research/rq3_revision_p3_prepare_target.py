#!/usr/bin/env python3
"""Prepare the scale-aligned radial hyperbolic RQ-VAE target from D_k05."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TARGET_DIR = REPO / "results/research/rq3_revision/targets"
SOURCE_STATS = TARGET_DIR / "rq3rev_D_k05_stats.json"
SOURCE_TARGET = TARGET_DIR / "rq3rev_D_k05_target.npz"
ALIGNED_TARGET = TARGET_DIR / "rq3rev_D_k05_aligned_rms1_target.npz"
ALIGNED_STATS = TARGET_DIR / "rq3rev_D_k05_aligned_stats.json"
V3_TREE = REPO / "stage2_RQ-VAE/_archive/TIGER_2018_motifgraphsid_v3_rq"
sys.path.insert(0, str(V3_TREE))
import motifgraphsid as M  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    source_stats = json.loads(SOURCE_STATS.read_text(encoding="utf-8"))
    if sha256(SOURCE_TARGET) != source_stats["target_sha256"]:
        raise RuntimeError("source target sha mismatch")
    with np.load(SOURCE_TARGET, allow_pickle=False) as data:
        coords = np.asarray(data["coords"], dtype=np.float32)
        valid = np.asarray(data["valid"], dtype=bool)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
    valid_norms = np.linalg.norm(coords[valid], axis=1)
    rms = float(np.sqrt(np.mean(valid_norms ** 2)))
    aligned = coords.copy()
    aligned[valid] = coords[valid] / rms
    aligned[~valid] = 0.0
    aligned_norms = np.linalg.norm(aligned[valid], axis=1)
    if not np.allclose(
        np.sqrt(np.mean(aligned_norms ** 2)), 1.0, atol=1e-5, rtol=0.0
    ):
        raise RuntimeError("aligned target global RMS is not 1")
    if np.any(aligned_norms <= 1e-8) or np.any(~np.isfinite(aligned_norms)):
        raise RuntimeError("aligned target has invalid norms")
    header = {
        "graph_sha256": M.GRAPH_SHA256,
        "train_sha256": M.TRAIN_SHA256,
        "items_sha256": M.ITEMS_SHA256,
        "embedding_sha256": M.EMBEDDING_SHA256,
        "seed": int(source_stats["header"]["seed"]),
        "coord_dim": int(source_stats["header"]["coord_dim"]),
        "second_order": float(source_stats["header"]["second_order"]),
        "fusion_epochs": int(source_stats["header"]["fusion_epochs"]),
        "fusion_batch_size": int(source_stats["header"]["fusion_batch_size"]),
        "event_count": int(source_stats["header"]["event_count"]),
        "catalog_size": int(source_stats["header"]["catalog_size"]),
    }
    digest = M.compute_target_digest(
        aligned, valid.astype(np.uint8), item_ids, header
    )
    np.savez(
        ALIGNED_TARGET,
        coords=aligned.astype(np.float32),
        valid=valid.astype(np.uint8),
        item_ids=item_ids,
        content_digest=np.array(digest),
        graph_sha256=np.array(M.GRAPH_SHA256),
        train_sha256=np.array(M.TRAIN_SHA256),
        items_sha256=np.array(M.ITEMS_SHA256),
        embedding_sha256=np.array(M.EMBEDDING_SHA256),
        seed=np.array(header["seed"], dtype=np.int64),
        coord_dim=np.array(header["coord_dim"], dtype=np.int64),
        second_order=np.array(header["second_order"], dtype=np.float64),
        fusion_epochs=np.array(header["fusion_epochs"], dtype=np.int64),
        fusion_batch_size=np.array(header["fusion_batch_size"], dtype=np.int64),
        event_count=np.array(header["event_count"], dtype=np.int64),
        catalog_size=np.array(header["catalog_size"], dtype=np.int64),
        curvature=np.array(source_stats["curvature"], dtype=np.float64),
        fuse_normalize=np.array(bool(source_stats["fuse_normalize"])),
        max_norm=np.array(float(source_stats["max_norm"]), dtype=np.float64),
        temperature=np.array(float(source_stats["temperature"]), dtype=np.float64),
        space=np.array(source_stats["space"]),
        scale_rms_before=np.array(rms, dtype=np.float64),
    )
    target_sha = sha256(ALIGNED_TARGET)
    stats = {
        "schema": "genrec.rq3rev.aligned_radial_target/1",
        "source_target": str(SOURCE_TARGET.relative_to(REPO)),
        "source_target_sha256": source_stats["target_sha256"],
        "source_stats": str(SOURCE_STATS.relative_to(REPO)),
        "aligned_target_path": str(ALIGNED_TARGET.relative_to(REPO)),
        "aligned_target_sha256": target_sha,
        "content_digest": digest,
        "header": header,
        "scale_alignment": {
            "method": "divide all valid tangent coordinates by global RMS norm",
            "rms_before": rms,
            "rms_after": float(np.sqrt(np.mean(aligned_norms ** 2))),
            "norm_min_after": float(aligned_norms.min()),
            "norm_max_after": float(aligned_norms.max()),
            "norm_std_after": float(aligned_norms.std()),
            "preserves_relative_radial_norms": True,
        },
        "source_group": source_stats["group"],
        "space": source_stats["space"],
        "fuse_normalize": source_stats["fuse_normalize"],
        "curvature": source_stats["curvature"],
        "max_norm": source_stats["max_norm"],
        "temperature": source_stats["temperature"],
        "dim": source_stats["dim"],
        "fusion": source_stats["fusion"],
        "coordinates": source_stats["coordinates"],
    }
    ALIGNED_STATS.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "aligned_target": str(ALIGNED_TARGET),
        "target_sha256": target_sha,
        "content_digest": digest,
        "rms_before": rms,
        "norm_min_after": float(aligned_norms.min()),
        "norm_max_after": float(aligned_norms.max()),
        "norm_std_after": float(aligned_norms.std()),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
