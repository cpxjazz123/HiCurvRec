"""Build the frozen issue #522 motif Forman-Ricci curvature target."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphm3_hiercurv_rq"
sys.path.insert(0, str(TREE))


def main() -> None:
    import graphcoord as GC
    import graphm3 as GM3
    import ricci

    adjacency = GC.load_adjacency()
    skeleton = (GM3.triangle_adjacency(adjacency) > 0).astype(np.float64)
    target = GC.GraphTarget(ROOT / "results/research/issue488/motif_tri_coords.npz")
    payload = ricci.build_arrays(skeleton, target.item_ids, target.valid,
                                 GC.GRAPH_SHA256, GC.TARGET_SHA256)
    path = ROOT.joinpath(*ricci.RICCI_REL)
    ricci.save_target(path, payload)
    kappa = np.asarray(payload["kappa_target"], dtype=np.float64)
    valid = np.asarray(payload["valid"], dtype=bool)
    values = kappa[valid]
    stats = {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "content_digest": str(payload["content_digest"].item()),
        "schema": ricci.RICCI_SCHEMA,
        "nodes": int(kappa.size),
        "valid": int(valid.sum()),
        "masked": int((~valid).sum()),
        "positive_share": float((values > 0).mean()),
        "negative_share": float((values < 0).mean()),
        "zero_share": float((values == 0).mean()),
        "min": float(values.min()), "q25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)), "q75": float(np.quantile(values, 0.75)),
        "max": float(values.max()),
        "raw_min": float(np.asarray(payload["kappa_raw"])[valid].min()),
        "raw_max": float(np.asarray(payload["kappa_raw"])[valid].max()),
        "graph_sha256": GC.GRAPH_SHA256,
        "motif_sha256": GC.TARGET_SHA256,
    }
    out = ROOT / "results/research/issue522/ricci_stats.json"
    out.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
