"""Build the two issue #576 deflated Ricci targets (no training)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tools/research/stage2/contract.py").is_file())


def build(name: str, tree: str, module: str) -> dict:
    sys.path.insert(0, str(ROOT / tree))
    mod = __import__(module)
    graph_path = ROOT.joinpath(*mod.GC.GRAPH_REL) if hasattr(mod, "GC") else ROOT.joinpath(*mod.GRAPH_REL)
    import graphcoord as GC
    graph_path = ROOT.joinpath(*GC.GRAPH_REL)
    items_path = ROOT.joinpath(*GC.ITEMS_REL)
    graph = GC.load_adjacency(graph_path)
    item_ids = np.asarray(np.load(items_path, allow_pickle=False), dtype=np.int64)
    calibration = mod.load_calibration()
    arrays, identity = mod.build_target(graph, item_ids, calibration=calibration)
    target_path, identity_path = mod.save_target(arrays, identity)
    print(json.dumps({
        "name": name, "target": str(target_path), "identity": str(identity_path),
        "sha256": mod._sha256(target_path), "valid": int(np.asarray(arrays["valid"]).sum()),
        "curvatures": identity["curvatures"], "beta_minus": identity["beta_minus"],
        "beta_plus": identity["beta_plus"], "deflation": identity["deflation"],
    }, indent=2))
    return {"name": name, "target": str(target_path), "sha256": mod._sha256(target_path)}


def main() -> None:
    out = {
        "wedge": build("wedge", "stage2_RQ-VAE/TIGER_2018_graphwedge_deflatedricci_rq", "riccikernel"),
        "m3": build("m3", "stage2_RQ-VAE/TIGER_2018_graphm3_deflatedricci_rq", "riccikernel_m3"),
    }
    (ROOT / "results/research/issue576/target_hashes.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
