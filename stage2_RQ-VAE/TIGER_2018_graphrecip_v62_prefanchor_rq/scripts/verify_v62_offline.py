"""Issue #1167 offline verification; no training, SID, Stage3 or Stage4."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import graphcoord as GC  # noqa: E402
import v62_prefanchor as A  # noqa: E402
import v62_target as T  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    target = T.V62Target()
    identity = T.load_identity()
    with np.load(ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz",
                 allow_pickle=False) as data:
        t0 = np.asarray(data["coords"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
    with np.load(ROOT / "results/research/issue1161/target/v61_l3diff_coords.npz",
                 allow_pickle=False) as data:
        v61_coords = np.asarray(data["coords"], dtype=np.float64)
    v61_moved = np.any(np.abs(v61_coords - t0) > 1e-12, axis=1) & valid
    tail = A.tail_report(t0, target.coords.astype(np.float64), valid, target.anchor,
                         v61_moved=v61_moved)
    graph = GC.load_adjacency(ROOT / "assets/behavior_graph_2018/undirected.npz")
    _, anchor_report = A.select_anchor(np.asarray(graph.sum(axis=1)).ravel(), coverage=A.COVERAGE)
    export_result = ROOT / "results/research/issue1167/export_check/result.json"
    export_sid = ROOT / "results/research/issue1167/export_check/item_sids.json"
    if not export_result.is_file() or not export_sid.is_file():
        subprocess.run([sys.executable, str(ROOT / "results/research/issue1167/export_check.py")],
                       check=True, cwd=str(ROOT))
    export = json.loads(export_result.read_text())
    sid_payload = json.loads(export_sid.read_text())
    sid = np.asarray([sid_payload[str(i)] for i in range(len(sid_payload))], dtype=np.int64)
    l4 = {"min": int(sid[:, 3].min()), "max": int(sid[:, 3].max()),
          "unique_rows": int(len(np.unique(sid, axis=0))), "items": int(len(sid))}
    baseline = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq/model"
    model_hashes = {}
    for path in sorted((TREE / "model").glob("*.py")):
        twin = baseline / path.name
        model_hashes[path.name] = {"same": twin.is_file() and path.read_bytes() == twin.read_bytes(),
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    out = {
        "schema": "genrec.issue1167.offline_verify/1",
        "target_path": str(target.path),
        "target_sha256": _sha(target.path),
        "target_digest": target.digest,
        "anchor_mask_sha256": A.sha256(target.anchor),
        "anchor_count": target.anchor_count,
        "tail_count": tail["tail_count"],
        "anchor_degree_fraction": anchor_report["anchor_mass_fraction"],
        "v61_moved_count": tail["v61_moved_count"],
        "tail_v61_moved_intersection": tail["tail_v61_moved_intersection"],
        "tail_moved_count": tail["tail_moved_count"],
        "tail_moved_fraction": tail["tail_moved_fraction"],
        "tail_valid_count": tail["tail_valid_count"],
        "tail_moved_fraction_valid": tail["tail_moved_fraction_valid"],
        "tail_relative_target_norm": tail["tail_relative_target_norm"],
        "relative_target_norm": target.relative_target_norm,
        "zero_flow": target.zero_flow,
        "export": export,
        "l4_collision_counter": l4,
        "model_files": model_hashes,
        "training": False,
        "stage2": False,
        "stage3": False,
        "stage4": False,
        "r2": False,
    }
    if not (out["tail_v61_moved_intersection"] > 0 and out["tail_moved_count"] > 0):
        raise SystemExit("v62 tail is an empty mechanism")
    if export.get("full_unique") != export.get("full_items") or not export.get("g1", {}).get("pass"):
        raise SystemExit("v62 export uniqueness/G1 failed")
    if not all(v["same"] for v in model_hashes.values()):
        raise SystemExit("model/*.py differs from baseline")
    path = ROOT / "results/research/issue1167/OFFLINE_VERIFY.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
