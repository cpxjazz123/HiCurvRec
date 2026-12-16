"""Issue #1167: build the prefix-anchored v62 target offline (no training).

 The audited v61 target is reused as the diffused base.  This script recomputes
 only the deterministic anchor mask from the canonical visible undirected graph
 and applies the fixed 80% anchor rows; it does not rerun the heat-kernel
 operator or any training.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import v62_l3diff as D
import v62_prefanchor as A
import v62_target as T
import graphcoord as GC

ROOT = T.ROOT
TARGET = ROOT.joinpath(*T.TARGET_REL)
IDENTITY = ROOT.joinpath(*T.IDENTITY_REL)
PHASE1_TARGET = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
V61_TARGET = ROOT / "results/research/issue1161/target/v61_l3diff_coords.npz"
V61_IDENTITY = ROOT / "results/research/issue1161/target/target_identity.json"
PHASE1_SID = ROOT / "results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json"
V61_SID = ROOT / "results/stage2_RQ-VAE/_runs/stage2_3a6b5a07bf5543f583b08d8ab3032dce/TIGER_2018_graphrecip_v61_l3diff_rq/result/item_sids.json"


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_sid(path: Path) -> np.ndarray:
    payload = json.loads(Path(path).read_text())
    return np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)


def main():
    with np.load(PHASE1_TARGET, allow_pickle=False) as data:
        t0 = np.asarray(data["coords"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=np.uint8)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
    with np.load(V61_TARGET, allow_pickle=False) as data:
        diffused = np.asarray(data["coords"], dtype=np.float64)
    v61_identity = json.loads(V61_IDENTITY.read_text())
    if diffused.shape != t0.shape:
        raise ValueError("v61 target shape disagrees with Phase-1 T0")

    graph = GC.load_adjacency(ROOT / "assets/behavior_graph_2018/undirected.npz")
    degree = np.asarray(graph.sum(axis=1)).ravel().astype(np.float64)
    anchor, selection = A.select_anchor(degree, item_ids)

    phase1_sid = _load_sid(PHASE1_SID)
    v61_sid = _load_sid(V61_SID)
    if phase1_sid.shape[0] != len(t0) or v61_sid.shape[0] != len(t0):
        raise ValueError("SID/target item count mismatch")
    v61_moved = np.any(np.abs(diffused - t0) > 1e-12, axis=1) & valid.astype(bool)
    v61_moved_count = int(v61_moved.sum())
    tail = ~anchor
    v61_tail_intersection = int((v61_moved & tail).sum())
    if v61_moved_count <= 0 or v61_tail_intersection <= 0:
        raise RuntimeError("v62 anchor tail has no v61 moved item; refusing empty mechanism")

    target = diffused.copy()
    target[anchor] = t0[anchor]
    target[valid.astype(bool) == False] = 0.0
    diff = target - t0
    norm_t0 = float(np.linalg.norm(t0))
    tail_changed = np.any(np.abs(diff) > 1e-12, axis=1)
    tail_moved_count = int(tail_changed[tail].sum())
    valid_tail = tail & np.asarray(valid, dtype=bool)
    tail_denom = float(np.linalg.norm(t0[valid_tail]))
    tail_relative_norm = (float(np.linalg.norm(diff[valid_tail]) / tail_denom)
                          if tail_denom > 1e-30 else 0.0)
    result = {
        "T0_sha256": str(v61_identity["T0_sha256"]),
        "T_v62": target,
        "anchor_mask": anchor,
        "anchor_mass": A.COVERAGE,
        "anchor_rule": "smallest degree-mass prefix >= 0.80, tie-break by item id descending",
        "anchor_count": int(anchor.sum()),
        "anchor_degree_fraction": float(degree[anchor].sum() / degree.sum()) if degree.sum() > 0 else 0.0,
        "tail_moved_count": tail_moved_count,
        "tail_moved_fraction": tail_moved_count / max(int(tail.sum()), 1),
        "relative_target_norm": float(np.linalg.norm(diff) / norm_t0) if norm_t0 > 1e-30 else 0.0,
        "tail_relative_target_norm": tail_relative_norm,
        "moved_fraction": tail_moved_count / len(t0),
        "eta": float(v61_identity["eta"]),
        "degree_rho": float(v61_identity["degree_rho"]),
        "degree_spearman": float(v61_identity["degree_spearman"]),
        "lambda_max": float(v61_identity["lambda_max"]),
        "lambda2": float(v61_identity["lambda2"]),
        "zero_flow": False,
        "edges": int(v61_identity["edges"]),
        "t": float(v61_identity["t"]),
        "weight_rule": str(v61_identity["weight_rule"]),
        "signed_curvature": bool(v61_identity["signed_curvature"]),
        "K": int(v61_identity["K"]),
        "tol": float(v61_identity["tol"]),
    }
    payload, identity = T.payload_from_result(
        result, valid, item_ids,
        v61_moved_count=v61_moved_count,
        v61_tail_intersection=v61_tail_intersection,
    )
    coords = np.asarray(payload["coords"], dtype=np.float32)
    t_v62_sha = hashlib.sha256(np.ascontiguousarray(coords).tobytes()).hexdigest()
    payload["T_v62_sha256"] = np.asarray(t_v62_sha)
    identity["T_v62_sha256"] = t_v62_sha
    identity["content_digest"] = T.content_digest(
        coords, valid, item_ids, anchor.astype(np.uint8), t0_sha=str(result["T0_sha256"]),
        tk_sha=t_v62_sha, eta=float(result["eta"]), degree_rho=float(result["degree_rho"]),
        degree_spearman=float(result["degree_spearman"]),
        relative_target_norm=float(result["relative_target_norm"]),
        moved_fraction=float(result["moved_fraction"]), anchor_count=int(anchor.sum()),
        anchor_mass=float(result["anchor_mass"]),
        tail_moved_count=int(result["tail_moved_count"]),
        v61_moved_count=v61_moved_count, v61_tail_intersection=v61_tail_intersection,
        lambda_max=float(result["lambda_max"]), lambda2=float(result["lambda2"]),
    )
    payload["content_digest"] = np.asarray(identity["content_digest"])
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    np.savez(TARGET, **payload)
    identity["target_path"] = str(TARGET)
    identity["target_sha256"] = _sha_file(TARGET)
    identity["v61_sid_sha256"] = _sha_file(V61_SID)
    identity["phase1_sid_sha256"] = _sha_file(PHASE1_SID)
    identity["phase1_target_sha256"] = _sha_file(PHASE1_TARGET)
    identity["v61_target_sha256"] = _sha_file(V61_TARGET)
    identity["anchor_graph"] = "assets/behavior_graph_2018/undirected.npz"
    identity["curvature_graph"] = "assets/behavior_graph_2018/forward.npz"
    identity["curvature_graph_sha256"] = "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"
    identity["anchor_selection"] = selection
    identity["training"] = False
    identity["stage2"] = False
    identity["stage3"] = False
    identity["stage4"] = False
    identity["r2"] = False
    IDENTITY.parent.mkdir(parents=True, exist_ok=True)
    IDENTITY.write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps({
        "target": str(TARGET), "identity": str(IDENTITY),
        "items": int(len(t0)), "valid": int(valid.sum()),
        "anchor_count": int(anchor.sum()), "tail_count": int(tail.sum()),
        "anchor_degree_fraction": float(result["anchor_degree_fraction"]),
        "tail_moved_count": tail_moved_count,
        "tail_moved_fraction": float(result["tail_moved_fraction"]),
        "relative_target_norm": float(result["relative_target_norm"]),
        "v61_moved_count": v61_moved_count,
        "v61_tail_intersection": v61_tail_intersection,
        "T0_sha256": str(result["T0_sha256"]), "T_v62_sha256": t_v62_sha,
    }, indent=2))


if __name__ == "__main__":
    main()
