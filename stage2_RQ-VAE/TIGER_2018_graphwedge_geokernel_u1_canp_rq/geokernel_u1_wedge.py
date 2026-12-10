"""Issue #1035/#1036 U1b wrapper for the wedge motif (CANP; constants live in canp.py)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import canp as C
import graphcoord as GC
import graphwedge as M

CALIBRATION_REL = ('results', 'research', 'issue572', 'motif_wedge_curvdiff_coords.npz')
TARGET_REL = ("results", "research", "issue1036", "wedge_u1b_target.npz")
IDENTITY_REL = ("results", "research", "issue1036", "wedge_u1b_identity.json")
LOADER = 'undirected'


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "stage2_RQ-VAE").is_dir():
            return parent
    raise RuntimeError("repository root not found")


ROOT = repo_root()


def load_calibration(path: Path | None = None) -> dict:
    p = Path(path) if path is not None else ROOT.joinpath(*CALIBRATION_REL)
    with np.load(p, allow_pickle=False) as data:
        return {
            "path": p,
            "raw": np.asarray(data["raw"], dtype=np.float64),
            "valid": np.asarray(data["valid"], dtype=bool),
            "curvatures": np.asarray(data["curvatures"], dtype=np.float64),
            "block_scales": np.asarray(data["block_scales"], dtype=np.float64),
            "item_ids": np.asarray(data["item_ids"], dtype=np.int64),
        }


def load_graph() -> object:
    if LOADER == "adjacency":
        return GC.load_adjacency(ROOT / "assets/behavior_graph_2018/undirected.npz")
    if LOADER == "undirected":
        return M.load_undirected(ROOT / "assets/behavior_graph_2018/undirected.npz")
    return M.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")


def build_target(graph=None, *, calibration: dict | None = None, gamma: float = C.GAMMA,
                 seed: int = C.SEED, rank: int = C.RANK):
    cal = load_calibration() if calibration is None else calibration
    graph = load_graph() if graph is None else graph
    scalars = {"seed": int(seed), "rank": int(rank),
               "second_order": float(getattr(M, "SECOND_ORDER", GC.SECOND_ORDER)),
               "graph_sha256": M.GRAPH_SHA256, "train_sha256": M.TRAIN_SHA256,
               "items_sha256": M.ITEMS_SHA256, "metadata_sha256": M.METADATA_SHA256}
    arrays, identity = C.build_target(
        graph, cal["item_ids"], builder=M.build_arrays, normalized_operator=lambda graph: M.motif_matrix(graph)[2],
        scalars=scalars,
        raw=cal["raw"], valid=cal["valid"],
        curvatures=cal["curvatures"], block_scales=cal["block_scales"],
        gamma=gamma, seed=seed, rank=rank,
    )
    identity = dict(identity)
    identity["motif"] = "wedge"
    identity["calibration_path"] = str(cal.get("path", ""))
    return arrays, identity


def save_target(arrays, identity):
    return C.save_target(arrays, identity, ROOT.joinpath(*TARGET_REL), ROOT.joinpath(*IDENTITY_REL))


def load_identity():
    return C.load_identity(ROOT.joinpath(*IDENTITY_REL))
