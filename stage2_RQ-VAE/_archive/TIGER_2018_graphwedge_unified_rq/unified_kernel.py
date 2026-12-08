"""Issue #739: graphwedge adapter for the #738 unified curvature template."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

import curvdiff as CD
import graphcoord as GC
import graphwedge as GW
import zero_diag as ZD

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
ALPHA = 1.0
CALIBRATION_REL = ("results", "research", "issue572", "motif_wedge_curvdiff_coords.npz")
CALIBRATION_STATS_REL = ("results", "research", "issue572", "curvdiff_stats.json")
TARGET_REL = ("results", "research", "issue739", "graphwedge_unified_coords.npz")
IDENTITY_REL = ("results", "research", "issue739", "graphwedge_unified_identity.json")
TARGET_SCHEMA = "genrec.issue739.graphwedge_unified_coords/1"
TARGET_RULE_ID = "curvature_gain.unified_adaptive_kernel.v1.wedge"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if ((candidate / "stage2_RQ-VAE" / "baseline").is_dir()
                and (candidate / "results").is_dir()
                and (candidate / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").is_file()):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


ROOT = repo_root()
TEMPLATE_DIR = ROOT / "results" / "research" / "issue738"
if str(TEMPLATE_DIR) not in sys.path:
    sys.path.insert(0, str(TEMPLATE_DIR))
import unified_template as UT  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_gain() -> float:
    payload = json.loads(ROOT.joinpath(*CALIBRATION_STATS_REL).read_text(encoding="utf-8"))
    audit = payload["audit"]["audits"]
    zero = float(audit["zero_curvature"]["raw"]["log_distortion"])
    adaptive = float(audit["adaptive"]["raw"]["log_distortion"])
    return max(0.0, (zero - adaptive) / zero) if zero > 0 else 0.0


def load_calibration(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*CALIBRATION_REL)
    if not path.is_file():
        raise FileNotFoundError("missing wedge curvdiff calibration: " + str(path))
    with np.load(path, allow_pickle=False) as data:
        raw = np.asarray(data["raw"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
        curvatures = np.asarray(data["curvatures"], dtype=np.float64)
        scales = np.asarray(data["block_scales"], dtype=np.float64)
        digest = str(data["content_digest"].item())
    if raw.shape != (len(item_ids), CD.RANK) or curvatures.shape != (CD.BLOCKS,) or scales.shape != (CD.BLOCKS,):
        raise ValueError("wedge calibration shape mismatch")
    if not np.isfinite(curvatures).all() or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("wedge calibration carries invalid values")
    return {"path": path, "sha256": _sha256(path), "raw": raw, "valid": valid,
            "item_ids": item_ids, "curvatures": curvatures, "block_scales": scales,
            "content_digest": digest, "gain": _load_gain()}


def _edge_block_distances(a, calibration):
    import torch
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    scales = np.asarray(calibration["block_scales"], dtype=np.float64)
    if c.shape != (CD.BLOCKS,) or scales.shape != (CD.BLOCKS,):
        raise ValueError("wedge calibration shape mismatch")
    with torch.no_grad():
        yu = torch.as_tensor(calibration["raw"][rows], dtype=torch.float64)
        yv = torch.as_tensor(calibration["raw"][cols], dtype=torch.float64)
        tv = torch.as_tensor(c, dtype=torch.float64)
        ts = torch.as_tensor(scales, dtype=torch.float64)
        blocks = []
        for k in range(CD.BLOCKS):
            sl = slice(k * CD.BLOCK_DIM, (k + 1) * CD.BLOCK_DIM)
            blocks.append(CD.block_distance(yu[:, sl], yv[:, sl], tv[k], ts[k]).cpu().numpy())
    return rows, cols, np.stack(blocks, axis=1)


def kernel_adjacency(graph, calibration, *, gain: float | None = None,
                     sigmas=None) -> sparse.csr_matrix:
    a = GW.motif_matrix(graph)[0]
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    if gain is None:
        gain = float(calibration["gain"])
    rows, cols, blocks = _edge_block_distances(a, calibration)
    if sigmas is None:
        sigmas = tuple(float(np.quantile(blocks[:, k], 0.50)) for k in range(CD.BLOCKS))
    return UT.kernel_adjacency(a, blocks, sigmas, c, gain, alpha=ALPHA)


def build_target(graph, item_ids, *, calibration: dict, seed: int = SEED,
                 rank: int = RANK, gain: float | None = None) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if calibration["item_ids"].shape != (n,) or not np.array_equal(calibration["item_ids"], item_ids):
        raise ValueError("calibration item mapping disagrees with graph")
    if gain is None:
        gain = float(calibration["gain"])
    a = GW.motif_matrix(graph)[0]
    rows, cols, blocks = _edge_block_distances(a, calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.50)) for k in range(CD.BLOCKS))
    weights = UT.unified_kernel(blocks, sigmas, calibration["curvatures"], gain, alpha=ALPHA)
    kernel_adj = UT.kernel_adjacency(a, blocks, sigmas, calibration["curvatures"], gain, alpha=ALPHA)
    arrays, zero_diag_diag = ZD.build_arrays(kernel_adj, item_ids, seed=seed, rank=rank)
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GW.ITEMS_SHA256, "metadata_sha256": GW.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    identity = {
        "schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID,
        "target_path": str(ROOT.joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]), "calibration_sha256": calibration["sha256"],
        "curvatures": calibration["curvatures"].tolist(),
        "sigmas": list(sigmas), "gain": float(gain), "gain_reference": "zero_curvature",
        "alpha": ALPHA, "kernel_min": float(weights.min()), "kernel_q25": float(np.quantile(weights, 0.25)),
        "kernel_q50": float(np.quantile(weights, 0.50)), "kernel_q75": float(np.quantile(weights, 0.75)),
        "kernel_max": float(weights.max()), "kernel_mean": float(weights.mean()),
        "enhanced_share": float((weights > 1.0).mean()), "damped_share": float((weights < 1.0).mean()),
        "kernel_active": bool(gain > 0.0 and not np.all(weights == 1.0)),
        "kernel_weight_all_one": bool(np.all(weights == 1.0)),
        "motif_edges": int(a.nnz), "graph_sha256": GC.GRAPH_SHA256,
        "train_sha256": GC.TRAIN_SHA256, "items_sha256": GW.ITEMS_SHA256,
        "metadata_sha256": GW.METADATA_SHA256, "seed": int(seed), "rank": int(rank),
        "second_order": float(SECOND_ORDER), "target_digest": str(arrays["content_digest"]),
        "zero_diag": zero_diag_diag, "template": "results/research/issue738/unified_template.py",
    }
    return arrays, identity


def save_target(arrays: dict, identity: dict, target_path=None, identity_path=None):
    target_path = Path(target_path) if target_path is not None else ROOT.joinpath(*TARGET_REL)
    identity_path = Path(identity_path) if identity_path is not None else ROOT.joinpath(*IDENTITY_REL)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(target_path, arrays)
    identity = dict(identity)
    identity["target_path"] = str(target_path)
    identity["target_sha256"] = _sha256(target_path)
    identity["target_digest"] = str(arrays["content_digest"])
    identity_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return target_path, identity_path


def load_identity(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL)
    identity = json.loads(path.read_text(encoding="utf-8"))
    if _sha256(Path(identity["target_path"])) != identity["target_sha256"]:
        raise ValueError("wedge unified target sha256 disagrees with identity")
    return identity
