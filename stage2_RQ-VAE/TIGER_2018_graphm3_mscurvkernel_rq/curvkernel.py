"""Issue #567: multi-scale curvature-adapted geodesic diffusion target.

The #550 curvdiff calibration supplies c* and Y*.  The non-zero motif edges are
reweighted by the average of a coarse (Q50) and fine (Q25) Gaussian in the
product-manifold geodesic distance.  At c*=0 both kernels are exactly one, so
the target is bit-for-bit the #501 motif target.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import curvdiff_m3 as CD
import graphcoord as GC
import graphm3 as GM3
motif_matrix = GM3.triangle_adjacency

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
CALIBRATION_REL = ("results", "research", "issue569", "motif_tri_curvdiff2_coords.npz")
TARGET_REL = ("results", "research", "issue569", "mscurvkernel_graphm3_coords.npz")
IDENTITY_REL = ("results", "research", "issue569", "target_identity.json")
TARGET_SHA256 = "b1e2e476547b608b714cccdded254b8c0dd65f05826502656ffc06090b28084d"
TARGET_SCHEMA = "genrec.issue569.mscurvkernel_graphm3_coords/1"
TARGET_RULE_ID = "curvature_gain.multiscale_geodesic_kernel.v1"
MIN_KERNEL_WEIGHT = 1e-12
MAX_EXPONENT = -50.0
FINE_QUANTILE = 0.25
COARSE_QUANTILE = 0.50


def repo_root() -> Path:
    """Resolve the repository root even from a frozen _runs source snapshot."""
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if ((candidate / "stage2_RQ-VAE" / "baseline").is_dir()
                and (candidate / "results").is_dir()
                and (candidate / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").is_file()):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def kernel_parameters(curvatures) -> dict:
    c = np.asarray(curvatures, dtype=np.float64)
    if c.shape != (CD.BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("four finite block curvatures are required")
    return {"curvatures": c, "tau": float(np.max(np.abs(c)))}


def kernel_sigmas(distances) -> tuple[float, float]:
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all() or np.any(d < 0) or not len(d):
        raise ValueError("distances must be a finite non-negative non-empty vector")
    fine = float(np.quantile(d, FINE_QUANTILE))
    coarse = float(np.quantile(d, COARSE_QUANTILE))
    if fine > coarse:
        raise ValueError("fine scale must not exceed the coarse scale")
    if fine <= 0:
        raise ValueError("fine scale must be positive")
    return fine, coarse


def kernel_weights(distances, curvatures, sigma_coarse: float,
                   sigma_fine: float | None = None) -> np.ndarray:
    """Average of Q50 and Q25 Gaussian kernels; c=0 returns exactly one."""
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("distances must be a finite non-negative vector")
    tau = kernel_parameters(curvatures)["tau"]
    if tau == 0.0:
        return np.ones_like(d)
    if not np.isfinite(sigma_coarse) or sigma_coarse <= 0:
        raise ValueError("coarse sigma must be finite and positive")
    if sigma_fine is None:
        sigma_fine = sigma_coarse
    if not np.isfinite(sigma_fine) or sigma_fine <= 0 or sigma_fine > sigma_coarse:
        raise ValueError("fine sigma must be positive and at most coarse sigma")
    coarse_exp = np.maximum(-tau * (d * d) / (2.0 * sigma_coarse * sigma_coarse), MAX_EXPONENT)
    fine_exp = np.maximum(-tau * (d * d) / (2.0 * sigma_fine * sigma_fine), MAX_EXPONENT)
    weight = 0.5 * np.exp(coarse_exp) + 0.5 * np.exp(fine_exp)
    return np.maximum(weight, MIN_KERNEL_WEIGHT)


def kernel_adjacency(motif_adjacency, curvatures, embedding, scales,
                     *, sigmas: tuple[float, float] | None = None) -> sparse.csr_matrix:
    """Reweight only the non-zero motif edges; diagonal stays zero."""
    a = sparse.csr_matrix(motif_adjacency, dtype=np.float64)
    if a.shape[0] != a.shape[1]:
        raise ValueError("motif adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("motif adjacency must be symmetric")
    y = np.asarray(embedding, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != CD.RANK:
        raise ValueError("embedding must be [N, 32]")
    st = np.asarray(scales, dtype=np.float64)
    if st.shape != (CD.BLOCKS,) or not np.isfinite(st).all() or np.any(st <= 0):
        raise ValueError("four positive block scales are required")
    c = np.asarray(curvatures, dtype=np.float64)
    tau = kernel_parameters(c)["tau"]
    if tau == 0.0:
        return a.copy()
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    if not len(rows):
        return a.copy()
    import torch
    with torch.no_grad():
        d = CD.manifold_distance(torch.as_tensor(y[rows], dtype=torch.float64),
                                 torch.as_tensor(y[cols], dtype=torch.float64),
                                 torch.as_tensor(c, dtype=torch.float64),
                                 torch.as_tensor(st, dtype=torch.float64)).cpu().numpy()
    if not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("non-finite geodesic distance")
    if sigmas is None:
        sigmas = kernel_sigmas(d)
    fine, coarse = float(sigmas[0]), float(sigmas[1])
    weights = kernel_weights(d, c, coarse, fine)
    out = a.copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.eliminate_zeros()
    out.setdiag(0.0)
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    if (out - out.T).nnz != 0:
        raise ValueError("kernel adjacency is not symmetric")
    if np.any(out.data <= 0):
        raise ValueError("kernel adjacency must be strictly positive")
    return out


def load_calibration(path=None) -> dict:
    path = Path(path) if path is not None else repo_root().joinpath(*CALIBRATION_REL)
    if not path.is_file():
        raise FileNotFoundError("missing curvdiff calibration: " + str(path))
    with np.load(path, allow_pickle=False) as data:
        required = {"raw", "valid", "item_ids", "curvatures", "block_scales", "content_digest"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError("calibration lacks " + ", ".join(sorted(missing)))
        raw = np.asarray(data["raw"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
        c = np.asarray(data["curvatures"], dtype=np.float64)
        scales = np.asarray(data["block_scales"], dtype=np.float64)
        digest = str(data["content_digest"].item())
    if raw.shape != (len(item_ids), CD.RANK):
        raise ValueError("calibration embedding shape mismatch")
    if valid.shape != (len(item_ids),) or scales.shape != (CD.BLOCKS,):
        raise ValueError("calibration mask/scale shape mismatch")
    return {"path": path, "sha256": _sha256(path), "raw": raw, "valid": valid,
            "item_ids": item_ids, "curvatures": c, "block_scales": scales,
            "content_digest": digest}


def _edge_distances(a, calibration):
    import torch
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    with torch.no_grad():
        d = CD.manifold_distance(torch.as_tensor(calibration["raw"][rows], dtype=torch.float64),
                                 torch.as_tensor(calibration["raw"][cols], dtype=torch.float64),
                                 torch.as_tensor(calibration["curvatures"], dtype=torch.float64),
                                 torch.as_tensor(calibration["block_scales"], dtype=torch.float64)).cpu().numpy()
    return d


def build_target(graph, item_ids, *, calibration: dict, seed: int = SEED,
                 rank: int = RANK) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if calibration["item_ids"].shape != (n,) or not np.array_equal(calibration["item_ids"], item_ids):
        raise ValueError("calibration item mapping disagrees with the graph")
    a = GM3.triangle_adjacency(graph)
    d = _edge_distances(a, calibration)
    fine, coarse = kernel_sigmas(d)
    kernel_adj = kernel_adjacency(a, calibration["curvatures"], calibration["raw"],
                                  calibration["block_scales"], sigmas=(fine, coarse))
    arrays = GC.build_arrays(kernel_adj, item_ids, seed=seed, rank=rank)
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    c = calibration["curvatures"]
    weights = kernel_weights(d, c, coarse, fine)
    identity = {
        "schema": TARGET_SCHEMA,
        "rule_id": TARGET_RULE_ID,
        "target_path": str(repo_root().joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": calibration["sha256"],
        "curvatures": c.tolist(),
        "tau": float(np.max(np.abs(c))),
        "sigma_fine": fine,
        "sigma_coarse": coarse,
        "motif_edges": int(len(weights)),
        "kernel_weight_min": float(weights.min()),
        "kernel_weight_max": float(weights.max()),
        "kernel_weight_mean": float(weights.mean()),
        "graph_sha256": GC.GRAPH_SHA256,
        "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256,
        "metadata_sha256": GC.METADATA_SHA256,
        "seed": int(seed),
        "rank": int(rank),
        "second_order": float(SECOND_ORDER),
        "target_digest": str(arrays["content_digest"]),
    }
    return arrays, identity


def save_target(arrays: dict, identity: dict, target_path=None, identity_path=None) -> tuple[Path, Path]:
    target_path = Path(target_path) if target_path is not None else repo_root().joinpath(*TARGET_REL)
    identity_path = Path(identity_path) if identity_path is not None else repo_root().joinpath(*IDENTITY_REL)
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
    path = Path(path) if path is not None else repo_root().joinpath(*IDENTITY_REL)
    identity = json.loads(path.read_text(encoding="utf-8"))
    target = Path(identity["target_path"])
    if _sha256(target) != identity["target_sha256"]:
        raise ValueError("multiscale curvkernel target sha256 disagrees with identity")
    return identity
