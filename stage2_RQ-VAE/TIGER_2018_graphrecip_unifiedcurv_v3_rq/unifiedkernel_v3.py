"""Issue #732: two-scale unified adaptive curvature kernel (v3).

Two hyperbolic blocks (c<0) and two spherical blocks (c>0) are fitted jointly
by the mixed product-manifold calibration.  For every reciprocal edge the
kernel averages the fine (Q25) and coarse (Q50) standardized comparisons:

    K = exp(g * alpha * 0.5 * [tanh(tn_f - tp_f) + tanh(tn_c - tp_c)])

where tn/tp use the negative/positive subspace distance quantiles.  K>1
enhances a locally tight spherical edge and K<1 damps a bridge-like hyperbolic
edge.  ``g=0`` (or all curvatures zero) makes K exactly one and restores the
frozen graphrecip target.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import curvdiff_mixed as CD
import graphcoord as GC
import graphrecip as GREC
import unified_zero_diag as UZD

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
ALPHA = 0.5
NEGATIVE_BLOCKS = 2
CALIBRATION_REL = ("results", "research", "issue729", "motif_recip_mixed_coords.npz")
CALIBRATION_STATS_REL = ("results", "research", "issue729", "mixed_curvdiff_stats.json")
TARGET_REL = ("results", "research", "issue732", "recip_unifiedcurv_v3_coords.npz")
IDENTITY_REL = ("results", "research", "issue732", "recip_unifiedcurv_v3_identity.json")
TARGET_SCHEMA = "genrec.issue732.recip_unifiedcurv_v3_coords/1"
TARGET_RULE_ID = "curvature_gain.unified_adaptive_kernel.v3.recip"
GAIN_BASELINE = "svd32"
MAX_EXPONENT = 50.0


def repo_root() -> Path:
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


def _load_gain() -> float:
    path = repo_root().joinpath(*CALIBRATION_STATS_REL)
    payload = json.loads(path.read_text(encoding="utf-8"))
    audit = payload["audit"]["audits"]
    svd = float(audit["svd32"]["raw"]["log_distortion"])
    adaptive = float(audit["adaptive"]["raw"]["log_distortion"])
    if svd <= 0:
        return 0.0
    return float(min(max((svd - adaptive) / svd, 0.0), 1.0 - 1e-12))


def kernel_value(d_negative, d_positive, sigma_negative_fine, sigma_negative_coarse,
                 sigma_positive_fine, sigma_positive_coarse,
                 gain: float, alpha: float = ALPHA) -> np.ndarray:
    d_negative = np.asarray(d_negative, dtype=np.float64)
    d_positive = np.asarray(d_positive, dtype=np.float64)
    if d_negative.shape != d_positive.shape:
        raise ValueError("negative/positive distance shapes disagree")
    if not np.isfinite(d_negative).all() or not np.isfinite(d_positive).all():
        raise ValueError("edge distances must be finite")
    widths = (sigma_negative_fine, sigma_negative_coarse,
              sigma_positive_fine, sigma_positive_coarse)
    if not all(float(w) > 0 for w in widths):
        raise ValueError("positive scale bandwidths are required")
    if not (float(sigma_negative_fine) <= float(sigma_negative_coarse)):
        raise ValueError("negative fine bandwidth exceeds coarse")
    if not (float(sigma_positive_fine) <= float(sigma_positive_coarse)):
        raise ValueError("positive fine bandwidth exceeds coarse")
    if not np.isfinite(gain) or not 0.0 <= gain < 1.0:
        raise ValueError("gain must lie in [0, 1)")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must lie in (0, 1]")
    if gain == 0.0:
        return np.ones_like(d_negative)
    tn_f = (d_negative / float(sigma_negative_fine)) ** 2
    tp_f = (d_positive / float(sigma_positive_fine)) ** 2
    tn_c = (d_negative / float(sigma_negative_coarse)) ** 2
    tp_c = (d_positive / float(sigma_positive_coarse)) ** 2
    contrast = 0.5 * (np.tanh(tn_f - tp_f) + np.tanh(tn_c - tp_c))
    exponent = float(gain) * float(alpha) * contrast
    return np.exp(np.clip(exponent, -MAX_EXPONENT, MAX_EXPONENT))


def _edge_subspace_distances(a, calibration):
    import torch
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    scales = np.asarray(calibration["block_scales"], dtype=np.float64)
    if c.shape != (CD.BLOCKS,) or scales.shape != (CD.BLOCKS,):
        raise ValueError("mixed calibration shape mismatch")
    with torch.no_grad():
        yu = torch.as_tensor(calibration["raw"][rows], dtype=torch.float64)
        yv = torch.as_tensor(calibration["raw"][cols], dtype=torch.float64)
        tv = torch.as_tensor(c, dtype=torch.float64)
        ts = torch.as_tensor(scales, dtype=torch.float64)
        blocks = []
        for k in range(CD.BLOCKS):
            sl = slice(k * CD.BLOCK_DIM, (k + 1) * CD.BLOCK_DIM)
            blocks.append(CD.block_distance(yu[:, sl], yv[:, sl], tv[k], ts[k]).cpu().numpy())
    blocks = np.stack(blocks, axis=1)
    negative = np.sqrt(np.maximum((blocks[:, :NEGATIVE_BLOCKS] ** 2).sum(axis=1), 0.0))
    positive = np.sqrt(np.maximum((blocks[:, NEGATIVE_BLOCKS:] ** 2).sum(axis=1), 0.0))
    return rows, cols, negative, positive


def kernel_adjacency(motif_adjacency, calibration, *, gain: float | None = None,
                     alpha: float = ALPHA, sigmas: tuple[float, float] | None = None
                     ) -> sparse.csr_matrix:
    a = sparse.csr_matrix(motif_adjacency, dtype=np.float64)
    if a.shape[0] != a.shape[1] or (a - a.T).nnz != 0:
        raise ValueError("motif adjacency must be square and symmetric")
    # Entry self-loops are not motif edges: remove them before the median
    # bandwidths and edge distances, so they cannot change the kernel.
    a.setdiag(0.0)
    a.eliminate_zeros()
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    if c.shape != (CD.BLOCKS,):
        raise ValueError("mixed calibration must carry four blocks")
    if gain is None:
        gain = _load_gain()
    if gain == 0.0 or np.all(c == 0.0):
        return a.copy()
    rows, cols, d_negative, d_positive = _edge_subspace_distances(a, calibration)
    if not len(rows):
        return a.copy()
    if sigmas is None:
        sigmas = (float(np.quantile(d_negative, 0.25)),
                  float(np.quantile(d_negative, 0.50)),
                  float(np.quantile(d_positive, 0.25)),
                  float(np.quantile(d_positive, 0.50)))
    weights = kernel_value(d_negative, d_positive, sigmas[0], sigmas[1],
                           sigmas[2], sigmas[3], gain, alpha)
    out = a.copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0)
    out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    if (out - out.T).nnz != 0 or np.any(out.data <= 0.0):
        raise ValueError("invalid unified-kernel reciprocal adjacency")
    return out


def load_calibration(path=None) -> dict:
    path = Path(path) if path is not None else repo_root().joinpath(*CALIBRATION_REL)
    if not path.is_file():
        raise FileNotFoundError("missing mixed curvdiff calibration: " + str(path))
    with np.load(path, allow_pickle=False) as data:
        raw = np.asarray(data["raw"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
        curvatures = np.asarray(data["curvatures"], dtype=np.float64)
        scales = np.asarray(data["block_scales"], dtype=np.float64)
        digest = str(data["content_digest"].item())
    if raw.shape != (len(item_ids), CD.RANK) or curvatures.shape != (CD.BLOCKS,) or \
            scales.shape != (CD.BLOCKS,):
        raise ValueError("mixed calibration shape mismatch")
    if np.any(curvatures[:NEGATIVE_BLOCKS] >= 0.0) or np.any(curvatures[NEGATIVE_BLOCKS:] <= 0.0):
        raise ValueError("mixed calibration sign contract violated")
    if not np.isfinite(curvatures).all() or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("mixed calibration carries non-finite values")
    return {"path": path, "sha256": _sha256(path), "raw": raw, "valid": valid,
            "item_ids": item_ids, "curvatures": curvatures, "block_scales": scales,
            "content_digest": digest, "gain": _load_gain()}


def build_target(graph, item_ids, *, calibration: dict, seed: int = SEED,
                 rank: int = RANK, gain: float | None = None) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if calibration["item_ids"].shape != (n,) or not np.array_equal(calibration["item_ids"], item_ids):
        raise ValueError("calibration item mapping disagrees with graph")
    if gain is None:
        gain = float(calibration["gain"])
    a = GREC.motif_matrix(graph)[0]
    kernel_adj = kernel_adjacency(a, calibration, gain=gain)
    arrays, zero_diag_diag = UZD.build_arrays(kernel_adj, item_ids, seed=seed, rank=rank)
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
               "graph_sha256": GREC.FORWARD_SHA256, "train_sha256": GREC.TRAIN_SHA256,
               "items_sha256": GREC.ITEMS_SHA256,
               "metadata_sha256": GREC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    rows, cols, d_negative, d_positive = _edge_subspace_distances(a, calibration)
    sigma_negative_fine = float(np.quantile(d_negative, 0.25))
    sigma_negative_coarse = float(np.quantile(d_negative, 0.50))
    sigma_positive_fine = float(np.quantile(d_positive, 0.25))
    sigma_positive_coarse = float(np.quantile(d_positive, 0.50))
    weights = kernel_value(d_negative, d_positive, sigma_negative_fine,
                           sigma_negative_coarse, sigma_positive_fine,
                           sigma_positive_coarse, gain)
    c = calibration["curvatures"]
    identity = {
        "schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID,
        "target_path": str(repo_root().joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": calibration["sha256"],
        "curvatures": c.tolist(),
        "negative_curvatures": c[:NEGATIVE_BLOCKS].tolist(),
        "positive_curvatures": c[NEGATIVE_BLOCKS:].tolist(),
        "gain": float(gain), "gain_baseline": GAIN_BASELINE, "alpha": ALPHA,
        "sigma_negative_fine": sigma_negative_fine,
        "sigma_negative_coarse": sigma_negative_coarse,
        "sigma_positive_fine": sigma_positive_fine,
        "sigma_positive_coarse": sigma_positive_coarse,
        "kernel_min": float(weights.min()), "kernel_q25": float(np.quantile(weights, 0.25)),
        "kernel_q50": float(np.quantile(weights, 0.50)),
        "kernel_q75": float(np.quantile(weights, 0.75)), "kernel_max": float(weights.max()),
        "kernel_mean": float(weights.mean()),
        "enhanced_share": float((weights > 1.0).mean()),
        "damped_share": float((weights < 1.0).mean()),
        "kernel_active": bool(gain > 0.0 and not np.all(weights == 1.0)),
        "kernel_weight_all_one": bool(np.all(weights == 1.0)),
        "motif_edges": int(a.nnz),
        "graph_sha256": GREC.FORWARD_SHA256, "train_sha256": GREC.TRAIN_SHA256,
        "items_sha256": GREC.ITEMS_SHA256,
        "metadata_sha256": GREC.METADATA_SHA256,
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "target_digest": str(arrays["content_digest"]),
        "zero_diag": zero_diag_diag,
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
    if _sha256(Path(identity["target_path"])) != identity["target_sha256"]:
        raise ValueError("unified curvature target sha256 disagrees with identity")
    return identity
