"""Issue #923: K_geo v34 — bounded saturated RMS signed curvature-exponential kernel.

For every real edge, with the frozen issue572 block curvatures ``c``, block scales
``sigma_j`` (normalised-RBF widths) and block geodesic distances ``d_j``::

    w_j    = |c_j| / (sum_k |c_k| + 1e-30)
    phi_j  = exp(-(d_j / sigma_j)^2)
    S      = sum_j w_j sign(c_j) phi_j
    rms    = sqrt(mean_edges(S^2))
    S_hat  = S / rms
    K      = exp(L * tanh(g * S_hat / L)),   L = log(K_MAX)

``K_MAX = 1.706`` is the frozen v28 upper bound (a fixed prior, not tuned) and
``g = G_PRIOR = 1.0``.  The smooth saturation keeps ``K`` in
``[1/K_MAX, K_MAX]`` while preserving the sign of ``S_hat``: negative curvature
contracts, positive curvature amplifies.  ``g == 0`` or ``sum|c| == 0`` returns
``K == 1`` and delegates to the frozen Euclidean ``graphwedge.build_arrays``
bit-for-bit.  The weighted adjacency is weighted in stored CSR order, self-loops
are dropped, and the result is explicitly symmetrised with a zero diagonal.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import curvdiff_v34 as CD
import graphcoord as GC
import graphwedge as GW
import zero_diag_v34 as ZD

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
BLOCKS = CD.BLOCKS
BLOCK_DIM = CD.BLOCK_DIM
K_MAX = 1.706
LOG_K_MAX = float(np.log(K_MAX))
G_PRIOR = 1.0
RMS_FLOOR = 1e-12

CALIBRATION_REL = ("results", "research", "issue572", "motif_wedge_curvdiff_coords.npz")
CALIBRATION_STATS_REL = ("results", "research", "issue572", "curvdiff_stats.json")
TARGET_REL = ("results", "research", "issue923", "graphwedge_geokernel_v34_coords.npz")
IDENTITY_REL = ("results", "research", "issue923", "graphwedge_geokernel_v34_identity.json")
TARGET_SCHEMA = "genrec.issue923.graphwedge_geokernel_v34_coords/1"
TARGET_RULE_ID = "curvature_gain.geo_kernel.saturated_rms_signed_curvature_exponential.v34.wedge"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if ((candidate / "stage2_RQ-VAE" / "baseline").is_dir()
                and (candidate / "results").is_dir()
                and (candidate / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").is_file()):
            return candidate
    raise FileNotFoundError("repo root not found")


ROOT = repo_root()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_gain() -> float:
    payload = json.loads(ROOT.joinpath(*CALIBRATION_STATS_REL).read_text())
    audits = payload["audit"]["audits"]
    zero = float(audits["zero_curvature"]["raw"]["log_distortion"])
    adaptive = float(audits["adaptive"]["raw"]["log_distortion"])
    return max(0.0, (zero - adaptive) / zero) if zero > 0 else 0.0


def load_calibration(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*CALIBRATION_REL)
    if not path.is_file():
        raise FileNotFoundError("missing wedge calibration: " + str(path))
    with np.load(path, allow_pickle=False) as data:
        raw = np.asarray(data["raw"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
        curvatures = np.asarray(data["curvatures"], dtype=np.float64)
        block_scales = np.asarray(data["block_scales"], dtype=np.float64)
        digest = str(data["content_digest"].item())
    if raw.shape != (len(item_ids), RANK) or curvatures.shape != (BLOCKS,) \
            or block_scales.shape != (BLOCKS,):
        raise ValueError("wedge calibration shape mismatch")
    if not np.isfinite(raw).all() or not np.isfinite(curvatures).all() \
            or not np.isfinite(block_scales).all() or np.any(block_scales <= 0):
        raise ValueError("wedge calibration invalid")
    return {"path": path, "sha256": _sha256(path), "raw": raw, "valid": valid,
            "item_ids": item_ids, "curvatures": curvatures,
            "block_scales": block_scales, "content_digest": digest,
            "gain": _load_gain()}


def block_weights(curvatures) -> np.ndarray:
    c = np.asarray(curvatures, dtype=np.float64)
    if c.shape != (BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("four finite curvature blocks required")
    return np.abs(c) / (np.abs(c).sum() + 1e-30)


def signed_score(blocks, sigmas, curvatures) -> np.ndarray:
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    c = np.asarray(curvatures, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != BLOCKS:
        raise ValueError("blocks shape")
    if s.shape != (BLOCKS,) or np.any(s <= 0) or not np.all(np.isfinite(s)):
        raise ValueError("block scales")
    if c.shape != (BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("four curvature blocks required")
    if not np.isfinite(b).all() or np.any(b < 0):
        raise ValueError("invalid block distances")
    w = block_weights(c)
    phi = np.exp(-((b / s.reshape(1, -1)) ** 2))
    return (w.reshape(1, -1) * np.sign(c).reshape(1, -1) * phi).sum(axis=1)


def rms_normalizer(score) -> float:
    s = np.asarray(score, dtype=np.float64)
    if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all():
        raise ValueError("score vector")
    return float(max(np.sqrt(np.mean(s * s)), RMS_FLOOR))


def kernel_value(blocks, sigmas, curvatures, gain: float = G_PRIOR,
                 rms: float | None = None) -> np.ndarray:
    b = np.asarray(blocks, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != BLOCKS:
        raise ValueError("blocks shape")
    if not np.isfinite(gain) or gain < 0.0:
        raise ValueError("gain")
    c = np.asarray(curvatures, dtype=np.float64)
    if not np.isfinite(c).all():
        raise ValueError("curvatures must be finite")
    if gain == 0.0 or (c.shape == (BLOCKS,) and np.all(c == 0.0)):
        return np.ones(b.shape[0], dtype=np.float64)
    score = signed_score(b, sigmas, c)
    if rms is None:
        rms = rms_normalizer(score)
    if not np.isfinite(rms) or rms <= 0.0:
        raise ValueError("rms")
    return np.exp(LOG_K_MAX * np.tanh(gain * score / rms / LOG_K_MAX))


def _edge_block_distances(a, calibration: dict):
    import torch
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    scales = np.asarray(calibration["block_scales"], dtype=np.float64)
    raw = np.asarray(calibration["raw"], dtype=np.float64)
    with torch.no_grad():
        yu = torch.as_tensor(raw[rows], dtype=torch.float64)
        yv = torch.as_tensor(raw[cols], dtype=torch.float64)
        tv = torch.as_tensor(c, dtype=torch.float64)
        ts = torch.as_tensor(scales, dtype=torch.float64)
        blocks = []
        for k in range(BLOCKS):
            sl = slice(k * BLOCK_DIM, (k + 1) * BLOCK_DIM)
            blocks.append(CD.block_distance(yu[:, sl], yv[:, sl], tv[k], ts[k]).cpu().numpy())
    return rows, cols, np.stack(blocks, axis=1)


def weighted_adjacency(adjacency, blocks, sigmas, curvatures, gain: float = G_PRIOR,
                       rms: float | None = None):
    """Weight in stored CSR order, drop self-loops, symmetrise, and validate."""
    a = sparse.csr_matrix(adjacency).astype(np.float64).copy()
    if a.nnz != len(np.asarray(blocks)):
        raise ValueError("adjacency entries disagree with the block rows")
    weights = kernel_value(blocks, sigmas, curvatures, gain, rms=rms)
    if a.nnz != len(weights):
        raise ValueError("kernel rows disagree with adjacency entries")
    out = a.copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.setdiag(0.0)
    out.eliminate_zeros()
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    if (out - out.T).nnz != 0:
        raise ValueError("weighted adjacency is not symmetric")
    if np.any(out.data <= 0):
        raise ValueError("weighted adjacency has non-positive weights")
    return out, weights


def build_target(graph, item_ids, *, calibration: dict, seed: int = SEED,
                 rank: int = RANK, gain: float | None = None):
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if calibration["item_ids"].shape != (n,) or not np.array_equal(calibration["item_ids"], item_ids):
        raise ValueError("calibration mapping")
    if gain is None:
        gain = G_PRIOR
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    if gain == 0.0 or np.all(c == 0.0):
        arrays = GW.build_arrays(graph, item_ids, seed=seed, rank=rank)
        identity = {"schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID + ".zero_curvature",
                    "target_path": str(ROOT.joinpath(*TARGET_REL)),
                    "curvatures": [0.0] * BLOCKS, "gain": 0.0,
                    "g_prior": G_PRIOR, "k_max": K_MAX,
                    "kernel_weight_all_one": True, "kernel_active": False,
                    "seed": int(seed), "rank": int(rank),
                    "second_order": float(SECOND_ORDER)}
        return arrays, identity
    a = GW.motif_matrix(graph)[0]
    rows, cols, blocks = _edge_block_distances(a, calibration)
    sigmas = np.asarray(calibration["block_scales"], dtype=np.float64)
    score = signed_score(blocks, sigmas, c)
    rms = rms_normalizer(score)
    score_hat = score / rms
    out, weights = weighted_adjacency(a, blocks, sigmas, c, gain, rms=rms)
    arrays, diag = ZD.build_arrays(out, item_ids, seed=seed, rank=rank)
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GW.ITEMS_SHA256, "metadata_sha256": GW.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    w = block_weights(c)
    identity = {
        "schema": TARGET_SCHEMA,
        "rule_id": TARGET_RULE_ID,
        "target_path": str(ROOT.joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": calibration["sha256"],
        "curvatures": c.tolist(),
        "weights": w.tolist(),
        "signed_weights": (w * np.sign(c)).tolist(),
        "sigmas": sigmas.tolist(),
        "sigma_rule": "frozen issue572 block_scales (normalised-RBF widths)",
        "gain": float(gain),
        "g_prior": float(G_PRIOR),
        "g_prior_basis": "a-priori unit gain after RMS normalisation; not tuned on any split",
        "k_max": K_MAX,
        "log_k_max": LOG_K_MAX,
        "k_max_basis": "v28 measured kernel upper bound (0.41830..1.70621), fixed prior",
        "score_rule": "S=sum_j w_j sign(c_j) exp(-(d_j/sigma_j)^2)",
        "normalisation_rule": "S_hat=S/sqrt(mean_edges(S^2))",
        "kernel_rule": "K=exp(L*tanh(g*S_hat/L)), L=log(K_MAX)",
        "kernel_bound_lo": float(1.0 / K_MAX),
        "kernel_bound_hi": float(K_MAX),
        "rms_score": float(rms),
        "score_min": float(score.min()),
        "score_q50": float(np.quantile(score, 0.50)),
        "score_max": float(score.max()),
        "score_mean": float(score.mean()),
        "score_std": float(score.std()),
        "score_hat_min": float(score_hat.min()),
        "score_hat_q25": float(np.quantile(score_hat, 0.25)),
        "score_hat_q50": float(np.quantile(score_hat, 0.50)),
        "score_hat_q75": float(np.quantile(score_hat, 0.75)),
        "score_hat_max": float(score_hat.max()),
        "score_hat_mean": float(score_hat.mean()),
        "kernel_min": float(weights.min()),
        "kernel_q25": float(np.quantile(weights, 0.25)),
        "kernel_q50": float(np.quantile(weights, 0.50)),
        "kernel_q75": float(np.quantile(weights, 0.75)),
        "kernel_max": float(weights.max()),
        "kernel_mean": float(weights.mean()),
        "dynamic_range": float(weights.max() / weights.min()),
        "enhanced_share": float((weights > 1).mean()),
        "damped_share": float((weights < 1).mean()),
        "kernel_active": True,
        "kernel_weight_all_one": bool(np.all(weights == 1)),
        "motif_edges": int(a.nnz),
        "graph_sha256": GC.GRAPH_SHA256,
        "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GW.ITEMS_SHA256,
        "metadata_sha256": GW.METADATA_SHA256,
        "valid": int(np.asarray(arrays["valid"]).sum()),
        "seed": int(seed),
        "rank": int(rank),
        "second_order": float(SECOND_ORDER),
        "target_digest": str(arrays["content_digest"]),
        "zero_diag": diag,
        "l1_collapse_guard": "results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid>.json; L1_collision>0.5 => collapse",
    }
    return arrays, identity


def save_target(arrays, identity, target_path=None, identity_path=None):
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
    identity = json.loads(path.read_text())
    if _sha256(Path(identity["target_path"])) != identity["target_sha256"]:
        raise ValueError("geokernel v34 target sha mismatch")
    return identity
