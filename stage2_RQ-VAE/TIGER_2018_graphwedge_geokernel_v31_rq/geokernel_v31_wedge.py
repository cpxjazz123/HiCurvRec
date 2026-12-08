"""Issue #918: K_geo v31 — v28 unified curvature kernel with the white-box target
construction diagnosis applied (no construction step was found to deviate; see
``TARGET_DIFF.md``).

The ``score``/``caps``/``amplitude``/``kernel_value``/``weighted_adjacency``
functions are byte-identical to graphwedge v28 (#900).  The target pipeline
(motif adjacency -> kernel weights -> zero-diagonal diffusion -> rank-32 SVD ->
standardise) is unchanged because diagnosis showed it reproduces the #579 target
bit-for-bit when fed #579's weights (residual 3e-11), and the remaining 0.564
coordinate gap is fully attributable to #579's forbidden double kernel.

Unified pure-manifold kernel: no motif branch, no lookup table, no hard-coded
curvature, no ``K_- * K_+`` rewrite.  The four block curvatures ``c`` and the
block geometry come from the frozen issue572 wedge calibration; ``gain`` is the
frozen zero-vs-adaptive log-distortion ratio.  For every real edge, with block
geodesic distances ``blocks`` and per-block medians ``sigmas``::

    nm    = sum(max(-c, 0)) / (sum(|c|) + 1e-30)
    aniso = std(|c|) / mean(|c|)
    blend = tanh(2 * nm)
    d     = sqrt(sum_k b_k^2 + 1e-12)
    scale = (1 - nm) * q50(d) + nm * q35(d)
    s_abs = 1 - (d / (scale + 1e-12))^2
    s_glob = 1 - mean_k((b_k / s_k)^2)
    w_loc = |c| / (sum(|c|) + 1e-30)          # non-negative magnitude weights
    s_loc = sum_k w_loc[k] * (1 - (b_k / s_k)^2)
    z     = s_abs / (1 + aniso) + 0.5 * s_glob + (0.5 + 0.5 * blend) * s_loc
    u     = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)
    cp    = 2.0 + 0.5 * tanh(aniso); cn = 2.0 + 1.5 * nm
    amp   = cp * tanh(max(u, 0) / cp) + cn * tanh(min(u, 0) / cn)
    K     = exp(clip(gain * amp, -50, 50))

``sum(|c|) == 0`` or ``gain == 0`` short-circuits to ``K == 1`` and delegates to
the frozen Euclidean ``graphwedge.build_arrays`` bit-for-bit.  The weighted
adjacency is weighted in the stored CSR order, self-loops are dropped, and the
result is explicitly symmetrised with a zero diagonal.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import curvdiff_v31 as CD
import graphcoord as GC
import graphwedge as GW
import zero_diag_v31 as ZD

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
BLOCKS = CD.BLOCKS
BLOCK_DIM = CD.BLOCK_DIM
ROBUST_SCALE_QUANTILE = 0.75
ROBUST_SCALE_DIVISOR = 1.349
ROBUST_SCALE_FLOOR = 1e-6

CALIBRATION_REL = ("results", "research", "issue572", "motif_wedge_curvdiff_coords.npz")
CALIBRATION_STATS_REL = ("results", "research", "issue572", "curvdiff_stats.json")
TARGET_REL = ("results", "research", "issue918", "graphwedge_geokernel_v31_coords.npz")
IDENTITY_REL = ("results", "research", "issue918", "graphwedge_geokernel_v31_identity.json")
TARGET_SCHEMA = "genrec.issue918.graphwedge_geokernel_v31_coords/1"
TARGET_RULE_ID = "curvature_gain.geo_kernel.v28_formula_diagnosed_construction.v31.wedge"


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


def negative_mass(curvatures) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    if c.shape != (BLOCKS,):
        raise ValueError("four curvature blocks required")
    if not np.isfinite(c).all():
        raise ValueError("curvatures must be finite")
    return float(np.clip(-c, 0.0, None).sum() / (np.abs(c).sum() + 1e-30))


def anisotropy(curvatures) -> float:
    c = np.abs(np.asarray(curvatures, dtype=np.float64))
    if c.shape != (BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("curvatures must be finite")
    mean = float(c.mean())
    return 0.0 if mean <= 0.0 else float(c.std() / mean)


def blend(curvatures) -> float:
    return float(np.tanh(2.0 * negative_mass(curvatures)))


def robust_scale(z) -> float:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 1 or z.size == 0 or not np.isfinite(z).all():
        raise ValueError("score vector")
    iqr = float(np.quantile(z, ROBUST_SCALE_QUANTILE) - np.quantile(z, 1.0 - ROBUST_SCALE_QUANTILE))
    return max(iqr / ROBUST_SCALE_DIVISOR, ROBUST_SCALE_FLOOR)


def score(blocks, sigmas, curvatures) -> np.ndarray:
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    c = np.asarray(curvatures, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != BLOCKS:
        raise ValueError("blocks shape")
    if s.shape != (BLOCKS,) or c.shape != (BLOCKS,):
        raise ValueError("four blocks required")
    if not np.isfinite(b).all() or np.any(b < 0) or not np.all(s > 0):
        raise ValueError("invalid block distances")
    total = float(np.abs(c).sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("zero curvature has no score")
    nm = negative_mass(c)
    aniso = anisotropy(c)
    mix = blend(c)
    r = (b / s.reshape(1, -1)) ** 2
    d_full = np.sqrt((b * b).sum(axis=1) + 1e-12)
    q35 = float(np.quantile(d_full, 0.35))
    q50 = float(np.quantile(d_full, 0.50))
    scale = (1.0 - nm) * q50 + nm * q35
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("invalid joint scale")
    s_abs = 1.0 - (d_full / (scale + 1e-12)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w_loc = np.abs(c) / (total + 1e-30)
    s_local = (w_loc.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    return (1.0 / (1.0 + aniso)) * s_abs + 0.5 * s_global + (0.5 + 0.5 * mix) * s_local


def caps(curvatures) -> tuple[float, float]:
    nm = negative_mass(curvatures)
    aniso = anisotropy(curvatures)
    return 2.0 + 0.5 * float(np.tanh(aniso)), 2.0 + 1.5 * nm


def amplitude(z, curvatures) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 1:
        raise ValueError("score vector")
    scale = robust_scale(z)
    u = (z - float(np.median(z))) / scale
    cap_pos, cap_neg = caps(curvatures)
    return cap_pos * np.tanh(np.maximum(u, 0.0) / cap_pos) \
        + cap_neg * np.tanh(np.minimum(u, 0.0) / cap_neg)


def kernel_value(blocks, sigmas, curvatures, gain: float) -> np.ndarray:
    b = np.asarray(blocks, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != BLOCKS:
        raise ValueError("blocks shape")
    if not np.isfinite(gain) or not 0.0 <= gain < 1.0:
        raise ValueError("gain")
    c = np.asarray(curvatures, dtype=np.float64)
    if gain == 0.0 or (c.shape == (BLOCKS,) and np.all(c == 0.0)):
        return np.ones(b.shape[0], dtype=np.float64)
    return np.exp(np.clip(gain * amplitude(score(b, sigmas, c), c), -50.0, 50.0))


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


def weighted_adjacency(adjacency, blocks, sigmas, curvatures, gain: float):
    """Weight in stored CSR order, drop self-loops, symmetrise, and validate."""
    a = sparse.csr_matrix(adjacency).astype(np.float64).copy()
    if a.nnz != len(np.asarray(blocks)):
        raise ValueError("adjacency entries disagree with the block rows")
    weights = kernel_value(blocks, sigmas, curvatures, gain)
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
        gain = float(calibration["gain"])
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    if gain == 0.0 or np.all(c == 0.0):
        arrays = GW.build_arrays(graph, item_ids, seed=seed, rank=rank)
        identity = {"schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID + ".zero_curvature",
                    "target_path": str(ROOT.joinpath(*TARGET_REL)),
                    "curvatures": [0.0] * BLOCKS, "gain": 0.0,
                    "kernel_weight_all_one": True, "kernel_active": False,
                    "seed": int(seed), "rank": int(rank),
                    "second_order": float(SECOND_ORDER)}
        return arrays, identity
    a = GW.motif_matrix(graph)[0]
    rows, cols, blocks = _edge_block_distances(a, calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(BLOCKS))
    out, weights = weighted_adjacency(a, blocks, sigmas, c, gain)
    arrays, diag = ZD.build_arrays(out, item_ids, seed=seed, rank=rank)
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GW.ITEMS_SHA256, "metadata_sha256": GW.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    nm = negative_mass(c)
    aniso = anisotropy(c)
    mix = blend(c)
    cap_pos, cap_neg = caps(c)
    identity = {
        "schema": TARGET_SCHEMA,
        "rule_id": TARGET_RULE_ID,
        "target_path": str(ROOT.joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": calibration["sha256"],
        "curvatures": c.tolist(),
        "weights": (c / (np.abs(c).sum() + 1e-30)).tolist(),
        "abs_weights": (np.abs(c) / np.abs(c).sum()).tolist(),
        "sigmas": list(sigmas),
        "gain": float(gain),
        "gain_reference": "zero_curvature_vs_adaptive_log_distortion",
        "negative_mass": nm,
        "anisotropy": aniso,
        "blend": mix,
        "cap_pos": cap_pos,
        "cap_neg": cap_neg,
        "local_weight_rule": "w_loc=|c|/sum|c| (non-negative magnitude)",
        "score_rule": ("s_abs/(1+aniso)+0.5*s_global+(0.5+0.5*blend)*s_local"),
        "median_neutral": True,
        "amplitude_map": "nonnegative_magnitude_high_dynamic_range_v31_reuses_v28",
        "tail_clip": [-50.0, 50.0],
        "kernel_min": float(weights.min()),
        "kernel_q25": float(np.quantile(weights, 0.25)),
        "kernel_q50": float(np.quantile(weights, 0.50)),
        "kernel_q75": float(np.quantile(weights, 0.75)),
        "kernel_max": float(weights.max()),
        "kernel_mean": float(weights.mean()),
        "enhanced_share": float((weights > 1).mean()),
        "damped_share": float((weights < 1).mean()),
        "kernel_active": bool(gain > 0 and not np.all(weights == 1)),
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
        raise ValueError("geokernel v31 target sha mismatch")
    return identity
