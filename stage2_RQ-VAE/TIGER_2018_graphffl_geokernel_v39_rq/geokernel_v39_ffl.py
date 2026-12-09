"""Issue #971: graphffl K_geo v39 — directed v37 kernel with strength damping.

``K_eff = 1 + beta * (K_geo - 1)`` with a fixed prior ``beta = 0.5``.  ``K_geo``
is the same analytic v23-shape kernel as v37 (directed FFL edges reweighted in
stored CSR order, direction and asymmetry kept, diagonal removed).  ``beta = 0``
and zero curvature both collapse to the frozen ``graphffl.build_arrays`` target
bit-identically; ``beta = 1`` is the v37 kernel.

No motif branch, lookup table, dual kernel, ``+1`` head or graph curvature; the
curvatures and gain come from the frozen ffl calibration and only the kernel
amplitude is damped.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import curvediff_v39 as CD
import graphcoord as GC
import graphffl as GF

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
LAMBDA = 0.2
ABS_WEIGHT = 2.0
NORM_WEIGHT = 0.5
LOCAL_WEIGHT = 0.2
ROBUST_SCALE_QUANTILE = 0.75
ASYMMETRY_REF = 0.14184212840073654
AFFINE_INTERCEPT = -0.2781295756934051
AFFINE_SLOPE = 0.26995379986688933
ENVELOPE_LO = -4.513937995365573
ENVELOPE_HI = 0.505098691380538
WEDGE_GAIN_REF = 0.40509366091111926
TRANSITION_LOW = 0.265
TRANSITION_WIDTH = 0.02
GAIN_FIXED = 0.19803038547465807
BETA_DAMP = 0.5
CALIBRATION_CURVATURES = (0.6000089049339294, 0.37523549795150757,
                          0.6017548441886902, 0.2941867411136627)
CURVATURE_REFERENCE_NORM = float(np.linalg.norm(CALIBRATION_CURVATURES))
CALIBRATION_REL = ("results", "research", "issue600", "motif_ffl_curvdiff_coords.npz")
CALIBRATION_STATS_REL = ("results", "research", "issue600", "curvdiff_stats_ffl.json")
TARGET_REL = ("results", "research", "issue971", "graphffl_geokernel_v39_coords.npz")
IDENTITY_REL = ("results", "research", "issue971", "graphffl_geokernel_v39_identity.json")
TARGET_SCHEMA = "genrec.issue971.graphffl_geokernel_v39_coords/1"
TARGET_RULE_ID = "curvature_gain.geo_kernel.alpha_gated_centering.v39.ffl.damped"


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
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _calibration_gain() -> float:
    stats = json.loads(ROOT.joinpath(*CALIBRATION_STATS_REL).read_text())
    audits = stats["audit"]["audits"]
    zero = float(audits["zero_curvature"]["raw"]["log_distortion"])
    adaptive = float(audits["adaptive"]["raw"]["log_distortion"])
    return max(0.0, (zero - adaptive) / zero) if zero > 0 else 0.0


def check_beta(beta: float) -> float:
    if not np.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    return float(beta)


def damped_weights(weights, beta: float) -> np.ndarray:
    """``1 + beta * (K_geo - 1)``; keeps the sign of ``K_geo - 1``."""
    w = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("kernel weights must be finite and positive")
    return 1.0 + check_beta(beta) * (w - 1.0)


def load_calibration(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*CALIBRATION_REL)
    if not path.is_file():
        raise FileNotFoundError("missing ffl calibration: " + str(path))
    with np.load(path, allow_pickle=False) as data:
        raw = np.asarray(data["raw"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
        ids = np.asarray(data["item_ids"], dtype=np.int64)
        curvatures = np.asarray(data["curvatures"], dtype=np.float64)
        scales = np.asarray(data["block_scales"], dtype=np.float64)
        digest = str(data["content_digest"].item())
    if raw.shape != (len(ids), CD.RANK) or curvatures.shape != (CD.BLOCKS,) or scales.shape != (CD.BLOCKS,):
        raise ValueError("ffl calibration shape mismatch")
    if not np.isfinite(curvatures).all() or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("ffl calibration invalid")
    if abs(_calibration_gain() - GAIN_FIXED) > 1e-15:
        raise ValueError("ffl calibration gain disagrees with the frozen v39 gain")
    return {"path": path, "sha256": _sha256(path), "raw": raw, "valid": valid, "item_ids": ids,
            "curvatures": curvatures, "block_scales": scales, "content_digest": digest,
            "gain": GAIN_FIXED}


def _edge_blocks(w, calibration):
    rows = np.repeat(np.arange(w.shape[0], dtype=np.int64), np.diff(w.indptr))
    cols = np.asarray(w.indices, dtype=np.int64)
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    scales = np.asarray(calibration["block_scales"], dtype=np.float64)
    import torch
    with torch.no_grad():
        yu = torch.as_tensor(calibration["raw"][rows], dtype=torch.float64)
        yv = torch.as_tensor(calibration["raw"][cols], dtype=torch.float64)
        tc = torch.as_tensor(c, dtype=torch.float64)
        ts = torch.as_tensor(scales, dtype=torch.float64)
        blocks = []
        for k in range(CD.BLOCKS):
            sl = slice(k * CD.BLOCK_DIM, (k + 1) * CD.BLOCK_DIM)
            blocks.append(CD.block_distance(yu[:, sl], yv[:, sl], tc[k], ts[k]).cpu().numpy())
    return rows, cols, np.stack(blocks, axis=1)


def negative_mass(curvatures) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    if c.shape != (CD.BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("four finite blocks required")
    return float(np.clip(-c, 0.0, None).sum() / (np.abs(c).sum() + 1e-30))


def asymmetry(curvatures) -> float:
    rho = negative_mass(curvatures) / ASYMMETRY_REF
    if not np.isfinite(rho) or rho < 0.0:
        raise ValueError("negative mass ratio")
    return float(np.clip(rho * np.exp(-(rho - 1.0) ** 2), 0.0, 1.0))


def curvature_gain(curvatures, gain: float) -> float:
    if not np.isfinite(gain) or not 0.0 <= gain < 1.0:
        raise ValueError("gain")
    c = np.asarray(curvatures, dtype=np.float64)
    if not np.isfinite(c).all():
        raise ValueError("curvatures")
    return float(gain) * float(np.clip(np.linalg.norm(c) / CURVATURE_REFERENCE_NORM, 0.0, 1.0))


def robust_scale(z) -> float:
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 1 or z.size == 0 or not np.isfinite(z).all():
        raise ValueError("score vector")
    iqr = float(np.quantile(z, ROBUST_SCALE_QUANTILE) - np.quantile(z, 1.0 - ROBUST_SCALE_QUANTILE))
    return max(iqr / 1.349, 1e-6)


def anisotropy(curvatures) -> float:
    c = np.abs(np.asarray(curvatures, dtype=np.float64))
    if c.shape != (CD.BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("curvatures")
    mean = float(c.mean())
    return 0.0 if mean <= 0.0 else float(c.std() / mean)


def score_transition(curvatures) -> float:
    return float(np.clip((anisotropy(curvatures) - TRANSITION_LOW) / TRANSITION_WIDTH, 0.0, 1.0))


def balanced_cap(gain: float) -> float:
    if not np.isfinite(gain) or not 0.0 < gain < 1.0:
        raise ValueError("gain")
    return float(WEDGE_GAIN_REF / gain)


def signed_gate(rho: float) -> float:
    if not np.isfinite(rho) or rho < 0.0:
        raise ValueError("rho")
    excess = max(float(rho) - 1.0, 0.0)
    return float(1.0 - np.exp(-excess * excess))


def amplitude(z, curvatures, gain: float):
    z = np.asarray(z, dtype=np.float64)
    alpha = asymmetry(curvatures)
    gate = signed_gate(negative_mass(curvatures) / ASYMMETRY_REF)
    z_bal = z - alpha * float(np.quantile(z, 0.5))
    u = z_bal / robust_scale(z_bal)
    cap = balanced_cap(gain)
    f_bal = cap * u / (cap + np.abs(u) + 1e-30)
    w = score_transition(curvatures)
    f_blend = (1.0 - w) * f_bal + w * np.tanh(z)
    amp_bal = (1.0 - gate) * f_blend + gate * np.tanh(z)
    envelope = np.clip(AFFINE_INTERCEPT + AFFINE_SLOPE * z, ENVELOPE_LO, ENVELOPE_HI)
    return (1.0 - alpha) * amp_bal + alpha * envelope


def abs_weight(curvatures) -> float:
    rho = negative_mass(curvatures) / ASYMMETRY_REF
    w = score_transition(curvatures)
    return float(ABS_WEIGHT * (1.0 - signed_gate(rho)) * (1.0 - w))


def local_weight(curvatures) -> float:
    rho = negative_mass(curvatures) / ASYMMETRY_REF
    w = score_transition(curvatures)
    return float((1.0 - w) * (LOCAL_WEIGHT + (1.0 - LOCAL_WEIGHT) * signed_gate(rho)) + w * 1.0)


def signed_block_weights(curvatures) -> np.ndarray:
    c = np.asarray(curvatures, dtype=np.float64)
    if c.shape != (CD.BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("curvatures")
    return c / (np.abs(c).sum() + 1e-30)


def score(blocks, sigmas, curvatures, lam: float = LAMBDA) -> np.ndarray:
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    c = np.asarray(curvatures, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != CD.BLOCKS:
        raise ValueError("blocks shape")
    if s.shape != (CD.BLOCKS,) or c.shape != (CD.BLOCKS,):
        raise ValueError("four blocks required")
    if not np.isfinite(b).all() or np.any(b < 0) or not np.all(s > 0):
        raise ValueError("invalid distances")
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lambda")
    alpha = asymmetry(c)
    r = (b / s.reshape(1, -1)) ** 2
    d_full = np.sqrt((b * b).sum(axis=1) + 1e-12)
    q25 = float(np.quantile(d_full, 0.25))
    q50 = float(np.quantile(d_full, 0.50))
    scale = (1.0 - alpha) * q50 + alpha * q25
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("invalid joint scale")
    s_abs = 1.0 - (d_full / (scale + 1e-12)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    w_signed = signed_block_weights(c)
    w_unsigned = np.abs(c) / (np.abs(c).sum() + 1e-30)
    w = (1.0 - alpha) * w_signed + alpha * w_unsigned
    s_local = (w.reshape(1, -1) * (1.0 - r)).sum(axis=1)
    return abs_weight(c) * s_abs + NORM_WEIGHT * s_global + local_weight(c) * s_local


def kernel_value(blocks, sigmas, curvatures, gain: float, lam: float = LAMBDA) -> np.ndarray:
    b = np.asarray(blocks, dtype=np.float64)
    s = np.asarray(sigmas, dtype=np.float64)
    c = np.asarray(curvatures, dtype=np.float64)
    if not np.isfinite(gain) or not 0.0 <= gain < 1.0:
        raise ValueError("gain")
    if gain == 0.0 or np.all(c == 0.0):
        return np.ones(b.shape[0])
    z = score(b, s, c, lam)
    return np.exp(np.clip(curvature_gain(c, gain) * amplitude(z, c, gain), -50.0, 50.0))


def apply_kernel(w, weights):
    out = (w.copy() if sparse.issparse(w) else sparse.csr_matrix(w)).tocsr()
    weights = np.asarray(weights, dtype=np.float64)
    if out.nnz != len(weights):
        raise ValueError("kernel weights disagree with adjacency entries")
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    if np.any(out.diagonal() != 0.0):
        out.setdiag(0.0)
    out.eliminate_zeros()
    if not np.isfinite(out.data).all() or np.any(out.data <= 0):
        raise ValueError("invalid directed K_geo adjacency")
    return out


def directed_kernel_adjacency(graph, calibration: dict, gain: float | None = None,
                              beta: float = BETA_DAMP):
    """Reweight the directed FFL motif in stored order, damping the kernel by ``beta``."""
    beta = check_beta(beta)
    _, w = GF.ffl_adjacency(graph)
    if gain is None:
        gain = float(calibration["gain"])
    if gain == 0.0 or beta == 0.0 or np.all(np.asarray(calibration["curvatures"]) == 0.0):
        plain = w.copy()
        ones = np.ones(plain.nnz)
        return plain, ones, tuple(1.0 for _ in range(CD.BLOCKS)), int((plain - plain.T).nnz), ones
    if w.nnz == 0:
        empty = w.copy()
        ones = np.ones(0)
        return empty, ones, tuple(1.0 for _ in range(CD.BLOCKS)), 0, ones
    rows, cols, blocks = _edge_blocks(w, calibration)
    if w.nnz != len(blocks):
        raise ValueError("adjacency entries disagree with the block rows")
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(CD.BLOCKS))
    geometric = kernel_value(blocks, sigmas, calibration["curvatures"], gain)
    weights = damped_weights(geometric, beta)
    out = apply_kernel(w, weights)
    return out, weights, sigmas, int((out - out.T).nnz), geometric


def build_target(graph, item_ids, *, calibration: dict, seed: int = SEED,
                 rank: int = RANK, gain: float | None = None, beta: float = BETA_DAMP):
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if calibration["item_ids"].shape != (n,) or not np.array_equal(calibration["item_ids"], item_ids):
        raise ValueError("calibration mapping")
    if gain is None:
        gain = float(calibration["gain"])
    beta = check_beta(beta)
    if gain == 0.0 or beta == 0.0 or np.all(np.asarray(calibration["curvatures"]) == 0.0):
        arrays = GF.build_arrays(graph, item_ids, seed=seed, rank=rank)
        identity = {
            "schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID + ".zero_curvature",
            "target_path": str(ROOT.joinpath(*TARGET_REL)),
            "curvatures": [0.0] * CD.BLOCKS, "gain": 0.0, "beta": float(beta),
            "directed": True, "asymmetric_edges": 0, "kernel_weight_all_one": True,
            "kernel_active": False, "seed": int(seed), "rank": int(rank),
            "second_order": float(SECOND_ORDER),
            "valid": int(np.asarray(arrays["valid"]).sum()),
        }
        return arrays, identity
    out, weights, sigmas, asym, geometric = directed_kernel_adjacency(graph, calibration, gain=gain, beta=beta)
    degree = np.asarray(out.sum(axis=1)).ravel()
    valid = degree > 0
    inv = np.zeros_like(degree)
    inv[valid] = 1.0 / np.sqrt(degree[valid])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ out).tocsr()
    g = (s + SECOND_ORDER * (s @ s)).tocsr()
    g.setdiag(0.0)
    g.eliminate_zeros()
    raw = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    arrays = {
        "raw": raw.astype(np.float32), "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8), "item_ids": item_ids.astype(np.int64),
    }
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "graph_sha256": GF.FORWARD_SHA256, "train_sha256": GF.TRAIN_SHA256,
        "items_sha256": GF.ITEMS_SHA256, "metadata_sha256": GF.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    c = np.asarray(calibration["curvatures"], dtype=np.float64)
    identity = {
        "schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID,
        "target_path": str(ROOT.joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]), "calibration_sha256": calibration["sha256"],
        "calibration_curvatures": CALIBRATION_CURVATURES,
        "curvatures": calibration["curvatures"].tolist(),
        "gain": float(gain), "beta": float(beta),
        "curvature_gain": curvature_gain(c, gain),
        "curvature_reference_norm": CURVATURE_REFERENCE_NORM,
        "negative_mass": negative_mass(c), "asymmetry": asymmetry(c),
        "asymmetry_ref": ASYMMETRY_REF,
        "asymmetry_rule": "rho*exp(-(rho-1)^2), rho=negative_mass/asymmetry_ref",
        "signed_gate": signed_gate(negative_mass(c) / ASYMMETRY_REF),
        "signed_gate_rule": "1-exp(-max(rho-1,0)^2)",
        "abs_weight": ABS_WEIGHT, "norm_weight": NORM_WEIGHT, "local_weight": LOCAL_WEIGHT,
        "abs_weight_effective": abs_weight(c),
        "norm_weight_effective": float(NORM_WEIGHT),
        "norm_weight_rule": "constant 0.5 on every regime",
        "local_weight_effective": local_weight(c),
        "balanced_cap": balanced_cap(gain),
        "anisotropy": anisotropy(c), "score_transition": score_transition(c),
        "transition_low": TRANSITION_LOW, "transition_width": TRANSITION_WIDTH,
        "wedge_gain_ref": WEDGE_GAIN_REF, "robust_scale_quantile": ROBUST_SCALE_QUANTILE,
        "amplitude_map": "alpha_gated_centering_v39_tanh",
        "centering_rule": "z_bal=z-alpha*q50(z)",
        "amplitude_gate_rule": "amp_bal=(1-gate)*f_blend+gate*tanh(z)",
        "amplitude_balanced_blend": "w*tanh(z)+(1-w)*f_bal",
        "affine_intercept": AFFINE_INTERCEPT, "affine_slope": AFFINE_SLOPE,
        "envelope_lo": ENVELOPE_LO, "envelope_hi": ENVELOPE_HI,
        "sigmas": list(sigmas),
        "directed": True, "asymmetric_edges": int(asym), "motif_edges": int(out.nnz),
        "kernel_min": float(weights.min()), "kernel_q25": float(np.quantile(weights, 0.25)),
        "kernel_q50": float(np.quantile(weights, 0.50)), "kernel_q75": float(np.quantile(weights, 0.75)),
        "kernel_max": float(weights.max()), "kernel_mean": float(weights.mean()),
        "enhanced_share": float((weights > 1).mean()), "damped_share": float((weights < 1).mean()),
        "kernel_undamped_min": float(geometric.min()),
        "kernel_undamped_q50": float(np.quantile(geometric, 0.5)),
        "kernel_undamped_max": float(geometric.max()),
        "kernel_undamped_mean": float(geometric.mean()),
        "kernel_active": bool(gain > 0 and beta > 0 and not np.all(weights == 1)),
        "kernel_weight_all_one": bool(np.all(weights == 1)),
        "valid": int(valid.sum()),
        "graph_sha256": GF.FORWARD_SHA256, "train_sha256": GF.TRAIN_SHA256,
        "items_sha256": GF.ITEMS_SHA256, "metadata_sha256": GF.METADATA_SHA256,
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "target_digest": str(arrays["content_digest"]),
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
        raise ValueError("geokernel target sha mismatch")
    check_beta(float(identity["beta"]))
    return identity
