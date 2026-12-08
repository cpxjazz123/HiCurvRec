"""Issue #924: K_geo v35 — sign-grouped RMS balanced two-sided kernel.

With the frozen issue572 block curvatures ``c`` split by sign,
``P={j:c_j>0}`` and ``N={j:c_j<0}``, and normalized-RBF responses
``phi_j=exp(-(d_j/sigma_j)^2)``::

    w_j    = |c_j| / sum_{k in group} |c_k|          (within-group)
    S_P    = sum_{j in P} w_j phi_j
    S_N    = sum_{j in N} w_j phi_j
    S      = S_P / RMS_edges(S_P) - S_N / RMS_edges(S_N)
    K      = exp(L * tanh(g * S / L)),   L = log(K_MAX)

``K_MAX = 1.706`` is the frozen v28 upper bound and ``g = G_PRIOR = 1.0``.
Balancing each group by its own edge RMS stops the large positive weight mass
from drowning the negative-curvature block, so ``S`` takes both signs: positive
edges amplify, negative edges contract, while ``K`` stays in
``[1/K_MAX, K_MAX]``.  An empty group contributes 0 (one-sided degeneration is
reported, never faked).  ``g == 0`` or ``sum|c| == 0`` returns ``K == 1`` and
delegates to the frozen Euclidean ``graphwedge.build_arrays`` bit-for-bit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import curvdiff_v35 as CD
import graphcoord as GC
import graphwedge as GW
import zero_diag_v35 as ZD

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
TARGET_REL = ("results", "research", "issue924", "graphwedge_geokernel_v35_coords.npz")
IDENTITY_REL = ("results", "research", "issue924", "graphwedge_geokernel_v35_identity.json")
TARGET_SCHEMA = "genrec.issue924.graphwedge_geokernel_v35_coords/1"
TARGET_RULE_ID = "curvature_gain.geo_kernel.group_balanced_two_sided_saturation.v35.wedge"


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


def group_weights(curvatures) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(curvatures, dtype=np.float64)
    if c.shape != (BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("four finite curvature blocks required")
    wp = np.zeros(BLOCKS, dtype=np.float64)
    wn = np.zeros(BLOCKS, dtype=np.float64)
    pos = c > 0.0
    neg = c < 0.0
    if pos.any():
        wp[pos] = np.abs(c[pos]) / np.abs(c[pos]).sum()
    if neg.any():
        wn[neg] = np.abs(c[neg]) / np.abs(c[neg]).sum()
    return wp, wn


def group_scores(blocks, sigmas, curvatures):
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
    wp, wn = group_weights(c)
    phi = np.exp(-((b / s.reshape(1, -1)) ** 2))
    sp = (wp.reshape(1, -1) * phi).sum(axis=1)
    sn = (wn.reshape(1, -1) * phi).sum(axis=1)
    rp = float(np.sqrt(np.mean(sp * sp))) if np.any(c > 0.0) else 0.0
    rn = float(np.sqrt(np.mean(sn * sn))) if np.any(c < 0.0) else 0.0
    return sp, sn, rp, rn


def signed_balanced_score(blocks, sigmas, curvatures) -> np.ndarray:
    sp, sn, rp, rn = group_scores(blocks, sigmas, curvatures)
    c = np.asarray(curvatures, dtype=np.float64)
    positive_term = sp / max(rp, RMS_FLOOR) if np.any(c > 0.0) else np.zeros_like(sp)
    negative_term = sn / max(rn, RMS_FLOOR) if np.any(c < 0.0) else np.zeros_like(sn)
    return positive_term - negative_term


def kernel_value(blocks, sigmas, curvatures, gain: float = G_PRIOR) -> np.ndarray:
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
    s = signed_balanced_score(b, sigmas, c)
    return np.exp(LOG_K_MAX * np.tanh(gain * s / LOG_K_MAX))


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


def weighted_adjacency(adjacency, blocks, sigmas, curvatures, gain: float = G_PRIOR):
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
    sp, sn, rp, rn = group_scores(blocks, sigmas, c)
    score = signed_balanced_score(blocks, sigmas, c)
    out, weights = weighted_adjacency(a, blocks, sigmas, c, gain)
    arrays, diag = ZD.build_arrays(out, item_ids, seed=seed, rank=rank)
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GW.ITEMS_SHA256, "metadata_sha256": GW.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    wp, wn = group_weights(c)
    identity = {
        "schema": TARGET_SCHEMA,
        "rule_id": TARGET_RULE_ID,
        "target_path": str(ROOT.joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": calibration["sha256"],
        "curvatures": c.tolist(),
        "positive_group": [j for j in range(BLOCKS) if c[j] > 0],
        "negative_group": [j for j in range(BLOCKS) if c[j] < 0],
        "weights_positive": wp.tolist(),
        "weights_negative": wn.tolist(),
        "sigmas": sigmas.tolist(),
        "sigma_rule": "frozen issue572 block_scales (normalised-RBF widths)",
        "gain": float(gain),
        "g_prior": float(G_PRIOR),
        "g_prior_basis": "a-priori unit gain after group RMS balancing; not tuned on any split",
        "k_max": K_MAX,
        "log_k_max": LOG_K_MAX,
        "k_max_basis": "v28 measured kernel upper bound (0.41830..1.70621), fixed prior",
        "score_rule": "S=S_P/RMS(S_P)-S_N/RMS(S_N)",
        "kernel_rule": "K=exp(L*tanh(g*S/L)), L=log(K_MAX)",
        "kernel_bound_lo": float(1.0 / K_MAX),
        "kernel_bound_hi": float(K_MAX),
        "rms_score_positive": float(rp),
        "rms_score_negative": float(rn),
        "negative_group_empty": bool(not np.any(c < 0.0)),
        "score_positive_min": float(sp.min()), "score_positive_max": float(sp.max()),
        "score_negative_min": float(sn.min()), "score_negative_max": float(sn.max()),
        "score_min": float(score.min()),
        "score_q01": float(np.quantile(score, 0.01)),
        "score_q25": float(np.quantile(score, 0.25)),
        "score_q50": float(np.quantile(score, 0.50)),
        "score_q75": float(np.quantile(score, 0.75)),
        "score_q99": float(np.quantile(score, 0.99)),
        "score_max": float(score.max()),
        "score_mean": float(score.mean()),
        "score_std": float(score.std()),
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
        raise ValueError("geokernel v35 target sha mismatch")
    return identity
