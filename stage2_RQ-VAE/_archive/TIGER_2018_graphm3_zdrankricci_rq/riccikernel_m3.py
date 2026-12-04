"""Issue #570: signed Ricci curvature double-kernel diffusion target.

Negative-curvature blocks prune bridge edges; positive-curvature blocks apply a
bounded cohesion factor >= 1.  The positive gate is scaled by the held-out
relative distortion gain g from curvdiff.  c*=0 makes both factors exactly one.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import curvdiff_m3 as CD
import graphcoord as GC
import zero_diag as ZD
import graphm3 as GM3
motif_matrix = GM3.triangle_adjacency

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
CMAX = 0.8
CALIBRATION_REL = ("results", "research", "issue572", "motif_tri_curvdiff2_coords.npz")
CALIBRATION_STATS_REL = ("results", "research", "issue572", "curvdiff_m3_stats.json")
TARGET_REL = ("results", "research", "issue580", "graphm3_zdrankricci_coords.npz")
IDENTITY_REL = ("results", "research", "issue580", "graphm3_target_identity.json")
TARGET_SHA256 = "4efe7b83b828e8ecf8eb583200f156262984533d06acf0f43da2ac9ba6c5f531"
TARGET_SCHEMA = "genrec.issue580.graphm3_zdrankricci_coords/1"
TARGET_RULE_ID = "curvature_gain.zero_diag_rank_distortion_efficiency_signed_ricci.v1"
MIN_KERNEL_WEIGHT = 1e-12
MAX_EXPONENT = -50.0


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


def _load_gains() -> tuple[float, float]:
    path = repo_root().joinpath(*CALIBRATION_STATS_REL)
    payload = json.loads(path.read_text(encoding="utf-8"))
    audit = payload["audit"]["audits"]
    zero = audit["zero_curvature"]["raw"]
    adaptive = audit["adaptive"]["raw"]
    log_zero = float(zero["log_distortion"])
    log_adaptive = float(adaptive["log_distortion"])
    rho_zero = float(zero["spearman"])
    rho_adaptive = float(adaptive["spearman"])
    g_dist = max(0.0, (log_zero - log_adaptive) / log_zero) if log_zero > 0 else 0.0
    g_rank = max(0.0, (rho_adaptive - rho_zero) / (1.0 - rho_zero)) if rho_zero < 1.0 else 0.0
    return min(g_dist, 1.0 - 1e-12), min(g_rank, 1.0 - 1e-12)


def _load_gain() -> float:
    return _load_gains()[0]


def kernel_gates(curvatures, gain: float, rank_gain: float = 1.0) -> dict:
    c = np.asarray(curvatures, dtype=np.float64)
    if c.shape != (CD.BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("four finite block curvatures are required")
    if not np.isfinite(gain) or not 0.0 <= gain < 1.0:
        raise ValueError("distance gain must lie in [0, 1)")
    if not np.isfinite(rank_gain) or not 0.0 <= rank_gain <= 1.0:
        raise ValueError("rank gain must lie in [0, 1)")
    efficiency = min(1.0, float(rank_gain) / (float(gain) + 1e-12))
    c_eff = efficiency * c
    negative = min(CMAX, 2.0 * float(np.max(np.maximum(0.0, -c_eff))))
    positive = float(gain) * float(np.max(np.maximum(0.0, c_eff)))
    return {"curvatures": c, "curvatures_effective": c_eff,
            "gain": float(gain), "gain_rank": float(rank_gain),
            "eta_rank": efficiency, "rank_factor": efficiency,
            "beta_minus": negative, "beta_plus": positive}


def _sigmas(d: np.ndarray) -> tuple[float, float]:
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all() or np.any(d < 0) or not len(d):
        raise ValueError("distances must be finite, non-negative and non-empty")
    fine = float(np.quantile(d, 0.25))
    coarse = float(np.quantile(d, 0.50))
    if fine <= 0 or fine > coarse:
        raise ValueError("invalid geodesic distance quantiles")
    return fine, coarse


def _kernel_pair(d, beta: float, sigmas: tuple[float, float], *, lower_one: bool) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    if beta == 0.0:
        return np.ones_like(d)
    fine, coarse = float(sigmas[0]), float(sigmas[1])
    scale = 1.0 if lower_one else float(beta)
    e_coarse = np.maximum(-scale * d * d / (2.0 * coarse * coarse), MAX_EXPONENT)
    e_fine = np.maximum(-scale * d * d / (2.0 * fine * fine), MAX_EXPONENT)
    value = 0.5 * np.exp(e_coarse) + 0.5 * np.exp(e_fine)
    if lower_one:
        return 1.0 + beta * value
    return np.maximum(value, MIN_KERNEL_WEIGHT)


def _edge_distances(a, calibration):
    import torch
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    with torch.no_grad():
        yu = torch.as_tensor(calibration["raw"][rows], dtype=torch.float64)
        yv = torch.as_tensor(calibration["raw"][cols], dtype=torch.float64)
        c = torch.as_tensor(calibration["curvatures"], dtype=torch.float64)
        sc = torch.as_tensor(calibration["block_scales"], dtype=torch.float64)
        full = CD.manifold_distance(yu, yv, c, sc).cpu().numpy()
        blocks = []
        for k in range(CD.BLOCKS):
            sl = slice(k * CD.BLOCK_DIM, (k + 1) * CD.BLOCK_DIM)
            blocks.append(CD.block_distance(yu[:, sl], yv[:, sl], c[k], sc[k]).cpu().numpy())
    return full, np.stack(blocks, axis=1)


def kernel_adjacency(motif_adjacency, curvatures, embedding, scales, *,
                     beta_minus: float | None = None, beta_plus: float | None = None,
                     sigmas: tuple[float, float] | None = None,
                     positive_sigmas: tuple[float, float] | None = None,
                     gain: float | None = None,
                     rank_gain: float | None = None) -> sparse.csr_matrix:
    a = sparse.csr_matrix(motif_adjacency, dtype=np.float64)
    if a.shape[0] != a.shape[1] or (a - a.T).nnz != 0:
        raise ValueError("motif adjacency must be square and symmetric")
    y = np.asarray(embedding, dtype=np.float64)
    st = np.asarray(scales, dtype=np.float64)
    c = np.asarray(curvatures, dtype=np.float64)
    if y.shape[1] != CD.RANK or st.shape != (CD.BLOCKS,):
        raise ValueError("embedding/scale shape mismatch")
    if gain is None or rank_gain is None:
        loaded_dist, loaded_rank = _load_gains()
        gain = loaded_dist if gain is None else float(gain)
        rank_gain = loaded_rank if rank_gain is None else float(rank_gain)
    gates = kernel_gates(c, gain, rank_gain)
    c_eff = gates["curvatures_effective"]
    beta_minus = gates["beta_minus"] if beta_minus is None else float(beta_minus)
    beta_plus = gates["beta_plus"] if beta_plus is None else float(beta_plus)
    if beta_minus == 0.0 and beta_plus == 0.0:
        return a.copy()
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    if not len(rows):
        return a.copy()
    full, blocks = _edge_distances(a, {"raw": y, "curvatures": c_eff, "block_scales": st})
    if sigmas is None:
        sigmas = _sigmas(full)
    positive_mask = c_eff > 0
    d_pos = np.sqrt(np.maximum((blocks[:, positive_mask] ** 2).sum(axis=1), 0.0))
    if beta_plus and positive_mask.any():
        if positive_sigmas is None:
            positive_sigmas = _sigmas(d_pos)
    elif positive_sigmas is None:
        positive_sigmas = (1.0, 1.0)
    hyp = _kernel_pair(full, beta_minus, sigmas, lower_one=False)
    sph = _kernel_pair(d_pos, beta_plus, positive_sigmas, lower_one=True)
    weights = hyp * sph
    out = a.copy()
    out.data = np.asarray(out.data, dtype=np.float64) * weights
    out.eliminate_zeros()
    out.setdiag(0.0)
    out = ((out + out.T) * 0.5).tocsr()
    out.eliminate_zeros()
    if (out - out.T).nnz != 0 or np.any(out.data <= 0):
        raise ValueError("invalid signed Ricci adjacency")
    return out


def load_calibration(path=None) -> dict:
    path = Path(path) if path is not None else repo_root().joinpath(*CALIBRATION_REL)
    if not path.is_file():
        raise FileNotFoundError("missing curvdiff calibration: " + str(path))
    with np.load(path, allow_pickle=False) as data:
        raw = np.asarray(data["raw"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
        c = np.asarray(data["curvatures"], dtype=np.float64)
        scales = np.asarray(data["block_scales"], dtype=np.float64)
        digest = str(data["content_digest"].item())
    if raw.shape != (len(item_ids), CD.RANK) or scales.shape != (CD.BLOCKS,):
        raise ValueError("calibration shape mismatch")
    return {"path": path, "sha256": _sha256(path), "raw": raw, "valid": valid,
            "item_ids": item_ids, "curvatures": c, "block_scales": scales,
            "content_digest": digest, "gain": _load_gains()[0],
            "gain_rank": _load_gains()[1]}


def build_target(graph, item_ids, *, calibration: dict, seed: int = SEED,
                 rank: int = RANK) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if calibration["item_ids"].shape != (n,) or not np.array_equal(calibration["item_ids"], item_ids):
        raise ValueError("calibration item mapping disagrees with graph")
    a = GM3.triangle_adjacency(graph)
    gates = kernel_gates(calibration["curvatures"], calibration["gain"],
                         calibration["gain_rank"])
    kernel_adj = kernel_adjacency(a, calibration["curvatures"], calibration["raw"],
                                  calibration["block_scales"], gain=calibration["gain"],
                                  rank_gain=calibration["gain_rank"])
    arrays, zero_diag_diag = ZD.build_arrays(kernel_adj, item_ids, seed=seed, rank=rank)
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    # Diagnostics: both signed kernel factors and the final product.
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    c_star = calibration["curvatures"]
    c_eff = gates["curvatures_effective"]
    full, blocks = _edge_distances(a, {"raw": calibration["raw"], "curvatures": c_eff,
                                       "block_scales": calibration["block_scales"]})
    fm, fc = _sigmas(full)
    c = c_star
    pos = c_eff > 0
    dpos = np.sqrt(np.maximum((blocks[:, pos] ** 2).sum(axis=1), 0.0))
    pm, pc = _sigmas(dpos) if gates["beta_plus"] else (1.0, 1.0)
    hyp = _kernel_pair(full, gates["beta_minus"], (fm, fc), lower_one=False)
    sph = _kernel_pair(dpos, gates["beta_plus"], (pm, pc), lower_one=True)
    identity = {
        "schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID,
        "target_path": str(repo_root().joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": calibration["sha256"],
        "curvatures": c_star.tolist(), "curvatures_effective": c_eff.tolist(),
        "gain": float(calibration["gain"]), "gain_rank": float(calibration["gain_rank"]),
        "eta_rank": gates["eta_rank"], "rank_factor": gates["rank_factor"],
        "beta_minus": gates["beta_minus"], "beta_plus": gates["beta_plus"],
        "sigma_fine": fm, "sigma_coarse": fc,
        "positive_sigma_fine": pm, "positive_sigma_coarse": pc,
        "motif_edges": int(a.nnz),
        "kernel_hyp_min": float(hyp.min()), "kernel_hyp_max": float(hyp.max()),
        "kernel_sph_min": float(sph.min()), "kernel_sph_max": float(sph.max()),
        "kernel_weight_min": float((hyp * sph).min()),
        "kernel_weight_max": float((hyp * sph).max()),
        "kernel_weight_mean": float((hyp * sph).mean()),
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
        "seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
        "target_digest": str(arrays["content_digest"]),
        "zero_diag": zero_diag_diag,
    }
    return arrays, identity


def save_target(arrays: dict, identity: dict, target_path=None, identity_path=None) -> tuple[Path, Path]:
    target_path = Path(target_path) if target_path is not None else repo_root().joinpath(*TARGET_REL)
    identity_path = Path(identity_path) if identity_path is not None else repo_root().joinpath(*IDENTITY_REL)
    target_path.parent.mkdir(parents=True, exist_ok=True); identity_path.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(target_path, arrays)
    identity = dict(identity); identity["target_path"] = str(target_path)
    identity["target_sha256"] = _sha256(target_path)
    identity["target_digest"] = str(arrays["content_digest"])
    identity_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return target_path, identity_path


def load_identity(path=None) -> dict:
    path = Path(path) if path is not None else repo_root().joinpath(*IDENTITY_REL)
    identity = json.loads(path.read_text(encoding="utf-8"))
    if _sha256(Path(identity["target_path"])) != identity["target_sha256"]:
        raise ValueError("Ricci signed kernel target sha256 disagrees with identity")
    return identity
