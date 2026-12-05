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

import curvdiff as CD
import graphcoord as GC
import zero_diag as ZD
import graphwedge as GW
motif_matrix = GW.motif_matrix

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
CMAX = 0.8
CALIBRATION_REL = ("results", "research", "issue572", "motif_wedge_curvdiff_coords.npz")
CALIBRATION_STATS_REL = ("results", "research", "issue572", "curvdiff_stats.json")
TARGET_REL = ("results", "research", "issue654", "graphwedge_selftune_coords.npz")
IDENTITY_REL = ("results", "research", "issue654", "graphwedge_selftune_identity.json")
TARGET_SHA256 = "97aea3cde9dc37cf02d8d2e5a843f2459df04d9966993d581fafb4b15ed7b878"
TARGET_SCHEMA = "genrec.issue654.graphwedge_selftune_coords/1"
TARGET_RULE_ID = "curvature_gain.selftune_bandwidth_double_kernel.v1"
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


def _load_gain() -> float:
    path = repo_root().joinpath(*CALIBRATION_STATS_REL)
    payload = json.loads(path.read_text(encoding="utf-8"))
    audit = payload["audit"]["audits"]
    zero = float(audit["zero_curvature"]["raw"]["log_distortion"])
    adaptive = float(audit["adaptive"]["raw"]["log_distortion"])
    return max(0.0, (zero - adaptive) / zero) if zero > 0 else 0.0


def kernel_gates(curvatures, gain: float) -> dict:
    c = np.asarray(curvatures, dtype=np.float64)
    if c.shape != (CD.BLOCKS,) or not np.isfinite(c).all():
        raise ValueError("four finite block curvatures are required")
    if not np.isfinite(gain) or not 0.0 <= gain < 1.0:
        raise ValueError("gain must lie in [0, 1)")
    negative = min(CMAX, 2.0 * float(np.max(np.maximum(0.0, -c))))
    positive = float(gain) * float(np.max(np.maximum(0.0, c)))
    return {"curvatures": c, "gain": float(gain), "beta_minus": negative,
            "beta_plus": positive}


def _sigmas(d: np.ndarray) -> tuple[float, float]:
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all() or np.any(d < 0) or not len(d):
        raise ValueError("distances must be finite, non-negative and non-empty")
    fine = float(np.quantile(d, 0.25))
    coarse = float(np.quantile(d, 0.50))
    if fine <= 0 or fine > coarse:
        raise ValueError("invalid geodesic distance quantiles")
    return fine, coarse


def _kernel_pair(d, beta: float, sigmas: tuple[float, float]) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    if beta == 0.0:
        return np.ones_like(d)
    fine, coarse = float(sigmas[0]), float(sigmas[1])
    e_coarse = np.maximum(-beta * d * d / (2.0 * coarse * coarse), MAX_EXPONENT)
    e_fine = np.maximum(-beta * d * d / (2.0 * fine * fine), MAX_EXPONENT)
    value = 0.5 * np.exp(e_coarse) + 0.5 * np.exp(e_fine)
    return np.maximum(value, MIN_KERNEL_WEIGHT)


def _node_bandwidths(d, rows, cols, n: int, k: int, fallback: float):
    """Self-tuning sigma_u = distance to the k-th graph neighbour (small k)."""
    vals = [[] for _ in range(int(n))]
    seen = set()
    for value, u, v in zip(np.asarray(d, dtype=np.float64), rows, cols):
        a, b = int(u), int(v)
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        vals[a].append(float(value)); vals[b].append(float(value))
    sigma = np.full(int(n), float(fallback), dtype=np.float64)
    fallback_count = 0
    for node, items in enumerate(vals):
        if len(items) >= k:
            sigma[node] = float(np.sort(np.asarray(items))[k - 1])
        else:
            fallback_count += 1
    return sigma, fallback_count / max(int(n), 1)


def _edge_sigma(sigma, rows, cols) -> np.ndarray:
    return np.sqrt(np.asarray(sigma[rows]) * np.asarray(sigma[cols]))


def _self_tune_two_scale(d, sigma_edge, rho: float) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    sigma_edge = np.asarray(sigma_edge, dtype=np.float64)
    e_coarse = np.maximum(-d * d / (2.0 * (rho * sigma_edge) ** 2), MAX_EXPONENT)
    e_fine = np.maximum(-d * d / (2.0 * sigma_edge ** 2), MAX_EXPONENT)
    return 0.5 * np.exp(e_coarse) + 0.5 * np.exp(e_fine)


def _hyp_kernel(d, beta: float, sigma_edge, rho: float) -> np.ndarray:
    if beta == 0.0:
        return np.ones_like(d)
    value = _self_tune_two_scale(d, sigma_edge, rho)
    e_coarse = np.maximum(-beta * d * d / (2.0 * (rho * sigma_edge) ** 2), MAX_EXPONENT)
    e_fine = np.maximum(-beta * d * d / (2.0 * sigma_edge ** 2), MAX_EXPONENT)
    return np.maximum(0.5 * np.exp(e_coarse) + 0.5 * np.exp(e_fine), MIN_KERNEL_WEIGHT)


def _sph_kernel(d, beta: float, sigma_edge, rho: float) -> np.ndarray:
    if beta == 0.0:
        return np.ones_like(d)
    return 1.0 + beta * _self_tune_two_scale(d, sigma_edge, rho)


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
                     k: int = 3,
                     gain: float | None = None) -> sparse.csr_matrix:
    a = sparse.csr_matrix(motif_adjacency, dtype=np.float64)
    if a.shape[0] != a.shape[1] or (a - a.T).nnz != 0:
        raise ValueError("motif adjacency must be square and symmetric")
    y = np.asarray(embedding, dtype=np.float64)
    st = np.asarray(scales, dtype=np.float64)
    c = np.asarray(curvatures, dtype=np.float64)
    if y.shape[1] != CD.RANK or st.shape != (CD.BLOCKS,):
        raise ValueError("embedding/scale shape mismatch")
    if gain is None:
        gain = _load_gain()
    gates = kernel_gates(c, gain)
    beta_minus = gates["beta_minus"] if beta_minus is None else float(beta_minus)
    beta_plus = gates["beta_plus"] if beta_plus is None else float(beta_plus)
    if beta_minus == 0.0 and beta_plus == 0.0:
        return a.copy()
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    if not len(rows):
        return a.copy()
    full, blocks = _edge_distances(a, {"raw": y, "curvatures": c, "block_scales": st})
    fm, fc = _sigmas(full)
    positive_mask = c > 0
    d_pos = np.sqrt(np.maximum((blocks[:, positive_mask] ** 2).sum(axis=1), 0.0))
    pm, pc = _sigmas(d_pos) if positive_mask.any() else (fm, fc)
    rho_full = fc / fm
    rho_pos = pc / pm
    sigma_full, _ = _node_bandwidths(full, rows, cols, a.shape[0], k, fm)
    sigma_pos, _ = _node_bandwidths(d_pos, rows, cols, a.shape[0], k, pm)
    hyp = _hyp_kernel(full, beta_minus, _edge_sigma(sigma_full, rows, cols), rho_full)
    sph = _sph_kernel(d_pos, beta_plus, _edge_sigma(sigma_pos, rows, cols), rho_pos) if beta_plus else np.ones_like(d_pos)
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
            "content_digest": digest, "gain": _load_gain()}


def build_target(graph, item_ids, *, calibration: dict, seed: int = SEED,
                 rank: int = RANK) -> tuple[dict, dict]:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if calibration["item_ids"].shape != (n,) or not np.array_equal(calibration["item_ids"], item_ids):
        raise ValueError("calibration item mapping disagrees with graph")
    a = GW.motif_matrix(graph)[0]
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    gates = kernel_gates(calibration["curvatures"], calibration["gain"])
    kernel_adj = kernel_adjacency(a, calibration["curvatures"], calibration["raw"],
                                  calibration["block_scales"], gain=calibration["gain"])
    arrays, zero_diag_diag = ZD.build_arrays(kernel_adj, item_ids, seed=seed, rank=rank)
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
               "graph_sha256": GW.GRAPH_SHA256, "train_sha256": GW.TRAIN_SHA256,
               "items_sha256": GW.ITEMS_SHA256, "metadata_sha256": GW.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    # Diagnostics: both signed kernel factors and the final product.
    full, blocks = _edge_distances(a, calibration)
    fm, fc = _sigmas(full)
    c = calibration["curvatures"]
    pos = c > 0
    dpos = np.sqrt(np.maximum((blocks[:, pos] ** 2).sum(axis=1), 0.0))
    pm, pc = _sigmas(dpos) if pos.any() else (fm, fc)
    sigma_full, fb_full = _node_bandwidths(full, rows, cols, a.shape[0], 3, fm)
    sigma_pos, fb_pos = _node_bandwidths(dpos, rows, cols, a.shape[0], 3, pm)
    hyp = _hyp_kernel(full, gates["beta_minus"], _edge_sigma(sigma_full, rows, cols), fc / fm)
    sph = _sph_kernel(dpos, gates["beta_plus"], _edge_sigma(sigma_pos, rows, cols), pc / pm)
    identity = {
        "schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID,
        "target_path": str(repo_root().joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": calibration["sha256"],
        "curvatures": c.tolist(), "gain": float(calibration["gain"]),
        "beta_minus": gates["beta_minus"], "beta_plus": gates["beta_plus"],
        "sigma_fine": fm, "sigma_coarse": fc,
        "positive_sigma_fine": pm, "positive_sigma_coarse": pc,
        "sigma_full_q10": float(np.quantile(sigma_full, 0.10)),
        "sigma_full_q50": float(np.quantile(sigma_full, 0.50)),
        "sigma_full_q90": float(np.quantile(sigma_full, 0.90)),
        "sigma_full_mean": float(sigma_full.mean()),
        "sigma_pos_q10": float(np.quantile(sigma_pos, 0.10)),
        "sigma_pos_q50": float(np.quantile(sigma_pos, 0.50)),
        "sigma_pos_q90": float(np.quantile(sigma_pos, 0.90)),
        "sigma_pos_mean": float(sigma_pos.mean()),
        "fallback_share_full": float(fb_full),
        "fallback_share_pos": float(fb_pos),
        "rho_full": float(fc / fm), "rho_pos": float(pc / pm), "k": 3,
        "motif_edges": int(a.nnz),
        "kernel_hyp_min": float(hyp.min()), "kernel_hyp_max": float(hyp.max()),
        "kernel_sph_min": float(sph.min()), "kernel_sph_max": float(sph.max()),
        "kernel_sph_mean": float(sph.mean()),
        "kernel_weight_min": float((hyp * sph).min()),
        "kernel_weight_max": float((hyp * sph).max()),
        "kernel_weight_mean": float((hyp * sph).mean()),
        "graph_sha256": GW.GRAPH_SHA256, "train_sha256": GW.TRAIN_SHA256,
        "items_sha256": GW.ITEMS_SHA256, "metadata_sha256": GW.METADATA_SHA256,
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
