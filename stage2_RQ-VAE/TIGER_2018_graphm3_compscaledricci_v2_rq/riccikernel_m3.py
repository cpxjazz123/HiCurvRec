"""Issue #593: CompScaledRicciRQ v2 signed Ricci diffusion target.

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
import compscaled as CS
import graphm3 as GM3
motif_matrix = GM3.triangle_adjacency

RANK = 32
SEED = 42
SECOND_ORDER = 0.5
CMAX = 0.8
CALIBRATION_REL = ("results", "research", "issue572", "motif_tri_curvdiff2_coords.npz")
CALIBRATION_STATS_REL = ("results", "research", "issue572", "curvdiff_m3_stats.json")
TARGET_REL = ("results", "research", "issue593", "graphm3_compscaledricci_v2_coords.npz")
IDENTITY_REL = ("results", "research", "issue593", "graphm3_v2_target_identity.json")
TARGET_SHA256 = "5e29317e9488c57f587f97619f4f83b09042dfbce59294b32f19b0aa749edaba"
TARGET_SCHEMA = "genrec.issue593.graphm3_compscaledricci_v2_coords/1"
TARGET_RULE_ID = "curvature_gain.compscaled_signed_ricci.v2"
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
    c_minus = float(np.max(np.maximum(0.0, -c)))
    c_plus = float(np.max(np.maximum(0.0, c)))
    negative = 2.0 * c_minus
    positive = float(gain) * c_plus
    beta_comp = 2.0 * max(0.0, c_plus - 2.0 * c_minus)
    tau_comp = 1.0 / (1.0 + 2.0 * c_plus)
    return {"curvatures": c, "gain": float(gain), "beta_minus": negative,
            "beta_plus": positive, "beta_comp": beta_comp, "tau_comp": tau_comp,
            "c_minus": c_minus, "c_plus": c_plus}


def _sigmas(d: np.ndarray) -> tuple[float, float]:
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all() or np.any(d < 0) or not len(d):
        raise ValueError("distances must be finite, non-negative and non-empty")
    fine = float(np.quantile(d, 0.25))
    coarse = float(np.quantile(d, 0.50))
    if fine <= 0 or fine > coarse:
        raise ValueError("invalid geodesic distance quantiles")
    return fine, coarse


def _exp_pair(d, sigmas: tuple[float, float], multiplier: float = 1.0) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    fine, coarse = float(sigmas[0]), float(sigmas[1])
    e_coarse = np.maximum(-multiplier * d * d / (2.0 * coarse * coarse), MAX_EXPONENT)
    e_fine = np.maximum(-multiplier * d * d / (2.0 * fine * fine), MAX_EXPONENT)
    return 0.5 * np.exp(e_coarse) + 0.5 * np.exp(e_fine)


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
                     beta_comp: float | None = None, tau_comp: float | None = None,
                     sigmas: tuple[float, float] | None = None,
                     positive_sigmas: tuple[float, float] | None = None,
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
    beta_comp = gates["beta_comp"] if beta_comp is None else float(beta_comp)
    tau_comp = gates["tau_comp"] if tau_comp is None else float(tau_comp)
    if beta_minus == 0.0 and beta_plus == 0.0 and beta_comp == 0.0:
        return a.copy()
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    if not len(rows):
        return a.copy()
    full, blocks = _edge_distances(a, {"raw": y, "curvatures": c, "block_scales": st})
    if sigmas is None:
        sigmas = _sigmas(full)
    positive_mask = c > 0
    d_pos = np.sqrt(np.maximum((blocks[:, positive_mask] ** 2).sum(axis=1), 0.0))
    if (beta_plus or beta_comp) and positive_mask.any():
        if positive_sigmas is None:
            positive_sigmas = _sigmas(d_pos)
    elif positive_sigmas is None:
        positive_sigmas = (1.0, 1.0)
    hyp = _kernel_pair(full, beta_minus, sigmas, lower_one=False)
    comp = tau_comp + (1.0 - tau_comp) * _exp_pair(
        d_pos, positive_sigmas, beta_comp)
    sph = _kernel_pair(d_pos, beta_plus, positive_sigmas, lower_one=True)
    weights = hyp * comp * sph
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
    a = GM3.triangle_adjacency(graph).tocsr()
    a.sort_indices()
    gates = kernel_gates(calibration["curvatures"], calibration["gain"])
    kernel_adj = kernel_adjacency(a, calibration["curvatures"], calibration["raw"],
                                  calibration["block_scales"], gain=calibration["gain"])
    arrays, zero_diag_diag = CS.build_arrays(kernel_adj, item_ids, seed=seed, rank=rank)
    scalars = {"seed": int(seed), "rank": int(rank), "second_order": float(SECOND_ORDER),
               "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
               "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    arrays.update(scalars)
    # Diagnostics: both signed kernel factors and the final product.
    rows = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    cols = np.asarray(a.indices, dtype=np.int64)
    full, blocks = _edge_distances(a, calibration)
    fm, fc = _sigmas(full)
    c = calibration["curvatures"]
    pos = c > 0
    dpos = np.sqrt(np.maximum((blocks[:, pos] ** 2).sum(axis=1), 0.0))
    pm, pc = _sigmas(dpos) if (gates["beta_plus"] or gates["beta_comp"]) else (1.0, 1.0)
    hyp = _kernel_pair(full, gates["beta_minus"], (fm, fc), lower_one=False)
    comp = gates["tau_comp"] + (1.0 - gates["tau_comp"]) * _exp_pair(
        dpos, (pm, pc), gates["beta_comp"])
    sph = _kernel_pair(dpos, gates["beta_plus"], (pm, pc), lower_one=True)
    offdiag = rows != cols
    weights_off = (hyp * comp * sph)[offdiag]
    a_csr = a.tocsr(); a_csr.sort_indices()
    a_keys = rows.astype(np.int64) * n + cols
    order = np.argsort(a_keys); sorted_keys = a_keys[order]
    krows = np.repeat(np.arange(n, dtype=np.int64), np.diff(kernel_adj.indptr))
    kkeys = krows * n + np.asarray(kernel_adj.indices, dtype=np.int64)
    pos = np.searchsorted(sorted_keys, kkeys)
    if not np.array_equal(sorted_keys[pos], kkeys):
        raise ValueError("kernel adjacency pattern differs from the motif adjacency")
    ratio = np.asarray(kernel_adj.data, dtype=np.float64) / np.asarray(a.data, dtype=np.float64)[order[pos]]
    if not (np.allclose(weights_off.min(), ratio.min(), atol=1e-12, rtol=0)
            and np.allclose(weights_off.max(), ratio.max(), atol=1e-12, rtol=0)
            and np.allclose(weights_off.mean(), ratio.mean(), atol=1e-12, rtol=0)):
        raise ValueError("kernel weight diagnostics disagree with the built adjacency")
    identity = {
        "schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID,
        "target_path": str(repo_root().joinpath(*TARGET_REL)),
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": calibration["sha256"],
        "curvatures": c.tolist(), "gain": float(calibration["gain"]),
        "beta_minus": gates["beta_minus"], "beta_plus": gates["beta_plus"],
        "beta_comp": gates["beta_comp"], "tau_comp": gates["tau_comp"],
        "kernel_comp_min": float(comp.min()), "kernel_comp_max": float(comp.max()),
        "sigma_fine": fm, "sigma_coarse": fc,
        "positive_sigma_fine": pm, "positive_sigma_coarse": pc,
        "motif_edges": int(a.nnz),
        "kernel_hyp_min": float(hyp.min()), "kernel_hyp_max": float(hyp.max()),
        "kernel_sph_min": float(sph.min()), "kernel_sph_max": float(sph.max()),
        "kernel_weight_min": float(weights_off.min()),
        "kernel_weight_max": float(weights_off.max()),
        "kernel_weight_mean": float(weights_off.mean()),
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
