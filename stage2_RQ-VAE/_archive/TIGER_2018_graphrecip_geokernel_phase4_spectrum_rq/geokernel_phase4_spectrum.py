"""Issue #1025 Phase 4: spectral split target (top-k frozen, residual v23)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import graphcoord as GC

TOP_K = 8
RANK = 32
SEED = 42
T0_REL = ('results', 'research', 'issue956', 'graphrecip_k64_base_coords.npz')
TK_REL = ("results","research","issue1027","recip_tk_gain.npz")
TARGET_REL = ("results","research","issue1025","recip_phase4_coords.npz")
IDENTITY_REL = ("results","research","issue1025","recip_phase4_identity.json")
TARGET_SCHEMA = "genrec.issue1025.phase4_spectrum_recip/1"
TARGET_RULE_ID = "phase4.spectrum.top8_plus_residual_v23"

def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "stage2_RQ-VAE").is_dir():
            return parent
    raise RuntimeError("repository root not found")

ROOT = repo_root()

def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}

def frozen_arrays() -> dict:
    return _load(ROOT.joinpath(*T0_REL))

def build_target(graph, item_ids, *, calibration=None, seed: int = SEED,
                 rank: int = RANK, gain: float | None = None):
    ids = np.asarray(item_ids, dtype=np.int64)
    n = int(graph.shape[0])
    if ids.shape != (n,):
        raise ValueError("item ids do not match the graph")
    t0 = frozen_arrays()
    if not np.array_equal(np.asarray(t0["item_ids"], dtype=np.int64), ids):
        raise ValueError("frozen target item ids differ")
    if calibration is not None and not np.array_equal(
            np.asarray(calibration["item_ids"], dtype=np.int64), ids):
        raise ValueError("calibration item ids differ")
    if gain in (None, 0.0):
        arrays = dict(t0)
        identity = {"schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID + ".g0",
                     "target_path": str(ROOT.joinpath(*TARGET_REL)),
                     "gain": 0.0, "top_k": TOP_K, "seed": int(seed), "rank": int(rank),
                     "kernel_active": False, "kernel_weight_all_one": True,
                     "target_digest": str(arrays["content_digest"].item())}
        return arrays, identity
    tk_path = ROOT.joinpath(*TK_REL)
    tk = _load(tk_path)
    if not np.array_equal(np.asarray(tk["item_ids"], dtype=np.int64), ids):
        raise ValueError("v23 target item ids differ")
    if "gain" not in tk:
        raise ValueError("calibrated Tk gain is missing; issue #1027 forbids a fixed gain")
    tk_gain = float(np.asarray(tk["gain"]).item())
    if "tk_native_valid" not in tk:
        raise ValueError("Tk native valid mask is missing; issue #1027 requires it")
    tk_valid = np.asarray(tk["tk_native_valid"], dtype=bool)
    fallback_rows = int(np.asarray(tk["fallback_rows"]).item()) if "fallback_rows" in tk else 0
    valid = np.asarray(t0["valid"], dtype=bool)
    valid_mask_forced = not np.array_equal(valid, tk_valid)
    raw0 = np.asarray(t0["raw"], dtype=np.float64)
    rawk = np.asarray(tk["raw"], dtype=np.float64)
    if raw0.shape != rawk.shape:
        raise ValueError("raw target shapes differ")
    u, s, _ = np.linalg.svd(raw0, full_matrices=False)
    k = int(TOP_K)
    basis = u[:, :k]
    projected = basis @ (basis.T @ raw0)
    residual = rawk - basis @ (basis.T @ rawk)
    new_raw = projected + residual
    coords, mu, sd = GC.standardize(new_raw, valid)
    arrays = {"raw": new_raw.astype(np.float32), "coords": coords.astype(np.float32),
               "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
               "valid": valid.astype(np.uint8), "item_ids": ids.astype(np.int64)}
    # The Phase 1 target classes read these frozen scalars back; carry them over so
    # the same-target lineage keeps every provenance field (issue #1029 entry check).
    for key, value in t0.items():
        if key not in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest"):
            arrays[key] = value
    # content_digest must follow the Phase 1 convention so the Phase 1 target
    # classes (GraphTarget/RecipTarget) validate it; Phase 4 provenance lives in
    # the identity JSON instead of inside the digest scalars.
    digest_scalars = {"seed": int(arrays["seed"]), "rank": int(arrays["rank"]),
                      "second_order": float(arrays["second_order"]),
                      "graph_sha256": str(arrays["graph_sha256"]),
                      "train_sha256": str(arrays["train_sha256"]),
                      "items_sha256": str(arrays["items_sha256"]),
                      "metadata_sha256": str(arrays["metadata_sha256"])}
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, digest_scalars))
    scalars = {"seed": int(seed), "rank": int(rank), "top_k": k,
               "t0_sha256": _sha(ROOT.joinpath(*T0_REL)), "tk_sha256": _sha(tk_path),
               "t0_digest": str(t0["content_digest"].item()),
               "tk_digest": str(tk["content_digest"].item()) if "content_digest" in tk else None,
               "valid_nodes": int(valid.sum())}
    arrays.update(scalars)
    identity = {"schema": TARGET_SCHEMA, "rule_id": TARGET_RULE_ID,
                 "target_path": str(ROOT.joinpath(*TARGET_REL)),
                 "t0_path": str(ROOT.joinpath(*T0_REL)), "tk_path": str(tk_path),
                 "top_k": k, "seed": int(seed), "rank": int(rank),
                 "valid": int(valid.sum()), "kernel_active": True,
                 "tk_gain": tk_gain, "tk_gain_source": "phase3_calibration",
                 "fallback_rows": fallback_rows,
                 "tk_valid_native": int(tk_valid.sum()),
                 "valid_mask_forced": bool(valid_mask_forced),
                 "singular_values_top10": [float(x) for x in s[:10]],
                 "projected_frobenius": float(np.linalg.norm(projected)),
                 "residual_frobenius": float(np.linalg.norm(residual)),
                 "target_digest": str(arrays["content_digest"].item())}
    return arrays, identity

def save_target(arrays, identity, target_path=None, identity_path=None):
    target = Path(target_path) if target_path else ROOT.joinpath(*TARGET_REL)
    ident = Path(identity_path) if identity_path else ROOT.joinpath(*IDENTITY_REL)
    target.parent.mkdir(parents=True, exist_ok=True); ident.parent.mkdir(parents=True, exist_ok=True)
    GC.save_arrays(target, arrays)
    identity = dict(identity)
    identity["target_path"] = str(target)
    identity["target_sha256"] = _sha(target)
    identity["target_digest"] = str(np.asarray(arrays["content_digest"]).item())
    ident.write_text(json.dumps(identity, indent=2) + "\n")
    return target, ident

def load_identity(path=None):
    p = Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL)
    return json.loads(p.read_text())
