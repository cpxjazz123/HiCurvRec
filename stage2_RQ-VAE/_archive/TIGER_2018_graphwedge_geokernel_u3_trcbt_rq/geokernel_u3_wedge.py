"""Issue #1042 U3 TR-CBT wrapper for wedge: scale the frozen target blocks only."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np

import trcbt

CALIBRATION_REL = ('results', 'research', 'issue572', 'motif_wedge_curvdiff_coords.npz')
FROZEN_REL = ('results', 'research', 'issue501', 'motif_wedge_coords.npz')
TARGET_REL = ("results", "research", "issue1043", "wedge_trcbt_target.npz")
IDENTITY_REL = ("results", "research", "issue1043", "wedge_trcbt_identity.json")


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("no repository root above this tree")


ROOT = repo_root()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen() -> dict:
    path = ROOT.joinpath(*FROZEN_REL)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def build_target():
    frozen_path = ROOT.joinpath(*FROZEN_REL)
    calibration_path = ROOT.joinpath(*CALIBRATION_REL)
    frozen = load_frozen()
    with np.load(calibration_path, allow_pickle=False) as data:
        curvatures = data["curvatures"]
    payload = trcbt.build_arrays(frozen, curvatures)
    degenerate = trcbt.is_degenerate(curvatures)
    log_s, s_vector, alpha, _ = trcbt.trust_region_scales(frozen, curvatures)
    orth = trcbt.orthogonal_procrustes(payload["coords"], frozen["coords"], frozen["valid"])
    raw_delta = trcbt.raw_delta(payload["coords"], frozen["coords"], frozen["valid"])
    target_path = ROOT.joinpath(*TARGET_REL)
    identity_path = ROOT.joinpath(*IDENTITY_REL)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    trcbt.save_arrays(target_path, payload)
    identity = {
        "schema": "genrec.issue1042.trcbt/1",
        "rule_id": trcbt.RULE_ID,
        "motif": "wedge",
        "degenerate": bool(degenerate),
        "constants": {"C0": trcbt.C0, "gamma": trcbt.GAMMA, "L_MAX": trcbt.L_MAX,
                       "EPS": trcbt.EPS},
        "kappa": trcbt.kappa(curvatures),
        "log_s": [float(v) for v in log_s],
        "s": [float(v) for v in s_vector],
        "trust_region_alpha": float(alpha),
        "calibration_path": str(calibration_path),
        "calibration_sha256": _sha256(calibration_path),
        "frozen_target_path": str(frozen_path),
        "frozen_target_sha256": _sha256(frozen_path),
        "target_path": str(target_path),
        "target_sha256": _sha256(target_path),
        "target_digest": str(payload["content_digest"]),
        "procrustes_vs_frozen": float(orth),
        "orthogonal_procrustes": float(orth),
        "full_procrustes": trcbt.full_procrustes(
            payload["coords"], frozen["coords"], frozen["valid"]),
        "raw_delta": float(raw_delta),
        "sum_log_s": float(sum(log_s)),
        "distinct_scales": int(len(np.unique(np.round(s_vector, 12)))),
    }
    identity_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return identity


def load_identity() -> dict:
    identity_path = ROOT.joinpath(*IDENTITY_REL)
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    target_path = Path(identity["target_path"])
    if _sha256(target_path) != identity["target_sha256"]:
        raise ValueError("trcbt target sha mismatch")
    return identity
