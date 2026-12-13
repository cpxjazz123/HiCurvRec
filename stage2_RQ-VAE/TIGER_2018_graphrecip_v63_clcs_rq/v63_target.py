"""Issue #1177: hash-bound v63 CLCS target container.

T63 is a per-(L1,L2)-cell permutation of the frozen Phase-1 target T0.  The
curvature-diffused T_kappa is used only to define the permutation order; it is
never used as a selection-distance addend.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import v63_operator as OP

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found above v63_target.py")


ROOT = _repo_root()
TARGET_REL = ("results", "research", "issue1177", "target", "v63_t63_coords.npz")
IDENTITY_REL = ("results", "research", "issue1177", "target", "target_identity.json")
PHASE1_TARGET = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
PHASE1_SID = ROOT / ("results/stage2_RQ-VAE/_runs/"
                     "stage2_e470cad7baa2487290563e27dc69d40d/"
                     "TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json")
FORWARD = ROOT / "assets/behavior_graph_2018/forward.npz"
PHASE1_TARGET_SHA = "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23"
PHASE1_SID_SHA = "221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0"
FORWARD_SHA = "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path) -> str:
    return _sha_bytes(Path(path).read_bytes())


def _sha_array(a) -> str:
    return _sha_bytes(np.ascontiguousarray(np.asarray(a)).tobytes())


def load_forward():
    if _sha_file(FORWARD) != FORWARD_SHA:
        raise ValueError("forward graph sha256 mismatch")
    with np.load(FORWARD, allow_pickle=False) as z:
        b = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    b = b.astype(np.float64)
    b.data = np.ones_like(b.data)
    b.setdiag(0.0)
    b.eliminate_zeros()
    a = b.multiply(b.T).tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    return a


def load_phase1():
    if _sha_file(PHASE1_TARGET) != PHASE1_TARGET_SHA:
        raise ValueError("Phase-1 target sha256 mismatch")
    with np.load(PHASE1_TARGET, allow_pickle=False) as z:
        t0 = np.asarray(z["coords"], dtype=np.float64)
        valid = np.asarray(z["valid"], dtype=bool)
        item_ids = np.asarray(z["item_ids"], dtype=np.int64)
    if _sha_file(PHASE1_SID) != PHASE1_SID_SHA:
        raise ValueError("Phase-1 SID sha256 mismatch")
    payload = json.loads(PHASE1_SID.read_text())
    sid = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    return t0, valid, item_ids, sid


def build_target(*, kappa_override=None, eta=None) -> tuple[dict, dict]:
    t0, valid, item_ids, sid = load_phase1()
    t0 = np.asarray(t0, dtype=np.float64).copy()
    t0[~valid] = 0.0
    graph = load_forward()
    t_kappa, k_meta = OP.curvature_diffused_target(
        graph, t0, kappa_override=kappa_override, eta=eta)
    t63, p_meta = OP.prefix_cell_permutation(t0, t_kappa, sid[:, :2], valid)
    t63 = np.asarray(t63, dtype=np.float64).copy()
    t_kappa = np.asarray(t_kappa, dtype=np.float64).copy()
    t63[~valid] = 0.0
    t_kappa[~valid] = 0.0
    moved = np.any(np.abs(t63 - t0) > 1e-12, axis=1)
    rel = float(np.linalg.norm(t63 - t0) / max(float(np.linalg.norm(t0)), 1e-30))
    arrays = {
        "coords": t63.astype(np.float64),
        "T0": t0.astype(np.float64),
        "T_kappa": t_kappa.astype(np.float64),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
        "phase_tokens": sid[:, :3].astype(np.int64),
    }
    digest = _sha_array(np.concatenate([
        np.ascontiguousarray(arrays["coords"]).view(np.uint8).ravel(),
        np.ascontiguousarray(arrays["valid"]).view(np.uint8).ravel(),
        np.ascontiguousarray(arrays["item_ids"]).view(np.uint8).ravel(),
        np.ascontiguousarray(arrays["phase_tokens"]).view(np.uint8).ravel(),
    ]))
    identity = {
        "schema": "genrec.issue1177.v63_target/1",
        "target_digest": digest,
        "coords_sha256": _sha_array(arrays["coords"]),
        "T0_sha256": _sha_array(arrays["T0"]),
        "T_kappa_sha256": _sha_array(arrays["T_kappa"]),
        "valid": int(valid.sum()),
        "items": int(len(t0)),
        "moved_rows": int(moved.sum()),
        "relative_norm": rel,
        "T_kappa_moved_rows": int(np.any(np.abs(t_kappa - t0) > 1e-12, axis=1).sum()),
        "cells": int(p_meta["cells"]),
        "permutation_moved_rows": int(p_meta["moved_rows"]),
        "eta": float(k_meta["eta"]),
        "lambda_max_zero": float(k_meta.get("lambda_max_zero", 0.0)),
        "lambda_max_curvature": float(k_meta.get("lambda_max_curvature", 0.0)),
        "lambda_max_upper": float(k_meta.get("lambda_max_upper", 2.0)),
        "zero_flow": bool(k_meta["zero_flow"]),
        "phase1_target_sha256": PHASE1_TARGET_SHA,
        "phase1_sid_sha256": PHASE1_SID_SHA,
        "forward_sha256": FORWARD_SHA,
        "training": False,
        "stage2": False,
        "stage3": False,
        "stage4": False,
        "r2": False,
    }
    return arrays, identity


def save_target(arrays: dict, identity: dict, *, target_path=None, identity_path=None):
    target_path = Path(target_path) if target_path is not None else ROOT.joinpath(*TARGET_REL)
    identity_path = Path(identity_path) if identity_path is not None else ROOT.joinpath(*IDENTITY_REL)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**arrays, "content_digest": np.asarray(identity["target_digest"])}
    np.savez(target_path, **payload)
    identity = dict(identity)
    try:
        identity["target_path"] = str(target_path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        identity["target_path"] = str(target_path)
    identity["target_sha256"] = _sha_file(target_path)
    identity_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    return target_path, identity_path


def load_identity(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL)
    identity = json.loads(Path(path).read_text())
    target = Path(identity["target_path"])
    if not target.is_absolute():
        target = ROOT / target
    if _sha_file(target) != identity["target_sha256"]:
        raise ValueError("v63 target sha256 mismatch")
    return identity


class V63Target:
    REQUIRED = {"coords", "T0", "T_kappa", "valid", "item_ids", "phase_tokens", "content_digest"}

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else ROOT.joinpath(*TARGET_REL)
        if not self.path.is_file():
            raise FileNotFoundError("missing v63 target: " + str(self.path))
        with np.load(self.path, allow_pickle=False) as z:
            missing = self.REQUIRED.difference(z.files)
            if missing:
                raise ValueError("v63 target lacks " + ", ".join(sorted(missing)))
            self.coords = np.asarray(z["coords"], dtype=np.float32)
            self.T0 = np.asarray(z["T0"], dtype=np.float32)
            self.T_kappa = np.asarray(z["T_kappa"], dtype=np.float32)
            self.valid = np.asarray(z["valid"], dtype=bool)
            self.item_ids = np.asarray(z["item_ids"], dtype=np.int64)
            self.phase_tokens = np.asarray(z["phase_tokens"], dtype=np.int64)
            self.digest = str(z["content_digest"].item())
        if self.coords.shape != self.T0.shape or self.coords.shape != self.T_kappa.shape:
            raise ValueError("v63 target coordinate shapes disagree")
        if self.coords.ndim != 2 or self.coords.shape[1] != 32:
            raise ValueError("v63 target must be [items, 32]")
        if self.valid.shape != (len(self.coords),) or self.item_ids.shape != self.valid.shape:
            raise ValueError("v63 target mask shape mismatch")
        if np.any(self.coords[~self.valid] != 0.0):
            raise ValueError("invalid rows must be zero")
        try:
            ident = load_identity()
        except Exception:
            ident = {}
        self.tk_sha = str(ident.get("T_kappa_sha256", self.digest))
        self.t0_sha = str(ident.get("T0_sha256", ""))
        self.eta = float(ident.get("eta", 0.0))
        self.degree_rho = float(ident.get("degree_rho", 0.0))
        self.degree_spearman = float(ident.get("degree_spearman", 0.0))
        self.zero_flow = bool(ident.get("zero_flow", False))

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    seed = 42
    rank = 32
    second_order = 0.0

    @property
    def coverage(self):
        return float(self.valid.mean())

    def tensors(self, device):
        import torch
        return torch.from_numpy(self.coords.copy()).to(device), torch.from_numpy(self.valid.copy()).to(device)

    def phase_tokens(self, device=None):
        import torch
        t = torch.from_numpy(self.phase_tokens.copy())
        return t.to(device) if device is not None else t


if __name__ == "__main__":
    arrays, identity = build_target()
    target, idpath = save_target(arrays, identity)
    print(json.dumps({"target": str(target), "identity": str(idpath), **identity}, indent=2))
