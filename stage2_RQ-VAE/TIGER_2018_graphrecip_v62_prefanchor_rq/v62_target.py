"""Issue #1167: hash-bound prefix-anchored L3 target container."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "genrec.issue1167.prefanchor_target/1"
TARGET_REL = ("results", "research", "issue1167", "target", "v62_prefanchor_coords.npz")
IDENTITY_REL = ("results", "research", "issue1167", "target", "target_identity.json")


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "stage2_RQ-VAE").is_dir() and (candidate / "results").is_dir():
            return candidate
    raise FileNotFoundError("repository root not found")


ROOT = _repo_root()


def _sha_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(value)).tobytes()).hexdigest()


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_digest(coords: np.ndarray, valid: np.ndarray, item_ids: np.ndarray,
                   anchor: np.ndarray, *, t0_sha: str, tk_sha: str, eta: float,
                   degree_rho: float, degree_spearman: float,
                   relative_target_norm: float, moved_fraction: float,
                   anchor_count: int, anchor_mass: float,
                   tail_moved_count: int, v61_moved_count: int,
                   v61_tail_intersection: int,
                   lambda_max: float = 0.0, lambda2: float = 0.0) -> str:
    h = hashlib.sha256()
    for label, value in (("coords", coords), ("valid", valid), ("item_ids", item_ids),
                         ("anchor", anchor)):
        a = np.ascontiguousarray(np.asarray(value))
        h.update(label.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    for label, value in (("t0_sha", t0_sha), ("tk_sha", tk_sha), ("eta", repr(float(eta))),
                         ("degree_rho", repr(float(degree_rho))),
                         ("degree_spearman", repr(float(degree_spearman))),
                         ("relative_target_norm", repr(float(relative_target_norm))),
                         ("moved_fraction", repr(float(moved_fraction))),
                         ("anchor_count", str(int(anchor_count))),
                         ("anchor_mass", repr(float(anchor_mass))),
                         ("tail_moved_count", str(int(tail_moved_count))),
                         ("v61_moved_count", str(int(v61_moved_count))),
                         ("v61_tail_intersection", str(int(v61_tail_intersection))),
                         ("lambda_max", repr(float(lambda_max))), ("lambda2", repr(float(lambda2)))):
        h.update(label.encode()); h.update(value.encode())
    return h.hexdigest()


def payload_from_result(result: dict, valid: np.ndarray, item_ids: np.ndarray,
                        *, v61_moved_count: int, v61_tail_intersection: int) -> tuple[dict, dict]:
    coords = np.asarray(result["T_v62"], dtype=np.float32).copy()
    valid = np.asarray(valid, dtype=np.uint8)
    item_ids = np.asarray(item_ids, dtype=np.int64)
    anchor = np.asarray(result["anchor_mask"], dtype=np.uint8).copy()
    coords[valid.astype(bool) == False] = 0.0
    tk_sha = _sha_array(coords)
    digest = content_digest(coords, valid, item_ids, anchor,
                            t0_sha=str(result["T0_sha256"]), tk_sha=tk_sha,
                            eta=float(result["eta"]),
                            degree_rho=float(result["degree_rho"]),
                            degree_spearman=float(result.get("degree_spearman", 0.0)),
                            relative_target_norm=float(result.get("relative_target_norm", 0.0)),
                            moved_fraction=float(result.get("moved_fraction", 0.0)),
                            anchor_count=int(anchor.sum()), anchor_mass=float(result["anchor_mass"]),
                            tail_moved_count=int(result.get("tail_moved_count", 0)),
                            v61_moved_count=int(v61_moved_count),
                            v61_tail_intersection=int(v61_tail_intersection),
                            lambda_max=float(result.get("lambda_max", 0.0)),
                            lambda2=float(result.get("lambda2", 0.0)))
    payload = {
        "coords": coords, "valid": valid, "item_ids": item_ids, "anchor_mask": anchor,
        "content_digest": np.asarray(digest),
        "T0_sha256": np.asarray(str(result["T0_sha256"])),
        "T_v62_sha256": np.asarray(tk_sha),
        "eta": np.asarray(float(result["eta"])),
        "degree_rho": np.asarray(float(result["degree_rho"])),
        "degree_spearman": np.asarray(float(result.get("degree_spearman", 0.0))),
        "relative_target_norm": np.asarray(float(result.get("relative_target_norm", 0.0))),
        "moved_fraction": np.asarray(float(result.get("moved_fraction", 0.0))),
        "anchor_count": np.asarray(int(anchor.sum())),
        "anchor_mass": np.asarray(float(result["anchor_mass"])),
        "tail_moved_count": np.asarray(int(result.get("tail_moved_count", 0))),
        "tail_moved_fraction": np.asarray(float(result.get("tail_moved_fraction", 0.0))),
        "tail_relative_target_norm": np.asarray(float(result.get("tail_relative_target_norm", result.get("relative_target_norm", 0.0)))),
        "v61_moved_count": np.asarray(int(v61_moved_count)),
        "v61_tail_intersection": np.asarray(int(v61_tail_intersection)),
        "lambda_max": np.asarray(float(result.get("lambda_max", 0.0))),
        "lambda2": np.asarray(float(result.get("lambda2", 0.0))),
        "zero_flow": np.asarray(bool(result["zero_flow"])),
    }
    identity = {
        "schema": SCHEMA, "coords_sha256": _sha_array(coords), "content_digest": digest,
        "valid": int(valid.sum()), "items": int(item_ids.size),
        "anchor_count": int(anchor.sum()), "tail_count": int((~anchor.astype(bool)).sum()),
        "anchor_mass": float(result["anchor_mass"]),
        "tail_moved_count": int(result.get("tail_moved_count", 0)),
        "tail_moved_fraction": float(result.get("tail_moved_fraction", 0.0)),
        "tail_relative_target_norm": float(result.get("tail_relative_target_norm", result.get("relative_target_norm", 0.0))),
        "v61_moved_count": int(v61_moved_count),
        "v61_tail_intersection": int(v61_tail_intersection),
        "T0_sha256": str(result["T0_sha256"]), "T_v62_sha256": str(tk_sha),
        "zero_flow": bool(result["zero_flow"]), "eta": float(result["eta"]),
        "degree_rho": float(result["degree_rho"]),
        "degree_spearman": float(result.get("degree_spearman", 0.0)),
        "edges": int(result["edges"]), "t": None if result["t"] is None else float(result["t"]),
        "lambda_max": float(result["lambda_max"]), "lambda2": float(result["lambda2"]),
        "relative_target_norm": float(result.get("relative_target_norm", 0.0)),
        "moved_fraction": float(result.get("moved_fraction", 0.0)),
        "weight_rule": str(result["weight_rule"]),
        "signed_curvature": bool(result["signed_curvature"]),
        "K": int(result["K"]), "tol": float(result["tol"]),
        "anchor_rule": str(result["anchor_rule"]),
        "training": False, "stage2": False, "stage3": False,
        "stage4": False, "r2": False,
    }
    return payload, identity


def payload_from_diffusion(result: dict, valid: np.ndarray, item_ids: np.ndarray,
                          *, v61_moved_count: int = 0,
                          v61_tail_intersection: int = 0) -> tuple[dict, dict]:
    """Compatibility wrapper for the generic target-building tests."""
    payload, identity = payload_from_result(
        result, valid, item_ids,
        v61_moved_count=int(v61_moved_count),
        v61_tail_intersection=int(v61_tail_intersection),
    )
    payload["T_kappa_sha256"] = payload["T_v62_sha256"]
    identity["T_kappa_sha256"] = identity["T_v62_sha256"]
    return payload, identity


class V62Target:
    REQUIRED = {"coords", "valid", "item_ids", "anchor_mask", "content_digest",
                "T0_sha256", "T_v62_sha256", "eta", "degree_rho", "degree_spearman",
                "relative_target_norm", "moved_fraction", "anchor_count", "anchor_mass",
                "tail_moved_count", "tail_moved_fraction", "tail_relative_target_norm",
                "v61_moved_count", "v61_tail_intersection",
                "lambda_max", "lambda2", "zero_flow"}

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else ROOT.joinpath(*TARGET_REL)
        if not self.path.is_file():
            raise FileNotFoundError("missing v62 target: " + str(self.path))
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("v62 target lacks " + ", ".join(sorted(missing)))
            self.coords = np.asarray(data["coords"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.anchor = np.asarray(data["anchor_mask"], dtype=bool)
            self.digest = str(data["content_digest"].item())
            self.t0_sha = str(data["T0_sha256"].item())
            self.tk_sha = str(data["T_v62_sha256"].item())
            self.eta = float(data["eta"].item())
            self.degree_rho = float(data["degree_rho"].item())
            self.degree_spearman = float(data["degree_spearman"].item())
            self.relative_target_norm = float(data["relative_target_norm"].item())
            self.moved_fraction = float(data["moved_fraction"].item())
            self.anchor_count = int(data["anchor_count"].item())
            self.anchor_mass = float(data["anchor_mass"].item())
            self.tail_moved_count = int(data["tail_moved_count"].item())
            self.tail_relative_target_norm = float(data["tail_relative_target_norm"].item())
            self.v61_moved_count = int(data["v61_moved_count"].item())
            self.v61_tail_intersection = int(data["v61_tail_intersection"].item())
            self.lambda_max = float(data["lambda_max"].item())
            self.lambda2 = float(data["lambda2"].item())
            self.zero_flow = bool(data["zero_flow"].item())
        if self.coords.ndim != 2 or self.coords.shape[1] != 32:
            raise ValueError("v62 target coords must be [items, 32]")
        if self.valid.shape != (self.coords.shape[0],) or self.item_ids.shape != self.valid.shape \
                or self.anchor.shape != self.valid.shape:
            raise ValueError("v62 target mask/item shape mismatch")
        if not np.array_equal(np.sort(self.item_ids), np.arange(len(self.item_ids), dtype=np.int64)):
            raise ValueError("v62 item ids must be contiguous")
        if np.any(self.coords[~self.valid] != 0.0):
            raise ValueError("invalid rows must be zero")
        if int(self.anchor.sum()) != self.anchor_count:
            raise ValueError("v62 anchor count mismatch")
        if self.v61_moved_count <= 0 or self.v61_tail_intersection <= 0:
            raise ValueError("v62 has an empty v61-moved tail intersection")
        expected = content_digest(self.coords, self.valid.astype(np.uint8), self.item_ids,
                                  self.anchor.astype(np.uint8), t0_sha=self.t0_sha,
                                  tk_sha=self.tk_sha, eta=self.eta, degree_rho=self.degree_rho,
                                  degree_spearman=self.degree_spearman,
                                  relative_target_norm=self.relative_target_norm,
                                  moved_fraction=self.moved_fraction,
                                  anchor_count=self.anchor_count, anchor_mass=self.anchor_mass,
                                  tail_moved_count=self.tail_moved_count,
                                  v61_moved_count=self.v61_moved_count,
                                  v61_tail_intersection=self.v61_tail_intersection,
                                  lambda_max=self.lambda_max, lambda2=self.lambda2)
        if expected != self.digest:
            raise ValueError("v62 target content digest mismatch")
        self.expected_digest = expected

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    @property
    def tail_moved_fraction(self) -> float:
        tail = int((~self.anchor).sum())
        return float(self.tail_moved_count / tail) if tail else 0.0

    def tensors(self, device):
        import torch
        return (torch.from_numpy(self.coords).to(device),
                torch.from_numpy(self.valid).to(device))

    def anchor_tensor(self, device):
        import torch
        return torch.from_numpy(self.anchor).to(device)


def load_identity(path=None) -> dict:
    path = Path(path) if path is not None else ROOT.joinpath(*IDENTITY_REL)
    identity = json.loads(path.read_text())
    target = Path(identity["target_path"])
    if _sha_file(target) != identity["target_sha256"]:
        raise ValueError("v62 target sha mismatch")
    return identity
