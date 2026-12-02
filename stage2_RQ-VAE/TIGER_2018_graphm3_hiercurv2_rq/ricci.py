"""Issue #522: motif Forman-Ricci curvature target and hierarchical Gyro-Linear.

The discrete curvature anchor is computed from the binary triangle-motif
skeleton ``G = (A_triangle > 0)`` of the frozen training graph:

    F~(u,v) = (4 - d_u - d_v + 3 * tri_G(u,v)) / (d_u + d_v)
    kappa_i = mean_{v in N_G(i)} F~(i,v)

and robustly standardized on valid nodes (median / 1.4826*MAD, then
``0.25*tanh``).  ``HierCurvField`` predicts a per-sample prefix curvature
``c12 = cmax*tanh(alpha0 + W_kappa @ z)`` and a global L3 curvature
``c3 = cmax*tanh(alpha3)``; ``HierGyroLinear`` splits the latent into
``z12 = q1+q2`` and ``q3`` and evaluates two scaled Gyro-Linear maps with the
same weight matrix.  At cold or zero curvature the map is bitwise
``F.linear(z12+q3)``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

import gyrocurv as GY

CMAX_DEFAULT = 0.5
TAU12 = 0.20
TAU3 = 0.10
LAMBDA_RICCI = 0.1
RICCI_DELTA = 0.1
PARTS = 4
SUB_DIM = 8
DIM = PARTS * SUB_DIM
RICCI_REL = ("results", "research", "issue522", "motif_tri_ricci.npz")
RICCI_SCHEMA = "genrec.issue522.motif_tri_ricci/1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest_arrays(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def forman_ricci(adjacency, item_ids) -> dict:
    """Node-averaged augmented Forman-Ricci curvature of the motif skeleton."""
    a = sparse.csr_matrix(adjacency)
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(a.shape[0])
    if item_ids.shape != (n,):
        raise ValueError("item ids must cover every graph node")
    graph = (a > 0).astype(np.float64)
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    if (graph - graph.T).nnz != 0:
        raise ValueError("motif skeleton must be symmetric")
    degree = np.asarray(graph.sum(axis=1)).ravel().astype(np.int64)
    two_hop = (graph @ graph).tocsr()
    rows, cols = graph.nonzero()
    fu = np.zeros(rows.shape, dtype=np.float64)
    for index, (u, v) in enumerate(zip(rows, cols)):
        du, dv = int(degree[u]), int(degree[v])
        if du + dv == 0:
            continue
        triangles = int(two_hop[u, v])
        fu[index] = (4.0 - du - dv + 3.0 * triangles) / float(du + dv)
    per_node_sum = np.zeros(n, dtype=np.float64)
    np.add.at(per_node_sum, rows, fu)
    kappa = np.zeros(n, dtype=np.float64)
    positive = degree > 0
    kappa[positive] = per_node_sum[positive] / degree[positive]
    return {"kappa_raw": kappa, "degree": degree, "triangle_edges": fu,
            "rows": rows, "cols": cols}


def standardize(kappa: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    kappa = np.asarray(kappa, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if kappa.shape != valid.shape:
        raise ValueError("kappa/valid shape mismatch")
    target = np.zeros_like(kappa)
    if not bool(valid.any()):
        return target, {"median": 0.0, "mad": 0.0}
    values = kappa[valid]
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = max(1.4826 * mad, 1e-6)
    target[valid] = 0.25 * np.tanh((values - median) / scale)
    return target, {"median": median, "mad": mad, "scale": scale}


def build_arrays(adjacency, item_ids, target_valid, graph_sha256: str,
                 motif_sha256: str) -> dict:
    stat = forman_ricci(adjacency, item_ids)
    valid = (np.asarray(stat["degree"]) > 0) & np.asarray(target_valid, dtype=bool)
    target, robust = standardize(stat["kappa_raw"], valid)
    arrays = {
        "kappa_target": target.astype(np.float32),
        "kappa_raw": np.asarray(stat["kappa_raw"], dtype=np.float32),
        "degree": np.asarray(stat["degree"], dtype=np.int64),
        "valid": valid.astype(np.uint8),
        "item_ids": np.asarray(item_ids, dtype=np.int64),
    }
    scalars = {"median": robust["median"], "mad": robust["mad"],
               "scale": robust["scale"], "graph_sha256": graph_sha256,
               "motif_sha256": motif_sha256}
    arrays["content_digest"] = np.asarray(_digest_arrays(arrays))
    payload = {**arrays}
    for key, value in scalars.items():
        payload[key] = np.asarray(str(value) if key.endswith("sha256") else float(value))
    return payload


def save_target(path: Path | str, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)
    return path


class RicciTarget:
    REQUIRED = {"kappa_target", "kappa_raw", "degree", "valid", "item_ids",
                "content_digest", "graph_sha256", "motif_sha256",
                "median", "mad", "scale"}

    def __init__(self, path: Path | str | None = None, *, graph_sha256: str,
                 motif_sha256: str):
        self.path = Path(path) if path is not None else Path.cwd().joinpath(*RICCI_REL)
        if not self.path.is_file():
            raise FileNotFoundError("missing Ricci target: " + str(self.path))
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("Ricci target lacks " + ", ".join(sorted(missing)))
            self.kappa = np.asarray(data["kappa_target"], dtype=np.float32)
            self.raw = np.asarray(data["kappa_raw"], dtype=np.float32)
            self.degree = np.asarray(data["degree"], dtype=np.int64)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            hashes = {key: str(data[key].item()) for key in ("graph_sha256", "motif_sha256")}
            self.stats = {key: float(data[key].item()) for key in ("median", "mad", "scale")}
        if hashes != {"graph_sha256": graph_sha256, "motif_sha256": motif_sha256}:
            raise ValueError("Ricci target input hashes disagree")
        arrays = {"kappa_target": self.kappa, "kappa_raw": self.raw,
                  "degree": self.degree, "valid": self.valid.astype(np.uint8),
                  "item_ids": self.item_ids}
        if _digest_arrays(arrays) != self.digest:
            raise ValueError("Ricci target content digest mismatch")
        if self.kappa.shape != self.valid.shape or self.degree.shape != self.valid.shape:
            raise ValueError("Ricci target array shape mismatch")

    def tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.from_numpy(self.kappa).to(device),
                torch.from_numpy(self.valid).to(device))


class HierCurvField(nn.Module):
    """136 parameters: alpha0(4) + W_kappa(4x32) + alpha3(4)."""

    def __init__(self, cmax: float = CMAX_DEFAULT):
        super().__init__()
        self.cmax = float(cmax)
        self.alpha0 = nn.Parameter(torch.zeros(PARTS))
        self.w_kappa = nn.Parameter(torch.zeros(PARTS, DIM))
        self.alpha3 = nn.Parameter(torch.zeros(PARTS))

    def prefix_curvatures(self, z: torch.Tensor) -> torch.Tensor:
        logits = self.alpha0.unsqueeze(0) + z @ self.w_kappa.t()
        return self.cmax * torch.tanh(logits)

    def level3_curvatures(self) -> torch.Tensor:
        return self.cmax * torch.tanh(self.alpha3)

    def zero(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros_like(self.alpha0), torch.zeros_like(self.alpha3)


def _split_curvature(c: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    c = c.to(dtype=like.dtype, device=like.device)
    if c.dim() == 1:
        return c.unsqueeze(0).expand(like.shape[0], -1)
    return c


class HierGyroLinear(nn.Module):
    """Two scaled Gyro-Linear maps sharing one weight matrix and bias."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        if int(in_features) % PARTS != 0:
            raise ValueError(f"HierGyroLinear needs an input divisible by {PARTS}")
        self.in_features = int(in_features)
        self.sub_dim = self.in_features // PARTS
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.empty(self.out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        bound = 1.0 / np.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound)

    def _gyro(self, z: torch.Tensor, c: torch.Tensor, tau: float) -> torch.Tensor:
        c = _split_curvature(c, z)
        output = z.new_zeros(z.shape[0], self.out_features)
        for part in range(PARTS):
            w = self.weight[:, part * self.sub_dim:(part + 1) * self.sub_dim]
            w_norm = GY.safe_norm(w, keepdim=True)
            w_unit = w / w_norm.clamp_min(GY.TINY)
            z_bar = z[:, part * self.sub_dim:(part + 1) * self.sub_dim] / tau
            distance = GY.signed_geodesic(z_bar, w_unit, c[:, part].unsqueeze(-1))
            output = output + tau * w_norm.squeeze(-1) * distance
        return output

    def forward(self, z12: torch.Tensor, q3: torch.Tensor,
                c12: torch.Tensor | None, c3: torch.Tensor | None,
                cold_curvature: bool = True) -> torch.Tensor:
        if cold_curvature:
            return F.linear(z12 + q3, self.weight, self.bias)
        zeros12 = self.weight.new_zeros(z12.shape[0], PARTS)
        zeros3 = self.weight.new_zeros(PARTS)
        c12 = zeros12 if c12 is None else c12
        c3 = zeros3 if c3 is None else c3
        return self._gyro(z12, c12, TAU12) + self._gyro(q3, c3, TAU3) + self.bias


def hier_graph_loss(head: nn.Module, z12: torch.Tensor, q3: torch.Tensor,
                    target: torch.Tensor, valid: torch.Tensor,
                    c12: torch.Tensor, c3: torch.Tensor, *,
                    cold_curvature: bool, weight: float = 1.0,
                    delta: float = 1.0) -> torch.Tensor:
    """Motif-coordinate readout loss. ``cold_curvature`` is mandatory: a silent
    default previously left the readout permanently Euclidean (#523)."""
    if float(weight) == 0.0:
        return z12.sum() * 0.0
    prediction = head(z12, q3, c12, c3, cold_curvature=cold_curvature)
    valid = valid.to(dtype=torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    diff = prediction[valid] - target[valid]
    absolute = diff.abs()
    huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
    return float(weight) * huber.mean()


def ricci_loss(field: HierCurvField, quantized: torch.Tensor, kappa: torch.Tensor,
               valid: torch.Tensor, *, weight: float, lam: float = LAMBDA_RICCI,
               delta: float = RICCI_DELTA) -> torch.Tensor:
    """Anchor the predicted prefix curvature; ``quantized`` is detached."""
    c12 = field.prefix_curvatures(quantized.detach())
    mean = c12.mean(dim=-1)
    valid = valid.to(dtype=torch.bool)
    if float(weight) == 0.0 or not bool(valid.any()):
        return c12.sum() * 0.0
    diff = mean[valid] - kappa[valid]
    absolute = diff.abs()
    huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
    return float(weight) * float(lam) * huber.mean()
