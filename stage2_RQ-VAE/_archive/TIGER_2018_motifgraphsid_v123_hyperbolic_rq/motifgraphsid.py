"""MotifGraphSID: motif diffusion views, next-purchase fusion and RQ readout.

Matches the Chinese MotifGraphSID method:
  * three induced four-node motif graphs (P4, K1,3, C4) on the prefix graph;
  * H_m = OffDiag(S_m + 0.5 S_m^2) and its rank-32 truncated SVD view coordinates;
  * per-view projections and per-item attention fusion trained with a full
    candidate-catalog next-purchase ranking loss;
  * fixed fused 32-d coordinates supervising a linear readout on the cumulative
    hard-quantized RQ-VAE vector via Huber loss.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.sparse.linalg import svds

SEED = 42
MOTIF_NAMES = ("P4", "K1,3", "C4")
COORD_DIM = 32
VIEW_DIM = 32
FUSION_DIM = 32
SECOND_ORDER = 0.5
HUBER_DELTA = 1.0
FUSION_EPOCHS = 500
FUSION_BATCH_SIZE = 2048
FUSION_LR = 1e-3
FUSION_WEIGHT_DECAY = 1e-4
CANDIDATE_WEIGHT_DECAY = 0.1
REVERSE_CONSENSUS_CONSISTENCY_WEIGHT = 1.0
VIEW_NORMALIZE = True
FUSE_NORMALIZE = True
NO_VIEW_LOGIT = -1.0e9
HYPERBOLIC_VIEW_FUSION_MODEL = "lorentz_hyperboloid_view_fusion"
SELF_RANKED_HYPERBOLIC_VIEW_FUSION_MODEL = "lorentz_hyperboloid_view_fusion_self_ranked"
STOP_GRADIENT_PROTOTYPE_FUSION_MODEL = "lorentz_hyperboloid_view_fusion_stopgrad_prototype"
DUAL_PROTOTYPE_FUSION_MODEL = "lorentz_hyperboloid_view_fusion_dual_prototype"
DUAL_GEOMETRY_FUSION_MODEL = "lorentz_hyperboloid_view_fusion_dual_geometry"
POE_DUAL_GEOMETRY_FUSION_MODEL = "lorentz_hyperboloid_view_fusion_dual_geometry_poe"
ATTENTION_WEIGHTED_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_reverse_consensus_consistency_dual_geometry"
ATTENTION_WEIGHTED_SYMMETRIC_DUAL_GEOMETRY_REVERSE_CONSENSUS_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_symmetric_dual_geometry_reverse_consensus"
ATTENTION_WEIGHTED_LIVE_VIEW_LIVE_PROTOTYPE_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_live_prototype_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LIVE_VIEW_LOGIT_CONSENSUS_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_logit_consensus_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LIVE_VIEW_PER_VIEW_KL_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_per_view_kl_hyperbolic_reverse_consensus_dual_geometry"
LIVE_VIEW_UNIFORM_PROBABILITY_MEAN_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_live_view_uniform_probability_mean_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LIVE_VIEW_REVERSE_KL_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_reverse_kl_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LIVE_VIEW_GEOMETRIC_MEAN_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_geometric_mean_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LIVE_VIEW_DETACHED_TEACHER_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_detached_teacher_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LIVE_VIEW_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_reverse_consensus_consistency_dual_geometry"
ATTENTION_WEIGHTED_LIVE_VIEW_SYMMETRIC_KL_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_symmetric_kl_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_DUAL_GEOMETRY_REVERSE_CONSENSUS_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_dual_geometry_reverse_consensus"
ATTENTION_WEIGHTED_DUAL_GEOMETRY_LOGIT_CONSENSUS_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_dual_geometry_logit_consensus"
ATTENTION_WEIGHTED_LIVE_VIEW_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LIVE_VIEW_LIVE_ATTENTION_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_live_attention_hyperbolic_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LIVE_VIEW_SELF_INCLUSIVE_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_self_inclusive_hyperbolic_reverse_consensus_dual_geometry"
CURVATURE = 1.0
HYPERBOLIC_MODEL = "lorentz_hyperboloid"
RADIAL_MODEL = "lorentz_hyperboloid_radial"
CANONICAL_RADIAL_MODEL = "lorentz_hyperboloid_radial_canonical"
CANDIDATE_RADIAL_MODEL = "lorentz_hyperboloid_candidate_radial"
DISENTANGLED_MODEL = "lorentz_hyperboloid_disentangled_residual"
ADDITIVE_DISENTANGLED_MODEL = "lorentz_hyperboloid_additive_disentangled"
RADIAL_BASE_ADDITIVE_MODEL = "lorentz_hyperboloid_radial_base_additive"
TARGET_SPACE = "hyperbolic_tangent"
NO_SELF_LOGIT = -1.0e9

ITEMS_SHA256 = "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"
TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
GRAPH_SHA256 = "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"
EMBEDDING_SHA256 = "9203455102bb827891dd201add6c4fc6e479beadae4e9e055e6060befbf90a4b"

BASE_TARGET_REL = ("results", "research", "motifgraphsid", "motifgraphsid_target_v3.npz")
BASE_TARGET_SHA256 = "5ac79efa76470fbe8146664fe05c0be7727dd1572710094fe8fcb59907d541a3"
BASE_TARGET_DIGEST = "7752d2328e3f6c84449b60573ea1dd7d909595b810a7795d2500190408406bb1"
TARGET_REL = ("results", "research", "motifgraphsid", "motifgraphsid_target_v123_hyperbolic.npz")
TARGET_SHA256 = "3393a562adb5cd5faff6089a76735e6d05aadd664619b31ab2068154c75c63db"
TARGET_DIGEST = "7220ef404e60610d3d832291c313b00bc6c4dec7ad5e657a39a962b934964851"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in
               ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def _sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file_sha256(path: Path | str, expected: str, label: str) -> str:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{label} sha256 mismatch: {actual} != {expected}")
    return actual


def _as_binary_csr(adjacency) -> sparse.csr_matrix:
    matrix = adjacency if sparse.issparse(adjacency) else sparse.csr_matrix(np.asarray(adjacency))
    matrix = matrix.tocsr()
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be square")
    if (matrix - matrix.T).nnz != 0:
        raise ValueError("adjacency must be symmetric")
    data = np.asarray(matrix.data)
    if data.size and not np.all((data == 0) | (data == 1)):
        raise ValueError("adjacency must be binary")
    matrix = matrix.astype(np.int8)
    if matrix.diagonal().any():
        raise ValueError("adjacency must have no self loops")
    matrix.eliminate_zeros()
    return matrix.tocsr()


def motif_edge_weights(adjacency) -> dict[str, sparse.csr_matrix]:
    """Count induced 4-node motifs containing each undirected edge."""
    binary = _as_binary_csr(adjacency)
    n = binary.shape[0]
    indptr = binary.indptr
    indices = binary.indices
    neighbours = [set(int(x) for x in indices[indptr[i]:indptr[i + 1]]) for i in range(n)]
    rows: dict[str, list[int]] = {name: [] for name in MOTIF_NAMES}
    cols: dict[str, list[int]] = {name: [] for name in MOTIF_NAMES}
    values: dict[str, list[int]] = {name: [] for name in MOTIF_NAMES}
    for u in range(n):
        nu = neighbours[u]
        for v in sorted(nu):
            if v <= u:
                continue
            nv = neighbours[v]
            xset = nu - nv - {v}
            yset = nv - nu - {u}
            edges_xy = sum(len(neighbours[x] & yset) for x in xset)
            edges_x = sum(len(neighbours[x] & xset) for x in xset) // 2
            edges_y = sum(len(neighbours[y] & yset) for y in yset) // 2
            k13 = (len(xset) * (len(xset) - 1) // 2 - edges_x
                   + len(yset) * (len(yset) - 1) // 2 - edges_y)
            c4 = edges_xy
            p4_middle = len(xset) * len(yset) - edges_xy
            forbidden = nu | nv | {u, v}
            p4_end = sum(len(neighbours[x] - forbidden) for x in xset)
            p4_end += sum(len(neighbours[y] - forbidden) for y in yset)
            counts = {"P4": p4_middle + p4_end, "K1,3": k13, "C4": c4}
            for name, count in counts.items():
                if count:
                    rows[name].append(u)
                    cols[name].append(v)
                    rows[name].append(v)
                    cols[name].append(u)
                    values[name].append(count)
                    values[name].append(count)
    output: dict[str, sparse.csr_matrix] = {}
    for name in MOTIF_NAMES:
        if rows[name]:
            data = np.asarray(values[name], dtype=np.float64)
            output[name] = sparse.csr_matrix((data, (rows[name], cols[name])), shape=(n, n))
        else:
            output[name] = sparse.csr_matrix((n, n), dtype=np.float64)
        output[name].eliminate_zeros()
    return output


def motif_diffusion(weighted_adjacency, second_order: float = SECOND_ORDER) -> sparse.csr_matrix:
    """Return ``H_m = OffDiag(S + second_order * S^2)`` without row normalisation."""
    a = weighted_adjacency if sparse.issparse(weighted_adjacency) else sparse.csr_matrix(np.asarray(weighted_adjacency))
    a = a.tocsr().astype(np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("weighted adjacency must be square")
    if (a - a.T).nnz != 0:
        raise ValueError("weighted adjacency must be symmetric")
    if np.any(a.data < 0):
        raise ValueError("weighted adjacency must be non-negative")
    if a.diagonal().any():
        raise ValueError("weighted adjacency must have no self loops")
    degree = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    positive = degree > 0
    inv[positive] = 1.0 / np.sqrt(degree[positive])
    scale = sparse.diags(inv, format="csr")
    s = (scale @ a @ scale).tocsr()
    s.sum_duplicates()
    s.sort_indices()
    s2 = (s @ s).tocsr()
    s2.sum_duplicates()
    s2.sort_indices()
    h = (s + float(second_order) * s2).tocsr()
    h.sum_duplicates()
    h.sort_indices()
    # Mirror the upper triangle so the result is bitwise symmetric without
    # relying on floating summation order in sparse addition.
    upper = sparse.triu(h, k=1, format="csr")
    upper.sum_duplicates()
    h = (upper + upper.T).tocsr()
    h.sort_indices()
    h.eliminate_zeros()
    return h


def motif_diffusion_operators(adjacency, *, second_order: float = SECOND_ORDER) -> dict[str, sparse.csr_matrix]:
    weights = motif_edge_weights(adjacency)
    return {name: motif_diffusion(weights[name], second_order=second_order) for name in MOTIF_NAMES}


def nonempty_row_mask(operators_or_matrix) -> np.ndarray:
    if isinstance(operators_or_matrix, dict):
        matrices = list(operators_or_matrix.values())
    else:
        matrices = list(operators_or_matrix)
    if not matrices:
        raise ValueError("at least one operator is required")
    return np.logical_or.reduce([np.diff(m.tocsr().indptr) > 0 for m in matrices])


def truncated_view_coordinates(operator, *, rank: int = VIEW_DIM, seed: int = SEED):
    """Truncated SVD coordinates ``(U_m Sigma_m)`` for one diffusion operator.

    Returns a ``(n, rank)`` float32 array and the row-validity mask (rows of H_m
    with at least one nonzero entry).  Empty diffusion rows keep zero coordinates
    and are marked invalid.
    """
    h = sparse.csr_matrix(operator).astype(np.float64)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError("operator must be square")
    asymmetry = h - h.T
    if asymmetry.nnz and float(np.max(np.abs(asymmetry.data))) > 1e-8:
        raise ValueError("diffusion operator must be symmetric")
    h = ((h + h.T) * 0.5).tocsr()
    valid = np.diff(h.tocsr().indptr) > 0
    n = h.shape[0]
    if n <= int(rank) + 1:
        u, s, _ = np.linalg.svd(h.toarray(), full_matrices=False)
        k = min(int(rank), len(s))
        coords = u[:, :k] * s[:k]
    else:
        rng = np.random.default_rng(int(seed))
        v0 = rng.normal(size=h.shape[1])
        u, s, _ = svds(h.tocsr(), k=int(rank), which="LM", v0=v0)
        order = np.argsort(-s)
        coords = u[:, order] * s[order]
    # Canonical sign per column so a decomposition is reproducible.
    for column in range(coords.shape[1]):
        pivot = int(np.argmax(np.abs(coords[:, column])))
        if coords[pivot, column] < 0:
            coords[:, column] *= -1.0
    coords = coords.astype(np.float32)
    coords[~valid] = 0.0
    if np.any(~np.isfinite(coords)):
        raise ValueError("non-finite SVD view coordinates")
    return coords, valid


def motif_view_coordinates(operators: dict[str, sparse.csr_matrix], *, rank: int = VIEW_DIM,
                           seed: int = SEED):
    views = []
    valid = []
    for index, name in enumerate(MOTIF_NAMES):
        coords, mask = truncated_view_coordinates(operators[name], rank=rank, seed=int(seed) + index)
        views.append(coords)
        valid.append(mask)
    return views, valid


class ViewFusion(nn.Module):
    """Project three motif views and fuse them with masked per-item attention."""

    def __init__(self, *, num_views: int = len(MOTIF_NAMES), view_dim: int = VIEW_DIM,
                 fusion_dim: int = FUSION_DIM) -> None:
        super().__init__()
        self.num_views = int(num_views)
        self.view_dim = int(view_dim)
        self.fusion_dim = int(fusion_dim)
        self.projections = nn.ModuleList(
            [nn.Linear(self.view_dim, self.fusion_dim, bias=False) for _ in range(self.num_views)]
        )
        self.scorers = nn.ModuleList(
            [nn.Linear(self.fusion_dim, 1, bias=True) for _ in range(self.num_views)]
        )
        for projection in self.projections:
            nn.init.xavier_normal_(projection.weight)
        for scorer in self.scorers:
            nn.init.xavier_normal_(scorer.weight)
            nn.init.zeros_(scorer.bias)

    def forward(self, views: Sequence[torch.Tensor], valid: Sequence[torch.Tensor]):
        fused, has_any, _ = self.forward_with_views(views, valid)
        return fused, has_any

    def forward_with_views(
        self,
        views: Sequence[torch.Tensor],
        valid: Sequence[torch.Tensor],
        *,
        return_attention: bool = False,
    ):
        if len(views) != self.num_views or len(valid) != self.num_views:
            raise ValueError("view count mismatch")
        masks = [item.to(dtype=torch.bool) for item in valid]
        projected = []
        for projection, view, item_mask in zip(self.projections, views, masks):
            normalized = view
            if VIEW_NORMALIZE:
                norm = view.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                normalized = torch.where(
                    item_mask.unsqueeze(-1), view / norm, torch.zeros_like(view)
                )
            projected.append(projection(normalized))
        scores = torch.stack(
            [scorer(hidden).squeeze(-1) for scorer, hidden in zip(self.scorers, projected)], dim=1
        )
        mask = torch.stack(masks, dim=1)
        masked_scores = scores.masked_fill(~mask, NO_VIEW_LOGIT)
        attention = torch.softmax(masked_scores, dim=1) * mask.to(scores.dtype)
        denominator = attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        has_any = mask.any(dim=1)
        attention = torch.where(
            has_any.unsqueeze(-1), attention / denominator, torch.zeros_like(attention)
        )
        fused = (attention.unsqueeze(-1) * torch.stack(projected, dim=1)).sum(dim=1)
        if FUSE_NORMALIZE:
            norm = fused.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            fused = torch.where(has_any.unsqueeze(-1), fused / norm, torch.zeros_like(fused))
        view_directions = []
        for hidden, item_mask in zip(projected, masks):
            vnorm = hidden.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            view_directions.append(
                torch.where(item_mask.unsqueeze(-1), hidden / vnorm, torch.zeros_like(hidden))
            )
        if return_attention:
            return fused, has_any, view_directions, attention
        return fused, has_any, view_directions


def ranking_accuracy(logits: torch.Tensor, target: torch.Tensor, k: int = 10) -> float:
    if logits.ndim != 2 or logits.shape[0] == 0:
        return 0.0
    kk = min(int(k), logits.shape[1])
    top = torch.topk(logits, k=kk, dim=1).indices
    return float((top == target.unsqueeze(1)).any(dim=1).to(torch.float32).mean().item())


def train_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train per-view projections/attention with full-catalog next-item CE."""
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    catalog_ids = np.asarray(catalog_ids, dtype=np.int64)
    if len(np.unique(catalog_ids)) != len(catalog_ids):
        raise ValueError("candidate catalog ids must be unique")
    catalog_index = {int(item): index for index, item in enumerate(catalog_ids)}
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([bool(valid_cpu[int(a)]) and int(t) in catalog_index
                       for a, t in zip(anchor_ids, target_ids)])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    # The larger candidate table overfits held-out next-purchase events; keep
    # the fusion weight decay unchanged and regularize candidate vectors
    # separately so full-catalog ranking still learns item directions.
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _ = fusion(views_t, valid_t)
            query = fused_all[batch_anchor]
            logits = query @ candidates.weight.t()
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[fusion] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                query = fused_all[anchor_t[chunk]]
                logits = query @ candidates.weight.t()
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def hyperbolic_view_fusion_logits(
    anchor_tangent: torch.Tensor,
    candidate_tangent: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    catalog_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Lorentz negative-distance logits for fused view directions vs candidate tangents."""
    if anchor_tangent.ndim != 2 or candidate_tangent.ndim != 2:
        raise ValueError("anchor and candidate tangents must be 2-D")
    if anchor_tangent.shape[1] != candidate_tangent.shape[1]:
        raise ValueError("anchor and candidate tangent dimensions must match")
    logits = -hyperbolic_distance_tangent_matrix(anchor_tangent, candidate_tangent)
    self_mask = catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def train_hyperbolic_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
    dual_prototype: bool = False,
    dual_geometry: bool = False,
    poe_geometry: bool = False,
):
    """Train motif-view projections/attention under Lorentz hyperbolic next-item ranking.

    With dual_prototype=True the objective averages the candidate-table
    Lorentz cross-entropy with the stop-gradient fused-prototype cross-entropy.
    With dual_geometry=True it averages a self-excluded Euclidean dot-product
    candidate-table cross-entropy with the stop-gradient Lorentz prototype
    cross-entropy. With poe_geometry=True the two logit matrices are summed
    (product of experts) before a single cross-entropy.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    catalog_ids = np.asarray(catalog_ids, dtype=np.int64)
    if len(np.unique(catalog_ids)) != len(catalog_ids):
        raise ValueError("candidate catalog ids must be unique")
    catalog_index = {int(item): index for index, item in enumerate(catalog_ids)}
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([bool(valid_cpu[int(a)]) and int(t) in catalog_index
                       for a, t in zip(anchor_ids, target_ids)])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    if not (dual_geometry or poe_geometry):
        with torch.no_grad():
            candidates.weight.copy_(
                torch.nn.functional.normalize(candidates.weight, dim=-1, eps=1e-12)
            )
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _ = fusion(views_t, valid_t)
            query = fused_all[batch_anchor]
            if poe_geometry:
                table_logits = euclidean_table_logits(
                    query, candidates.weight, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
                )
                proto_logits = stop_gradient_prototype_hyperbolic_logits(
                    fused_all, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
                )
                loss = F.cross_entropy(table_logits + proto_logits, batch_target)
            elif dual_geometry:
                table_logits = euclidean_table_logits(
                    query, candidates.weight, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
                )
                proto_logits = stop_gradient_prototype_hyperbolic_logits(
                    fused_all, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
                )
                loss = 0.5 * (
                    F.cross_entropy(table_logits, batch_target)
                    + F.cross_entropy(proto_logits, batch_target)
                )
            else:
                table_logits = hyperbolic_view_fusion_logits(
                    query, candidates.weight, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
                )
                if dual_prototype:
                    proto_logits = stop_gradient_prototype_hyperbolic_logits(
                        fused_all, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
                    )
                    loss = 0.5 * (
                        F.cross_entropy(table_logits, batch_target)
                        + F.cross_entropy(proto_logits, batch_target)
                    )
                else:
                    loss = F.cross_entropy(table_logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[hyperbolic-fusion] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                if poe_geometry:
                    logits = poe_dual_geometry_hyperbolic_logits(
                        fused_all[anchor_t[chunk]], candidates.weight,
                        fused_all, anchor_t[chunk], catalog_t, self_logit=NO_SELF_LOGIT,
                    )
                elif dual_geometry:
                    logits = dual_geometry_hyperbolic_logits(
                        fused_all[anchor_t[chunk]], candidates.weight,
                        fused_all, anchor_t[chunk], catalog_t, self_logit=NO_SELF_LOGIT,
                    )
                elif dual_prototype:
                    logits = dual_prototype_hyperbolic_logits(
                        fused_all[anchor_t[chunk]], candidates.weight,
                        fused_all, anchor_t[chunk], catalog_t, self_logit=NO_SELF_LOGIT,
                    )
                else:
                    logits = hyperbolic_view_fusion_logits(
                        fused_all[anchor_t[chunk]], candidates.weight,
                        anchor_t[chunk], catalog_t, self_logit=NO_SELF_LOGIT,
                    )
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": bool(dual_prototype or dual_geometry or poe_geometry),
        "dual_prototype": bool(dual_prototype),
        "dual_geometry": bool(dual_geometry),
        "poe_geometry": bool(poe_geometry),
        "prototype_weight": (
            1.0 if poe_geometry else (0.5 if (dual_prototype or dual_geometry) else 0.0)
        ),
        "hyperbolic_model": (
            POE_DUAL_GEOMETRY_FUSION_MODEL
            if poe_geometry
            else (
                DUAL_GEOMETRY_FUSION_MODEL
                if dual_geometry
                else (
                    DUAL_PROTOTYPE_FUSION_MODEL
                    if dual_prototype
                    else HYPERBOLIC_VIEW_FUSION_MODEL
                )
            )
        ),
        "curvature": float(CURVATURE),
        "self_exclusion": True,
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_dual_prototype_hyperbolic_view_fusion(*args, **kwargs):
    return train_hyperbolic_view_fusion(*args, dual_prototype=True, **kwargs)


def train_dual_geometry_hyperbolic_view_fusion(*args, **kwargs):
    return train_hyperbolic_view_fusion(*args, dual_geometry=True, **kwargs)


def train_poe_dual_geometry_hyperbolic_view_fusion(*args, **kwargs):
    return train_hyperbolic_view_fusion(*args, poe_geometry=True, **kwargs)


def v3_faithful_euclidean_logits(
    anchor_tangent: torch.Tensor, candidate_weight: torch.Tensor
) -> torch.Tensor:
    """Full-catalog Euclidean dot-product logits, matching v3 (no self mask)."""
    if anchor_tangent.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("anchor and candidate tangents must be 2-D")
    if anchor_tangent.shape[1] != candidate_weight.shape[1]:
        raise ValueError("anchor and candidate tangent dimensions must match")
    return anchor_tangent @ candidate_weight.T


def attention_weighted_live_view_reverse_consensus_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """KL from a detached-attention probability-space teacher built from LIVE
    per-view Euclidean distributions over the full candidate catalog to the
    live fused-anchor Euclidean student.

    Per-view teacher logits use live view directions against the detached
    candidate-table probe; detached normalized attention weights aggregate
    per-view probabilities. The live fused-anchor student scores the same
    detached candidate-table probe. Gradients flow to live view projections
    and live fused anchor rows; attention weights and the candidate table
    receive zero consistency gradient. No self mask is used.
    """
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    probe_weight = candidate_weight.detach()
    weights = attention_weights.detach()[anchor_item_ids].to(
        dtype=fused_directions.dtype
    )
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_probs = torch.stack(
        [
            torch.softmax(
                view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
                @ probe_weight.T,
                dim=1,
            )
            for view_dir in view_directions
        ],
        dim=1,
    )
    teacher_probs = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_reverse_consensus_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """KL from detached attention-weighted single-view Euclidean distributions to fused view."""
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = torch.stack(
            [
                torch.softmax(view_dir[anchor_item_ids] @ probe_weight.T, dim=1)
                for view_dir in view_directions
            ],
            dim=1,
        )
        teacher_probs = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=1).mean()


def attention_weighted_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """KL from detached attention-weighted single-view Lorentz prototype
    distributions to the live fused-anchor Lorentz prototype distribution over
    the valid self-excluded prototype catalog P.

    Teacher per-view probabilities use detached view directions and detached
    fused-unit prototypes under the curvature-c=1 origin tangent Lorentz
    distance, mask the anchor self prototype column, and are combined by
    detached normalized attention weights in probability space. The student
    reuses or computes live fused-anchor Lorentz prototype logits against
    detached fused prototypes with the same self mask. View directions,
    attention weights and fused prototypes receive zero gradient; only live
    fused anchor rows receive gradients through the student path.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = []
        for view_dir in view_directions:
            view_anchor = view_dir.detach()[anchor_item_ids].to(
                dtype=fused_directions.dtype
            )
            view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
            view_logits = view_logits.masked_fill(self_mask, float(self_logit))
            if not bool(torch.isfinite(view_logits).all()):
                raise RuntimeError("non-finite hyperbolic reverse-consensus teacher logits")
            view_probs.append(torch.softmax(view_logits, dim=1))
        teacher_probs = (
            weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
        ).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel()))
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite hyperbolic reverse-consensus student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_live_view_live_attention_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed hyperbolic KL from an attention-weighted probability-space
    teacher built from LIVE per-view Lorentz prototype distributions and LIVE
    normalized teacher attention weights to the live fused-anchor Lorentz
    prototype student over the valid self-excluded support P.

    Teacher per-view logits use live view directions against detached fused
    prototypes; live normalized attention weights aggregate live per-view
    probabilities. The student reuses or computes live fused-anchor Lorentz
    prototype logits against detached prototypes with the same self mask.
    Gradients flow to live view projections, live attention weights and live
    fused anchor rows; fused prototypes receive zero consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
    weights = attention_weights[anchor_item_ids].to(dtype=fused_directions.dtype)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_probs = []
    for view_dir in view_directions:
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite live-view live-attention teacher logits")
        view_probs.append(torch.softmax(view_logits, dim=1))
    teacher_probs = (
        weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
    ).sum(dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite live-view live-attention student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_live_view_self_inclusive_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Directed hyperbolic KL from an attention-weighted probability-space
    teacher built from LIVE per-view Lorentz prototype distributions and
    detached normalized attention weights to the live fused-anchor Lorentz
    prototype student over the complete valid prototype support P (NO self
    mask).

    Teacher per-view logits use live view directions against detached fused
    prototypes over all prototype catalog columns without self exclusion;
    detached normalized attention weights aggregate per-view probabilities.
    The student uses live fused-anchor Lorentz prototype logits against
    detached prototypes over the same complete support without self
    exclusion. Gradients flow to live view projections and live fused anchor
    rows; attention weights and fused prototypes receive zero consistency
    gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_probs = []
    for view_dir in view_directions:
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite self-inclusive live-view teacher logits")
        view_probs.append(torch.softmax(view_logits, dim=1))
    teacher_probs = (
        weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
    ).sum(dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = -hyperbolic_distance_tangent_matrix(
            fused_directions[anchor_item_ids], prototypes
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite self-inclusive live-view student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_live_view_symmetric_kl_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Symmetric bidirectional KL between the attention-weighted
    probability-space teacher built from LIVE per-view self-excluded Lorentz
    prototype distributions (detached normalized attention weights, detached
    fused prototypes) and the live fused-anchor Lorentz prototype student over
    the valid self-excluded support P.

    L_sym = 0.5 * mean_i [KL(p_i || q_i) + KL(q_i || p_i)] with probabilities
    clamped at 1e-12 and student probabilities from log_softmax. Consistency
    gradients reach live view projections and live fused anchor rows only;
    attention weights, fused prototypes and candidate table receive zero
    consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_probs = []
    for view_dir in view_directions:
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite live-view hyperbolic teacher logits")
        view_probs.append(torch.softmax(view_logits, dim=1))
    teacher_probs = (
        weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
    ).sum(dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite live-view hyperbolic student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    student_probs = torch.exp(student_log_probs)
    kl_forward = (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1)
    kl_reverse = (
        student_probs * (student_log_probs - teacher_log_probs)
    ).sum(dim=1)
    return 0.5 * (kl_forward + kl_reverse).mean()


def attention_weighted_live_view_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed hyperbolic KL from an attention-weighted probability-space
    teacher built from LIVE per-view Lorentz prototype distributions to the
    live fused-anchor Lorentz prototype student over the valid self-excluded
    support P.

    Teacher per-view logits use live view directions against detached fused
    prototypes; detached normalized attention weights aggregate live per-view
    probabilities. The student reuses or computes live fused-anchor Lorentz
    prototype logits against detached prototypes with the same self mask.
    Gradients flow to live view projections and live fused anchor rows;
    attention weights and prototypes receive zero consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_probs = []
    for view_dir in view_directions:
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite live-view hyperbolic teacher logits")
        view_probs.append(torch.softmax(view_logits, dim=1))
    teacher_probs = (
        weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
    ).sum(dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite live-view hyperbolic student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_logit_consensus_lorentz_reverse_consensus_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed hyperbolic KL from a detached attention-weighted logit-space
    per-view Lorentz prototype consensus teacher to the live fused-anchor
    Lorentz prototype student over the valid self-excluded support P.

    Per-view teacher logits use detached view directions against detached
    fused-unit prototypes; detached normalized attention weights aggregate
    those logits before the self column is masked with NO_SELF_LOGIT and one
    teacher softmax is applied. The student reuses or computes live fused-anchor
    Lorentz prototype logits against detached prototypes with the same self
    mask. View directions, attention weights and prototypes receive zero
    gradient; only live fused anchor rows receive gradients through the live
    student path.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        consensus_logits = torch.zeros(
            (
                int(anchor_item_ids.numel()),
                int(prototype_catalog_ids.numel()),
            ),
            dtype=fused_directions.dtype,
            device=fused_directions.device,
        )
        for index, view_dir in enumerate(view_directions):
            view_anchor = view_dir.detach()[anchor_item_ids].to(
                dtype=fused_directions.dtype
            )
            view_logits = -hyperbolic_distance_tangent_matrix(
                view_anchor, prototypes
            )
            consensus_logits = (
                consensus_logits + weights[:, index].unsqueeze(1) * view_logits
            )
        consensus_logits = consensus_logits.masked_fill(
            self_mask, float(self_logit)
        )
        if not bool(torch.isfinite(consensus_logits).all()):
            raise RuntimeError("non-finite hyperbolic logit-consensus teacher logits")
        teacher_probs = torch.softmax(consensus_logits, dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite hyperbolic logit-consensus student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_dual_geometry_logit_consensus_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Unit-weight sum of v41 attention-weighted full-catalog Euclidean reverse
    consensus and the attention-weighted logit-space Lorentz prototype
    consensus teacher over the live fused anchor rows.

    The Euclidean branch keeps v41's probability-space teacher and detached
    candidate-table probe. The hyperbolic branch aggregates detached per-view
    Lorentz prototype logits with detached attention weights in logit space
    before one softmax; the live fused-anchor student reuses live
    stop-gradient prototype CE logits over the same self-excluded support.
    Gradients reach only live fused anchor rows.
    """
    euclidean = attention_weighted_reverse_consensus_euclidean_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        candidate_weight,
        anchor_item_ids,
    )
    hyperbolic = attention_weighted_logit_consensus_lorentz_reverse_consensus_loss(
        fused_directions,
        view_directions,
        attention_weights,
        anchor_item_ids,
        prototype_catalog_ids,
        prototype_logits=prototype_logits,
        self_logit=self_logit,
    )
    if not bool(torch.isfinite(euclidean)) or not bool(torch.isfinite(hyperbolic)):
        raise RuntimeError("non-finite dual-geometry logit-consensus loss")
    return euclidean + hyperbolic


def attention_weighted_dual_geometry_reverse_consensus_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Unit-weight sum of v41 attention-weighted full-catalog Euclidean reverse
    consensus and v108 attention-weighted self-excluded hyperbolic prototype
    reverse consensus over the same live fused anchor rows.

    The Euclidean teacher uses detached views, detached normalized attention
    weights and detached candidate-table probe, with the live fused-anchor
    Euclidean student. The hyperbolic teacher uses detached views, detached
    normalized attention weights and detached fused prototypes, with the live
    fused-anchor Lorentz prototype student reusing live stop-gradient prototype
    CE logits. Both terms are probability distributions over their respective
    supports; gradients reach only live fused anchor rows.
    """
    euclidean = attention_weighted_reverse_consensus_euclidean_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        candidate_weight,
        anchor_item_ids,
    )
    hyperbolic = attention_weighted_reverse_consensus_lorentz_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        anchor_item_ids,
        prototype_catalog_ids,
        prototype_logits=prototype_logits,
        self_logit=self_logit,
    )
    if not bool(torch.isfinite(euclidean)) or not bool(torch.isfinite(hyperbolic)):
        raise RuntimeError("non-finite dual-geometry reverse-consensus loss")
    return euclidean + hyperbolic


def train_attention_weighted_live_view_live_attention_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus an attention-weighted hyperbolic reverse-consensus KL over the
    self-excluded valid prototype support P at fixed unit weight 1.0 using
    LIVE per-view teacher distributions and LIVE normalized teacher attention
    weights.

    The teacher aggregates live per-view Lorentz prototype probabilities with
    live normalized attention weights in probability space; fused prototypes
    are detached. The live fused-anchor Lorentz student reuses live
    stop-gradient prototype CE logits. The Euclidean reverse-consensus branch
    is absent. Consistency gradients reach live view projections, live
    attention weights, and live fused anchor rows; fused prototypes and the
    candidate table receive zero reverse-consensus gradient. Hyperbolic
    geometry stays strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_live_attention_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v112-live-view-live-attention] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_live_attention_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "live_attention_weighted_probability_mean_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": False,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": True,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": True,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_LIVE_ATTENTION_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_live_view_self_inclusive_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus an attention-weighted hyperbolic reverse-consensus KL over the
    complete valid prototype support P with NO self mask at fixed unit weight
    1.0, using LIVE per-view teacher distributions and detached normalized
    attention weights.

    The teacher aggregates live per-view self-inclusive Lorentz prototype
    probabilities with detached normalized attention weights in probability
    space; fused prototypes are detached. The live fused-anchor Lorentz
    student computes self-inclusive Lorentz prototype logits against detached
    prototypes over the same complete support. The Euclidean reverse-consensus
    branch is absent. Consistency gradients reach live view projections and
    live fused anchor rows; attention weights, fused prototypes and the
    candidate table receive zero reverse-consensus gradient. Hyperbolic
    geometry stays strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_self_inclusive_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v113-self-inclusive-live-view] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_self_inclusive_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_inclusive_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": False,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_self_exclusion": False,
        "reverse_consensus_hyperbolic_self_inclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_SELF_INCLUSIVE_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_live_view_symmetric_kl_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus a symmetric bidirectional KL between the live-view attention-
    weighted hyperbolic prototype teacher and the live fused-anchor Lorentz
    prototype student over the self-excluded valid prototype support P at
    fixed unit weight 1.0.

    Teacher per-view logits use LIVE view directions against detached fused
    prototypes with detached normalized attention weights and the anchor self
    column masked. Student logits reuse live stop-gradient prototype CE logits
    with the same self mask. Consistency gradients reach live view projections
    and live fused anchor rows only; attention weights, fused prototypes and
    candidate table receive zero consistency gradient. Hyperbolic geometry
    stays strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_symmetric_kl_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v115-symmetric-kl-live-view] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_symmetric_kl_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_symmetric_kl": True,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_SYMMETRIC_KL_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def attention_weighted_symmetric_dual_geometry_reverse_consensus_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Fixed symmetric 0.5/0.5 total unit-budget dual-geometry consistency:
    v41 detached-view attention-weighted full-catalog Euclidean reverse
    consensus plus v111 live-view detached-attention detached-prototype
    hyperbolic reverse consensus (directed forward KL teacher||student)."""
    euclidean = attention_weighted_reverse_consensus_euclidean_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        candidate_weight,
        anchor_item_ids,
    )
    hyperbolic = attention_weighted_live_view_reverse_consensus_lorentz_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        anchor_item_ids,
        prototype_catalog_ids,
        prototype_logits=prototype_logits,
        self_logit=self_logit,
    )
    return 0.5 * euclidean + 0.5 * hyperbolic


def train_attention_weighted_symmetric_dual_geometry_reverse_consensus_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus a fixed symmetric 0.5/0.5 unit-budget dual-geometry reverse
    consensus: v41 detached-view Euclidean full-catalog reverse consensus
    (weight 0.5) and v111 live-view hyperbolic self-excluded prototype reverse
    consensus (weight 0.5, directed teacher||student KL).

    Consistency gradients reach live fused anchor rows from both branches and
    live view projections from the hyperbolic branch only; attention weights,
    candidate-table probe and fused prototypes receive zero consistency
    gradient. Hyperbolic geometry stays strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_symmetric_dual_geometry_reverse_consensus_loss(
                fused_all,
                view_directions,
                attention_weights,
                candidates.weight,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v116-symmetric-dual-geometry-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "symmetric_unit_budget_dual_geometry_reverse_consensus": True,
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_live_view_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_branch_weight_sum": 1.0,
        "reverse_consensus_consistency_space": "dual_full_catalog_euclidean_and_valid_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean_dual_branch",
        "reverse_consensus_consistency_geometry": "euclidean_and_hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "dual_full_catalog_and_valid_self_excluded_prototypes",
        "reverse_consensus_euclidean_branch": True,
        "reverse_consensus_euclidean_weight": 0.5,
        "reverse_consensus_euclidean_teacher_views_detached": True,
        "reverse_consensus_euclidean_teacher_views_gradient": False,
        "reverse_consensus_euclidean_teacher_attention_detached": True,
        "reverse_consensus_euclidean_teacher_attention_gradient": False,
        "reverse_consensus_euclidean_candidate_table_stop_gradient": True,
        "reverse_consensus_euclidean_view_gradient": False,
        "reverse_consensus_euclidean_attention_gradient": False,
        "reverse_consensus_euclidean_anchor_gradient": True,
        "reverse_consensus_euclidean_self_exclusion": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 0.5,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "reverse_consensus_hyperbolic_symmetric_kl": False,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_SYMMETRIC_DUAL_GEOMETRY_REVERSE_CONSENSUS_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def attention_weighted_live_view_live_prototype_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed hyperbolic KL from the attention-weighted probability-space
    teacher built from LIVE per-view Lorentz prototype distributions and
    detached normalized attention weights to the live fused-anchor Lorentz
    prototype student over the valid self-excluded support P, with LIVE fused
    prototype rows in both teacher and student.

    Consistency gradients reach live view projections, live fused anchor rows
    and all live prototype rows in fused_directions; attention weights receive
    zero consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    prototypes = fused_directions[prototype_catalog_ids]
    weights = attention_weights.detach()[anchor_item_ids].to(
        dtype=fused_directions.dtype
    )
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_probs = []
    for view_dir in view_directions:
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite live-view live-prototype teacher logits")
        view_probs.append(torch.softmax(view_logits, dim=1))
    teacher_probs = (
        weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
    ).sum(dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_logits = -hyperbolic_distance_tangent_matrix(
        fused_directions[anchor_item_ids], prototypes
    )
    student_logits = student_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(student_logits).all()):
        raise RuntimeError("non-finite live-view live-prototype student logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def train_attention_weighted_live_view_live_prototype_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus an attention-weighted hyperbolic reverse-consensus KL over the
    self-excluded valid prototype support P at fixed unit weight 1.0 whose
    consistency term uses LIVE fused prototype rows in both teacher and
    student (no prototype detach inside consistency; main CE keeps its
    stop-gradient prototype boundary).

    Teacher per-view logits use live view directions against live fused
    prototypes with detached normalized attention weights and anchor self mask.
    Student logits use live fused anchor rows against the same live fused
    prototypes with the same self mask. Consistency gradients reach live view
    projections, live fused anchor rows and all live prototype rows; attention
    weights receive zero consistency gradient. Hyperbolic geometry stays
    strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_live_prototype_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v117-live-prototype-hyperbolic-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_live_prototype_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_live_prototype": True,
        "reverse_consensus_hyperbolic_symmetric_kl": False,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": False,
        "reverse_consensus_hyperbolic_reused_prototype_logits": False,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_prototype_gradient": True,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_LIVE_PROTOTYPE_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def live_view_uniform_probability_mean_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed hyperbolic KL from a uniform probability-space mean teacher
    built from LIVE per-view Lorentz prototype distributions over available
    views to the live fused-anchor Lorentz prototype student over the valid
    self-excluded support P.

    Available views are detected from the detached positive attention support
    and receive uniform normalized weights; unavailable views receive zero
    weight. Per-view teacher logits use live view directions against detached
    fused prototypes with the anchor self column masked. The student reuses or
    computes live fused-anchor Lorentz prototype logits against detached
    prototypes with the same self mask. Consistency gradients reach live view
    projections and live fused anchor rows; attention weights and prototype
    rows receive zero consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        available = attention_weights.detach()[anchor_item_ids] > 0
        weights = available.to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_probs = []
    for view_dir in view_directions:
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(
            view_anchor, prototypes
        )
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite uniform-view hyperbolic teacher logits")
        view_probs.append(torch.softmax(view_logits, dim=1))
    teacher_probs = (
        weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
    ).sum(dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite uniform-view hyperbolic student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def train_live_view_uniform_probability_mean_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus a uniform-view probability-space hyperbolic reverse-consensus KL
    over the valid self-excluded prototype support P at fixed unit weight 1.0.

    Per-view teacher logits use LIVE view directions against detached fused
    prototypes with the anchor self column masked. Detached positive attention
    support defines the available views, which receive uniform normalized
    weights for probability-space teacher averaging. The live fused-anchor
    Lorentz student reuses the live stop-gradient prototype CE logits against
    the same detached prototypes and self mask. Consistency gradients reach
    live view projections and live fused anchor rows; attention weights and
    prototype rows receive zero consistency gradient. Hyperbolic geometry stays
    strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = live_view_uniform_probability_mean_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v120-uniform-view-probability-mean-hyperbolic-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "live_view_uniform_probability_mean_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "uniform_probability_mean_available_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_uniform_probability_mean": True,
        "reverse_consensus_hyperbolic_logit_consensus": False,
        "reverse_consensus_hyperbolic_per_view_kl": False,
        "reverse_consensus_hyperbolic_live_prototype": False,
        "reverse_consensus_hyperbolic_symmetric_kl": False,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_prototype_gradient": False,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": LIVE_VIEW_UNIFORM_PROBABILITY_MEAN_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def attention_weighted_live_view_per_view_kl_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Attention-weighted mean of per-view directed hyperbolic KLs from LIVE
    per-view Lorentz prototype distributions against detached fused prototypes
    to the live fused-anchor Lorentz prototype student over the valid
    self-excluded support P.

    Per-view teacher logits use live view directions against detached
    prototypes with the anchor self column masked. Detached normalized
    attention weights aggregate the per-view KLs rather than aggregating the
    per-view probability distributions. The student reuses or computes live
    fused-anchor Lorentz prototype logits against detached prototypes with
    the same self mask. Consistency gradients reach live view projections and
    live fused anchor rows; attention weights and prototype rows receive zero
    consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite per-view-kl hyperbolic student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    per_view_kls = []
    for view_dir in view_directions:
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(
            view_anchor, prototypes
        )
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite per-view-kl hyperbolic teacher logits")
        teacher_probs = torch.softmax(view_logits, dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
        per_view_kls.append(
            (teacher_probs * (teacher_log_probs - student_log_probs))
            .sum(dim=1)
        )
    per_view_kl = torch.stack(per_view_kls, dim=1)
    return (weights * per_view_kl).sum(dim=1).mean()


def train_attention_weighted_live_view_per_view_kl_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus an attention-weighted mean of per-view hyperbolic reverse KLs
    over the valid self-excluded prototype support P at fixed unit weight 1.0.

    Per-view teacher logits use LIVE view directions against detached fused
    prototypes with the anchor self column masked. Detached normalized
    attention weights aggregate the per-view KLs to the live fused-anchor
    Lorentz prototype student, which reuses the live stop-gradient prototype
    CE logits against the same detached prototypes and self mask.
    Consistency gradients reach live view projections and live fused anchor
    rows; attention weights and prototype rows receive zero consistency
    gradient. Hyperbolic geometry stays strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_per_view_kl_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v119-live-view-per-view-kl-hyperbolic-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_per_view_kl_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_per_view_kl_mean_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_per_view_kl": True,
        "reverse_consensus_hyperbolic_logit_consensus": False,
        "reverse_consensus_hyperbolic_live_prototype": False,
        "reverse_consensus_hyperbolic_symmetric_kl": False,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_prototype_gradient": False,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_PER_VIEW_KL_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def attention_weighted_live_view_logit_consensus_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed hyperbolic KL from a detached attention-weighted logit-space
    teacher built from LIVE per-view Lorentz prototype logits against detached
    fused prototypes to the live fused-anchor Lorentz prototype student over
    the valid self-excluded support P.

    Per-view teacher logits use live view directions against detached
    prototypes with the anchor self column masked; detached normalized
    attention weights aggregate those logits before one teacher softmax.
    The student reuses or computes live fused-anchor Lorentz prototype logits
    against detached prototypes with the same self mask. Consistency
    gradients reach live view projections and live fused anchor rows;
    attention weights and prototype rows receive zero consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    consensus_logits = torch.zeros(
        (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        ),
        dtype=fused_directions.dtype,
        device=fused_directions.device,
    )
    for index, view_dir in enumerate(view_directions):
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(
            view_anchor, prototypes
        )
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite live-view logit-consensus teacher logits")
        consensus_logits = (
            consensus_logits + weights[:, index].unsqueeze(1) * view_logits
        )
    consensus_logits = consensus_logits.masked_fill(
        self_mask, float(self_logit)
    )
    if not bool(torch.isfinite(consensus_logits).all()):
        raise RuntimeError("non-finite live-view logit-consensus teacher logits")
    teacher_probs = torch.softmax(consensus_logits, dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite live-view logit-consensus student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def train_attention_weighted_live_view_logit_consensus_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus an attention-weighted hyperbolic logit-consensus reverse KL over
    the valid self-excluded prototype support P at fixed unit weight 1.0.

    Per-view teacher logits use LIVE view directions against detached fused
    prototypes with the anchor self column masked; detached normalized
    attention weights aggregate those logits in logit space before one
    teacher softmax. The live fused-anchor student reuses the live
    stop-gradient prototype CE logits against the same detached prototypes and
    self mask. Consistency gradients reach live view projections and live
    fused anchor rows; attention weights and prototype rows receive zero
    consistency gradient. Hyperbolic geometry stays strictly in next-item
    ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_logit_consensus_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v118-live-view-logit-consensus-hyperbolic-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_logit_consensus_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_logit_consensus_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_logit_consensus": True,
        "reverse_consensus_hyperbolic_live_prototype": False,
        "reverse_consensus_hyperbolic_symmetric_kl": False,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_prototype_gradient": False,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_LOGIT_CONSENSUS_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_live_view_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus an attention-weighted hyperbolic reverse-consensus KL over the
    self-excluded valid prototype support P at fixed unit weight 1.0.

    The teacher is the detached-attention probability-space aggregation of LIVE
    per-view Lorentz prototype distributions against detached fused-unit
    prototypes; the student is the live fused-anchor Lorentz prototype
    distribution reusing live stop-gradient prototype CE logits. The Euclidean
    reverse-consensus branch is absent. Consistency gradients reach live view
    projections and live fused anchor rows; attention weights, fused prototypes
    and candidate table receive zero reverse-consensus gradient. Hyperbolic
    geometry stays strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v111-live-view-hyperbolic-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), and replace v41's Euclidean reverse-consensus branch with an
    attention-weighted hyperbolic reverse-consensus KL over the valid
    self-excluded prototype catalog P at fixed unit weight 1.0.

    Teacher per-view Lorentz prototype distributions use detached view
    directions against detached fused-unit prototypes, masked at the anchor
    self column and combined with detached normalized attention weights in
    probability space. The student is the live fused-anchor Lorentz prototype
    distribution reusing the live stop-gradient prototype CE logits over the
    same self-excluded P. The Euclidean reverse-consensus branch is removed.
    Only live fused anchor rows receive reverse-consensus gradients; view
    projections, attention weights and prototypes receive zero new gradient.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v108-hyperbolic-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_self_exclusion": True,
        "reverse_consensus_teacher_attention_detached": True,
        "reverse_consensus_teacher_detached": True,
        "reverse_consensus_prototype_stop_gradient": True,
        "reverse_consensus_reused_prototype_logits": True,
        "reverse_consensus_view_gradient": False,
        "reverse_consensus_attention_gradient": False,
        "reverse_consensus_anchor_gradient": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_dual_geometry_logit_consensus_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus v41 detached-attention full-catalog Euclidean probability-space
    reverse consensus and an attention-weighted logit-space Lorentz prototype
    consensus teacher distilled into the live fused-anchor Lorentz student at
    fixed unit weight 1.0 per branch.

    The Euclidean teacher uses detached views, attention and candidate-table
    probe in probability space. The hyperbolic teacher aggregates detached
    per-view Lorentz prototype logits with detached attention weights in logit
    space before one self-excluded softmax; the live fused-anchor Lorentz
    student reuses live stop-gradient prototype CE logits over the same P.
    Both consistency gradients reach only live fused anchor rows; views,
    attention, prototypes and candidate table receive zero consistency
    gradient. Hyperbolic geometry stays strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_dual_geometry_logit_consensus_loss(
                fused_all,
                view_directions,
                attention_weights,
                candidates.weight,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v110-logit-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_dual_geometry_logit_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "dual_geometry_full_catalog_euclidean_and_logit_consensus_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean_and_logit_consensus",
        "reverse_consensus_euclidean_branch": True,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_euclidean_weight": 1.0,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_euclidean_teacher_aggregation": "attention_weighted_probability_mean",
        "reverse_consensus_hyperbolic_teacher_aggregation": "attention_weighted_logit_consensus",
        "reverse_consensus_hyperbolic_logit_consensus": True,
        "reverse_consensus_hyperbolic_probability_mean": False,
        "reverse_consensus_euclidean_teacher_attention_detached": True,
        "reverse_consensus_euclidean_teacher_detached": True,
        "reverse_consensus_euclidean_candidate_table_detached": True,
        "reverse_consensus_euclidean_view_gradient": False,
        "reverse_consensus_euclidean_attention_gradient": False,
        "reverse_consensus_euclidean_anchor_gradient": True,
        "reverse_consensus_euclidean_self_exclusion": False,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_detached": True,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": False,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "v41_euclidean_reverse_consensus_preserved": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_DUAL_GEOMETRY_LOGIT_CONSENSUS_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_dual_geometry_reverse_consensus_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus both attention-weighted reverse-consensus branches at fixed unit
    weight: v41 full-catalog Euclidean candidate-table reverse consensus and
    v108 self-excluded valid-catalog Lorentz prototype reverse consensus.

    Both teachers use detached view directions, detached normalized attention
    weights and probability-space aggregation. The Euclidean teacher also uses
    the detached full-catalog candidate-table probe and its live fused-anchor
    Euclidean student; the hyperbolic teacher uses detached fused prototypes
    and the live fused-anchor Lorentz prototype student reusing live
    stop-gradient prototype CE logits over the same self-excluded P. Both
    consistency gradients reach only live fused anchor rows; view projections,
    attention weights, prototypes and candidate table receive zero consistency
    gradient. Hyperbolic geometry stays strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_dual_geometry_reverse_consensus_loss(
                fused_all,
                view_directions,
                attention_weights,
                candidates.weight,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v109-dual-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_dual_geometry_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "dual_geometry_full_catalog_euclidean_and_valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "reverse_consensus_euclidean_branch": True,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_euclidean_weight": 1.0,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_euclidean_teacher_attention_detached": True,
        "reverse_consensus_euclidean_teacher_detached": True,
        "reverse_consensus_euclidean_candidate_table_detached": True,
        "reverse_consensus_euclidean_view_gradient": False,
        "reverse_consensus_euclidean_attention_gradient": False,
        "reverse_consensus_euclidean_anchor_gradient": True,
        "reverse_consensus_euclidean_self_exclusion": False,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_detached": True,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": False,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_DUAL_GEOMETRY_REVERSE_CONSENSUS_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_live_view_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with v3-exact full-catalog Euclidean CE plus
    valid-catalog stop-gradient Lorentz prototype CE unchanged, and an
    attention-weighted probability-space full-catalog Euclidean reverse
    consensus whose per-view teacher distributions use LIVE view directions
    with detached normalized attention weights and detached candidate-table
    probe, aligned to the live fused-anchor Euclidean candidate-table student
    at fixed unit weight 1.0.

    Consistency gradients reach live view projections and live fused anchor
    rows only; attention weights, candidate table and fused prototypes receive
    zero consistency gradient. Hyperbolic geometry stays strictly in the
    next-item ranking prototype CE.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_reverse_consensus_euclidean_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                candidates.weight,
                batch_anchor,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v114-live-view-euclidean-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_reverse_consensus_consistency_dual_geometry": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "full_catalog_euclidean_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean_live_views",
        "reverse_consensus_euclidean_branch": True,
        "reverse_consensus_euclidean_weight": 1.0,
        "reverse_consensus_hyperbolic_branch": False,
        "reverse_consensus_hyperbolic_weight": 0.0,
        "reverse_consensus_euclidean_teacher_views_detached": False,
        "reverse_consensus_euclidean_teacher_views_gradient": True,
        "reverse_consensus_euclidean_teacher_attention_detached": True,
        "reverse_consensus_euclidean_teacher_attention_gradient": False,
        "reverse_consensus_euclidean_candidate_table_stop_gradient": True,
        "reverse_consensus_euclidean_view_gradient": True,
        "reverse_consensus_euclidean_anchor_gradient": True,
        "reverse_consensus_euclidean_attention_gradient": False,
        "reverse_consensus_euclidean_self_exclusion": False,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with v3-exact full-catalog Euclidean CE plus
    valid-catalog stop-gradient Lorentz prototype CE, summed at unit
    temperature, and attention-weighted Euclidean reverse consensus.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_reverse_consensus_euclidean_consistency_loss(
                fused_all, view_directions, attention_weights, candidates.weight, batch_anchor
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v3-faithful-dual] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "full_catalog_euclidean_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def self_ranked_hyperbolic_view_fusion_logits(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    catalog_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Lorentz negative-distance logits between shared fused anchor and candidate coordinates."""
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    anchor_tangent = fused_directions[anchor_item_ids]
    candidate_tangent = fused_directions[catalog_ids]
    logits = -hyperbolic_distance_tangent_matrix(anchor_tangent, candidate_tangent)
    self_mask = catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def stop_gradient_prototype_hyperbolic_logits(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    catalog_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Lorentz logits from fused anchors to stop-gradient fused catalog prototypes."""
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    anchor_tangent = fused_directions[anchor_item_ids]
    candidate_tangent = fused_directions.detach()[catalog_ids]
    logits = -hyperbolic_distance_tangent_matrix(anchor_tangent, candidate_tangent)
    self_mask = catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def euclidean_table_logits(
    anchor_tangent: torch.Tensor,
    candidate_tangent: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    catalog_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Self-excluded Euclidean dot-product logits against candidate tangents."""
    if anchor_tangent.ndim != 2 or candidate_tangent.ndim != 2:
        raise ValueError("anchor and candidate tangents must be 2-D")
    if anchor_tangent.shape[1] != candidate_tangent.shape[1]:
        raise ValueError("anchor and candidate tangent dimensions must match")
    logits = anchor_tangent @ candidate_tangent.T
    self_mask = catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def dual_geometry_hyperbolic_logits(
    anchor_tangent: torch.Tensor,
    candidate_tangent: torch.Tensor,
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    catalog_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Average Euclidean candidate-table logits and stop-gradient Lorentz logits."""
    table = euclidean_table_logits(
        anchor_tangent, candidate_tangent, anchor_item_ids, catalog_ids,
        self_logit=self_logit,
    )
    prototype = stop_gradient_prototype_hyperbolic_logits(
        fused_directions, anchor_item_ids, catalog_ids, self_logit=self_logit,
    )
    return 0.5 * (table + prototype)


def poe_dual_geometry_hyperbolic_logits(
    anchor_tangent: torch.Tensor,
    candidate_tangent: torch.Tensor,
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    catalog_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Sum Euclidean candidate-table logits and stop-gradient Lorentz logits."""
    table = euclidean_table_logits(
        anchor_tangent, candidate_tangent, anchor_item_ids, catalog_ids,
        self_logit=self_logit,
    )
    prototype = stop_gradient_prototype_hyperbolic_logits(
        fused_directions, anchor_item_ids, catalog_ids, self_logit=self_logit,
    )
    return table + prototype


def dual_prototype_hyperbolic_logits(
    anchor_tangent: torch.Tensor,
    candidate_tangent: torch.Tensor,
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    catalog_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Average candidate-table logits and stop-gradient fused-prototype logits."""
    table = hyperbolic_view_fusion_logits(
        anchor_tangent, candidate_tangent, anchor_item_ids, catalog_ids,
        self_logit=self_logit,
    )
    prototype = stop_gradient_prototype_hyperbolic_logits(
        fused_directions, anchor_item_ids, catalog_ids, self_logit=self_logit,
    )
    return 0.5 * (table + prototype)


def train_self_ranked_hyperbolic_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
    stop_gradient_prototypes: bool = False,
):
    """Train fused motif-view directions by hyperbolic ranking on fused item coords.

    There is no auxiliary candidate table: anchors and catalog targets are the
    same unit-norm fused coordinates produced by ViewFusion. With
    stop_gradient_prototypes=True the catalog prototypes are detached.
    """
    logits_fn = (
        stop_gradient_prototype_hyperbolic_logits
        if stop_gradient_prototypes
        else self_ranked_hyperbolic_view_fusion_logits
    )
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    catalog_ids = np.asarray(catalog_ids, dtype=np.int64)
    if len(np.unique(catalog_ids)) != len(catalog_ids):
        raise ValueError("candidate catalog ids must be unique")
    catalog_index = {int(item): index for index, item in enumerate(catalog_ids)}
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    if not bool(valid_cpu[catalog_ids].all()):
        raise ValueError("all catalog items must have valid fused views")
    keep = np.asarray([bool(valid_cpu[int(a)]) and int(t) in catalog_index
                       for a, t in zip(anchor_ids, target_ids)])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device_obj)
    parameters = list(fusion.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=float(lr), weight_decay=float(weight_decay))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _ = fusion(views_t, valid_t)
            logits = logits_fn(
                fused_all, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
            )
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite self-ranked hyperbolic fusion loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[self-ranked-hyperbolic-fusion] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = logits_fn(
                    fused_all, anchor_t[chunk], catalog_t, self_logit=NO_SELF_LOGIT
                )
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_table": False,
        "stop_gradient_prototypes": bool(stop_gradient_prototypes),
        "hyperbolic_model": (
            STOP_GRADIENT_PROTOTYPE_FUSION_MODEL
            if stop_gradient_prototypes
            else SELF_RANKED_HYPERBOLIC_VIEW_FUSION_MODEL
        ),
        "curvature": float(CURVATURE),
        "self_exclusion": True,
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, stats


def train_stop_gradient_prototype_hyperbolic_view_fusion(*args, **kwargs):
    return train_self_ranked_hyperbolic_view_fusion(
        *args, stop_gradient_prototypes=True, **kwargs
    )


def compute_target_digest(coords: np.ndarray, valid: np.ndarray, item_ids: np.ndarray,
                          header: dict) -> str:
    digest = hashlib.sha256()
    for name, array in (("coords", np.asarray(coords, dtype=np.float32)),
                        ("valid", np.asarray(valid, dtype=np.uint8)),
                        ("item_ids", np.asarray(item_ids, dtype=np.int64))):
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(array).tobytes())
    canonical = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest.update(canonical.encode("utf-8"))
    return digest.hexdigest()


def lorentz_inner_matrix(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Minkowski inner product matrix for hyperboloid points."""
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("hyperboloid points must be 2-D matrices")
    if left.shape[1] != right.shape[1]:
        raise ValueError("hyperboloid point dimensions must match")
    return -(left[:, :1] @ right[:, :1].T) + left[:, 1:] @ right[:, 1:].T


def expmap0(tangent: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Origin exponential map into the curvature -1 Lorentz hyperboloid."""
    value = tangent.to(dtype=torch.float64)
    norm = value.norm(dim=-1, keepdim=True)
    safe = norm.clamp_min(float(eps))
    scale = torch.where(norm > float(eps), torch.sinh(safe) / safe, torch.ones_like(norm))
    return torch.cat([torch.cosh(norm), value * scale], dim=-1)


def logmap0(point: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Origin logarithmic map from the Lorentz hyperboloid to tangent space."""
    if point.ndim < 2 or point.shape[-1] < 2:
        raise ValueError("hyperboloid points must have spatial coordinates")
    value = point.to(dtype=torch.float64)
    space = value[..., 1:]
    norm = space.norm(dim=-1, keepdim=True)
    safe = norm.clamp_min(float(eps))
    scale = torch.where(norm > float(eps), torch.asinh(norm) / safe, torch.ones_like(norm))
    return space * scale


def hyperbolic_distance_tangent_matrix(
    left_tangent: torch.Tensor, right_tangent: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Stable pairwise hyperbolic distance between exp_0(left) and exp_0(right)."""
    left = left_tangent.to(dtype=torch.float64)
    right = right_tangent.to(dtype=torch.float64)
    left_norm = left.norm(dim=-1, keepdim=True)
    right_norm = right.norm(dim=-1, keepdim=True)
    denominator = (left_norm * right_norm.T).clamp_min(float(eps))
    cosine = torch.clamp((left @ right.T) / denominator, -1.0, 1.0)
    one_minus_cosine = (1.0 - cosine).clamp_min(0.0)
    radial = torch.sinh(0.5 * (left_norm - right_norm.T))
    angular = 0.5 * torch.sinh(left_norm) * torch.sinh(right_norm.T) * one_minus_cosine
    sinh_half_distance = torch.sqrt(radial.square() + angular + float(eps) * float(eps))
    return 2.0 * torch.asinh(sinh_half_distance)


def hyperbolic_distance_matrix(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return hyperbolic_distance_tangent_matrix(logmap0(left), logmap0(right))


def hyperbolic_ranking_logits(
    base_coords: torch.Tensor,
    residual: torch.Tensor,
    anchor_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    if base_coords.shape != residual.shape:
        raise ValueError("base coordinates and residual table must align")
    tangent = base_coords + residual
    logits = -hyperbolic_distance_tangent_matrix(tangent[anchor_ids], tangent[candidate_ids])
    self_mask = candidate_ids.unsqueeze(0) == anchor_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def radial_hyperbolic_logits(
    base_coords: torch.Tensor,
    log_radius: torch.Tensor,
    anchor_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
    eps: float = 1e-12,
) -> torch.Tensor:
    if base_coords.ndim != 2:
        raise ValueError("radial base coordinates must be 2-D")
    if log_radius.ndim == 2 and log_radius.shape[1] == 1:
        log_radius = log_radius[:, 0]
    if log_radius.ndim != 1 or log_radius.shape[0] != base_coords.shape[0]:
        raise ValueError("log_radius must have one value per item")
    directions = F.normalize(base_coords, dim=-1, eps=float(eps))
    tangent = directions * torch.exp(log_radius).unsqueeze(-1)
    logits = -hyperbolic_distance_tangent_matrix(tangent[anchor_ids], tangent[candidate_ids])
    self_mask = candidate_ids.unsqueeze(0) == anchor_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def candidate_radial_hyperbolic_logits(
    base_coords: torch.Tensor,
    log_radius: torch.Tensor,
    anchor_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Query-fixed asymmetric hyperbolic ranking logits.

    Query tangent is the fixed unit v3 direction z_anchor (no learned query
    radius); candidate tangent is the learned-radial rho_candidate z_candidate.
    """
    if base_coords.ndim != 2:
        raise ValueError("candidate radial base coordinates must be 2-D")
    if log_radius.ndim == 2 and log_radius.shape[1] == 1:
        log_radius = log_radius[:, 0]
    if log_radius.ndim != 1 or log_radius.shape[0] != base_coords.shape[0]:
        raise ValueError("log_radius must have one value per item")
    directions = F.normalize(base_coords, dim=-1, eps=float(eps))
    candidate_tangent = directions * torch.exp(log_radius).unsqueeze(-1)
    query_tangent = directions[anchor_ids]
    logits = -hyperbolic_distance_tangent_matrix(
        query_tangent, candidate_tangent[candidate_ids]
    )
    self_mask = candidate_ids.unsqueeze(0) == anchor_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def _train_hyperbolic_radial_impl(
    base_coords: np.ndarray,
    valid: np.ndarray,
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = CANDIDATE_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
    validation_anchor_ids: np.ndarray | None = None,
    validation_target_ids: np.ndarray | None = None,
    validation_anchor_valid: np.ndarray | None = None,
    candidate_radius_only: bool = False,
):
    """Learn radial depths on frozen v3 directions (symmetric or candidate-only)."""
    logits_fn = (
        candidate_radial_hyperbolic_logits if candidate_radius_only else radial_hyperbolic_logits
    )
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    base = np.asarray(base_coords, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if base.ndim != 2 or base.shape[0] != mask.shape[0]:
        raise ValueError("base coordinates and validity mask must match")
    item_count, dim = base.shape
    if dim != COORD_DIM:
        raise ValueError("hyperbolic radial coordinates must have dimension 32")
    catalog_ids = np.asarray(catalog_ids, dtype=np.int64)
    if len(np.unique(catalog_ids)) != len(catalog_ids):
        raise ValueError("candidate catalog ids must be unique")
    in_catalog = np.zeros(item_count, dtype=bool)
    in_catalog[catalog_ids] = True
    if np.any(mask & ~in_catalog):
        raise ValueError("all valid base items must belong to the candidate catalog")
    catalog_index = {int(item): index for index, item in enumerate(catalog_ids)}
    base_t = torch.as_tensor(base, dtype=torch.float32, device=device_obj)
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    keep = np.asarray([
        bool(mask[int(anchor)]) and int(target) in catalog_index
        for anchor, target in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no hyperbolic radial event has a valid query direction")
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device_obj)
    log_radius = nn.Parameter(torch.zeros(item_count, device=device_obj))
    parameters = [log_radius]
    optimizer = torch.optim.AdamW(parameters, lr=float(lr), weight_decay=float(weight_decay))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            logits = logits_fn(
                base_t, log_radius, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
            )
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic radial loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[hyperbolic-radial] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    with torch.no_grad():
        directions = F.normalize(base_t, dim=-1, eps=1e-12)
        tangent_full = directions * torch.exp(log_radius).unsqueeze(-1)
        hyperbolic_full = expmap0(tangent_full)
        projected_raw = logmap0(hyperbolic_full).detach().cpu().numpy().astype(np.float32)
        coords = projected_raw.copy()
        coords[~mask] = 0.0
        hits = {1: 0, 5: 0, 10: 0}
        for start in range(0, event_count, int(batch_size)):
            chunk_anchor = anchor_t[start:start + int(batch_size)]
            chunk_target = target_t[start:start + int(batch_size)]
            logits = logits_fn(
                base_t, log_radius, chunk_anchor, catalog_t, self_logit=NO_SELF_LOGIT
            )
            for k in hits:
                top = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                hits[k] += int((top == chunk_target.unsqueeze(1)).any(dim=1).sum().item())
        accuracies = {f"top{k}": hits[k] / float(event_count) for k in hits}
        stats = {
            "events": int(event_count),
            "dropped_events": int(len(keep) - event_count),
            "catalog": int(len(catalog_ids)),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "hyperbolic_model": CANDIDATE_RADIAL_MODEL if candidate_radius_only else RADIAL_MODEL,
            "curvature": float(CURVATURE),
            "self_exclusion": True,
            "log_radius_mean": float(log_radius.detach().mean().cpu()),
            "log_radius_std": float(log_radius.detach().std().cpu()),
            "log_radius_min": float(log_radius.detach().min().cpu()),
            "log_radius_max": float(log_radius.detach().max().cpu()),
            "initial_loss": float(first_loss),
            "final_loss": float(last_loss),
            "training_top1": accuracies["top1"],
            "training_top5": accuracies["top5"],
            "training_top10": accuracies["top10"],
        }
        if validation_anchor_ids is not None and validation_target_ids is not None:
            v_anchor = np.asarray(validation_anchor_ids, dtype=np.int64)
            v_target = np.asarray(validation_target_ids, dtype=np.int64)
            if v_anchor.shape != v_target.shape:
                raise ValueError("validation anchor/target arrays must align")
            v_mask = (
                np.asarray(validation_anchor_valid, dtype=bool)
                if validation_anchor_valid is not None
                else mask[v_anchor]
            )
            v_keep = np.asarray([
                bool(v_mask[i]) and int(v_target[i]) in catalog_index and int(v_anchor[i]) < item_count
                for i in range(len(v_anchor))
            ])
            v_a = torch.as_tensor(v_anchor[v_keep], dtype=torch.long, device=device_obj)
            v_t = torch.as_tensor(
                np.asarray([catalog_index[int(t)] for t in v_target[v_keep]], dtype=np.int64),
                dtype=torch.long, device=device_obj,
            )
            v_hits = {1: 0, 5: 0, 10: 0}
            for start in range(0, len(v_a), int(batch_size)):
                chunk_anchor = v_a[start:start + int(batch_size)]
                chunk_target = v_t[start:start + int(batch_size)]
                logits = logits_fn(
                    base_t, log_radius, chunk_anchor, catalog_t, self_logit=NO_SELF_LOGIT
                )
                for k in v_hits:
                    top = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                    v_hits[k] += int((top == chunk_target.unsqueeze(1)).any(dim=1).sum().item())
            stats["validation_events"] = int(len(v_a))
            stats["outer_validation_top1"] = v_hits[1] / max(len(v_a), 1)
            stats["outer_validation_top5"] = v_hits[5] / max(len(v_a), 1)
            stats["outer_validation_top10"] = v_hits[10] / max(len(v_a), 1)
        valid_tangent = projected_raw[mask]
        norms = np.linalg.norm(valid_tangent.astype(np.float64), axis=1) if len(valid_tangent) else np.zeros(0)
        stats["tangent_norm_mean"] = float(norms.mean()) if len(norms) else 0.0
        stats["tangent_norm_p95"] = float(np.quantile(norms, 0.95)) if len(norms) else 0.0
        stats["tangent_norm_max"] = float(norms.max()) if len(norms) else 0.0
        tangent_np = tangent_full.detach().cpu().numpy()
        if mask.any():
            stats["logmap_expmap_roundtrip_max_abs"] = float(
                np.max(np.abs(projected_raw[mask] - tangent_np[mask]))
            )
            manifold = -hyperbolic_full[:, :1].square() + hyperbolic_full[:, 1:].square().sum(dim=-1, keepdim=True)
            stats["hyperboloid_constraint_max_abs"] = float(
                (manifold[mask] + 1.0).abs().max().item()
            )
        else:
            stats["logmap_expmap_roundtrip_max_abs"] = 0.0
            stats["hyperboloid_constraint_max_abs"] = 0.0
        stats["valid_catalog_items"] = int(mask[catalog_ids].sum())
    return coords, stats


def train_hyperbolic_radial(*args, **kwargs):
    return _train_hyperbolic_radial_impl(*args, candidate_radius_only=False, **kwargs)


def train_hyperbolic_candidate_radial(*args, **kwargs):
    return _train_hyperbolic_radial_impl(*args, candidate_radius_only=True, **kwargs)


def disentangled_hyperbolic_logits(
    base_coords: torch.Tensor,
    residual: torch.Tensor,
    log_radius: torch.Tensor,
    anchor_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Lorentz ranking logits with separated angular residual and radial depth."""
    if base_coords.ndim != 2 or base_coords.shape != residual.shape:
        raise ValueError("base coordinates and residual table must align")
    if log_radius.ndim == 2 and log_radius.shape[1] == 1:
        log_radius = log_radius[:, 0]
    if log_radius.ndim != 1 or log_radius.shape[0] != base_coords.shape[0]:
        raise ValueError("log_radius must have one value per item")
    directions = F.normalize(base_coords + residual, dim=-1, eps=float(eps))
    tangent = directions * torch.exp(log_radius).unsqueeze(-1)
    logits = -hyperbolic_distance_tangent_matrix(tangent[anchor_ids], tangent[candidate_ids])
    self_mask = candidate_ids.unsqueeze(0) == anchor_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def additive_disentangled_hyperbolic_logits(
    base_coords: torch.Tensor,
    residual: torch.Tensor,
    log_radius: torch.Tensor,
    anchor_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Lorentz ranking logits on additive radial-angular tangent u=(z+r)*exp(s)."""
    if base_coords.ndim != 2 or base_coords.shape != residual.shape:
        raise ValueError("base coordinates and residual table must align")
    if log_radius.ndim == 2 and log_radius.shape[1] == 1:
        log_radius = log_radius[:, 0]
    if log_radius.ndim != 1 or log_radius.shape[0] != base_coords.shape[0]:
        raise ValueError("log_radius must have one value per item")
    tangent = (base_coords + residual) * torch.exp(log_radius).unsqueeze(-1)
    logits = -hyperbolic_distance_tangent_matrix(tangent[anchor_ids], tangent[candidate_ids])
    self_mask = candidate_ids.unsqueeze(0) == anchor_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def radial_base_additive_hyperbolic_logits(
    base_coords: torch.Tensor,
    residual: torch.Tensor,
    log_radius: torch.Tensor,
    anchor_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Lorentz ranking logits on tangent u=exp(s)*z + r (radial scales base only)."""
    if base_coords.ndim != 2 or base_coords.shape != residual.shape:
        raise ValueError("base coordinates and residual table must align")
    if log_radius.ndim == 2 and log_radius.shape[1] == 1:
        log_radius = log_radius[:, 0]
    if log_radius.ndim != 1 or log_radius.shape[0] != base_coords.shape[0]:
        raise ValueError("log_radius must have one value per item")
    tangent = base_coords * torch.exp(log_radius).unsqueeze(-1) + residual
    logits = -hyperbolic_distance_tangent_matrix(tangent[anchor_ids], tangent[candidate_ids])
    self_mask = candidate_ids.unsqueeze(0) == anchor_ids.unsqueeze(1)
    return logits.masked_fill(self_mask, float(self_logit))


def _train_hyperbolic_disentangled_impl(
    base_coords: np.ndarray,
    valid: np.ndarray,
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = CANDIDATE_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
    validation_anchor_ids: np.ndarray | None = None,
    validation_target_ids: np.ndarray | None = None,
    validation_anchor_valid: np.ndarray | None = None,
    additive_direction: bool = False,
    radial_base_additive: bool = False,
):
    """Learn separate angular residual and radial depth on frozen v3 directions."""
    if radial_base_additive:
        logits_fn = radial_base_additive_hyperbolic_logits
    elif additive_direction:
        logits_fn = additive_disentangled_hyperbolic_logits
    else:
        logits_fn = disentangled_hyperbolic_logits
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    base = np.asarray(base_coords, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if base.ndim != 2 or base.shape[0] != mask.shape[0]:
        raise ValueError("base coordinates and validity mask must match")
    item_count, dim = base.shape
    if dim != COORD_DIM:
        raise ValueError("hyperbolic disentangled coordinates must have dimension 32")
    catalog_ids = np.asarray(catalog_ids, dtype=np.int64)
    if len(np.unique(catalog_ids)) != len(catalog_ids):
        raise ValueError("candidate catalog ids must be unique")
    in_catalog = np.zeros(item_count, dtype=bool)
    in_catalog[catalog_ids] = True
    if np.any(mask & ~in_catalog):
        raise ValueError("all valid base items must belong to the candidate catalog")
    catalog_index = {int(item): index for index, item in enumerate(catalog_ids)}
    base_t = torch.as_tensor(base, dtype=torch.float32, device=device_obj)
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    keep = np.asarray([
        bool(mask[int(anchor)]) and int(target) in catalog_index
        for anchor, target in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no hyperbolic disentangled event has a valid query direction")
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device_obj)
    residual = nn.Parameter(torch.zeros((item_count, dim), device=device_obj))
    log_radius = nn.Parameter(torch.zeros(item_count, device=device_obj))
    parameters = [residual, log_radius]
    optimizer = torch.optim.AdamW(parameters, lr=float(lr), weight_decay=float(weight_decay))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            logits = logits_fn(
                base_t, residual, log_radius, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
            )
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic disentangled loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[hyperbolic-disentangled] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    with torch.no_grad():
        if radial_base_additive:
            tangent_full = base_t * torch.exp(log_radius).unsqueeze(-1) + residual
        elif additive_direction:
            tangent_full = (base_t + residual) * torch.exp(log_radius).unsqueeze(-1)
        else:
            directions = F.normalize(base_t + residual, dim=-1, eps=1e-12)
            tangent_full = directions * torch.exp(log_radius).unsqueeze(-1)
        hyperbolic_full = expmap0(tangent_full)
        projected_raw = logmap0(hyperbolic_full).detach().cpu().numpy().astype(np.float32)
        coords = projected_raw.copy()
        coords[~mask] = 0.0
        hits = {1: 0, 5: 0, 10: 0}
        for start in range(0, event_count, int(batch_size)):
            chunk_anchor = anchor_t[start:start + int(batch_size)]
            chunk_target = target_t[start:start + int(batch_size)]
            logits = logits_fn(
                base_t, residual, log_radius, chunk_anchor, catalog_t, self_logit=NO_SELF_LOGIT
            )
            for k in hits:
                top = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                hits[k] += int((top == chunk_target.unsqueeze(1)).any(dim=1).sum().item())
        accuracies = {f"top{k}": hits[k] / float(event_count) for k in hits}
        residual_valid = residual.detach().cpu().numpy()[mask].astype(np.float64)
        residual_norms = np.linalg.norm(residual_valid, axis=1) if len(residual_valid) else np.zeros(0)
        stats = {
            "events": int(event_count),
            "dropped_events": int(len(keep) - event_count),
            "catalog": int(len(catalog_ids)),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "hyperbolic_model": (
                RADIAL_BASE_ADDITIVE_MODEL
                if radial_base_additive
                else (ADDITIVE_DISENTANGLED_MODEL if additive_direction else DISENTANGLED_MODEL)
            ),
            "curvature": float(CURVATURE),
            "self_exclusion": True,
            "residual_norm_mean": float(residual_norms.mean()) if len(residual_norms) else 0.0,
            "residual_norm_max": float(residual_norms.max()) if len(residual_norms) else 0.0,
            "residual_norm_p95": float(np.quantile(residual_norms, 0.95)) if len(residual_norms) else 0.0,
            "log_radius_mean": float(log_radius.detach().mean().cpu()),
            "log_radius_std": float(log_radius.detach().std().cpu()),
            "log_radius_min": float(log_radius.detach().min().cpu()),
            "log_radius_max": float(log_radius.detach().max().cpu()),
            "initial_loss": float(first_loss),
            "final_loss": float(last_loss),
            "training_top1": accuracies["top1"],
            "training_top5": accuracies["top5"],
            "training_top10": accuracies["top10"],
        }
        if validation_anchor_ids is not None and validation_target_ids is not None:
            v_anchor = np.asarray(validation_anchor_ids, dtype=np.int64)
            v_target = np.asarray(validation_target_ids, dtype=np.int64)
            if v_anchor.shape != v_target.shape:
                raise ValueError("validation anchor/target arrays must align")
            v_mask = (
                np.asarray(validation_anchor_valid, dtype=bool)
                if validation_anchor_valid is not None
                else mask[v_anchor]
            )
            v_keep = np.asarray([
                bool(v_mask[i]) and int(v_target[i]) in catalog_index and int(v_anchor[i]) < item_count
                for i in range(len(v_anchor))
            ])
            v_a = torch.as_tensor(v_anchor[v_keep], dtype=torch.long, device=device_obj)
            v_t = torch.as_tensor(
                np.asarray([catalog_index[int(t)] for t in v_target[v_keep]], dtype=np.int64),
                dtype=torch.long, device=device_obj,
            )
            v_hits = {1: 0, 5: 0, 10: 0}
            for start in range(0, len(v_a), int(batch_size)):
                chunk_anchor = v_a[start:start + int(batch_size)]
                chunk_target = v_t[start:start + int(batch_size)]
                logits = logits_fn(
                    base_t, residual, log_radius, chunk_anchor, catalog_t, self_logit=NO_SELF_LOGIT
                )
                for k in v_hits:
                    top = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                    v_hits[k] += int((top == chunk_target.unsqueeze(1)).any(dim=1).sum().item())
            stats["validation_events"] = int(len(v_a))
            stats["outer_validation_top1"] = v_hits[1] / max(len(v_a), 1)
            stats["outer_validation_top5"] = v_hits[5] / max(len(v_a), 1)
            stats["outer_validation_top10"] = v_hits[10] / max(len(v_a), 1)
        valid_tangent = projected_raw[mask]
        norms = np.linalg.norm(valid_tangent.astype(np.float64), axis=1) if len(valid_tangent) else np.zeros(0)
        stats["tangent_norm_mean"] = float(norms.mean()) if len(norms) else 0.0
        stats["tangent_norm_p95"] = float(np.quantile(norms, 0.95)) if len(norms) else 0.0
        stats["tangent_norm_max"] = float(norms.max()) if len(norms) else 0.0
        tangent_np = tangent_full.detach().cpu().numpy()
        if mask.any():
            stats["logmap_expmap_roundtrip_max_abs"] = float(
                np.max(np.abs(projected_raw[mask] - tangent_np[mask]))
            )
            manifold = -hyperbolic_full[:, :1].square() + hyperbolic_full[:, 1:].square().sum(dim=-1, keepdim=True)
            stats["hyperboloid_constraint_max_abs"] = float(
                (manifold[mask] + 1.0).abs().max().item()
            )
        else:
            stats["logmap_expmap_roundtrip_max_abs"] = 0.0
            stats["hyperboloid_constraint_max_abs"] = 0.0
        stats["valid_catalog_items"] = int(mask[catalog_ids].sum())
    return coords, stats


def train_hyperbolic_disentangled(*args, **kwargs):
    return _train_hyperbolic_disentangled_impl(*args, additive_direction=False, **kwargs)


def train_hyperbolic_additive_disentangled(*args, **kwargs):
    return _train_hyperbolic_disentangled_impl(*args, additive_direction=True, **kwargs)


def train_hyperbolic_radial_base_additive(*args, **kwargs):
    return _train_hyperbolic_disentangled_impl(*args, radial_base_additive=True, **kwargs)


def canonicalize_tangent_coords(
    coords,
    valid,
    *,
    target_mean_norm: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Uniformly rescale valid origin-tangent vectors to a canonical mean norm.

    The hyperbolic radial ranking is unchanged; this only fixes the scale of the
    exported fixed readout target so its mean tangent radius matches the v3
    unit-norm reference target instead of drifting with the learned radial depth.
    """
    array = np.asarray(coords, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if array.ndim != 2:
        raise ValueError("tangent coordinates must be 2-D")
    if mask.shape != (array.shape[0],):
        raise ValueError("tangent validity mask must align with rows")
    if not mask.any():
        raise ValueError("at least one valid tangent coordinate is required")
    if not np.isfinite(array).all():
        raise ValueError("tangent coordinates contain non-finite values")
    if not np.isfinite(target_mean_norm) or float(target_mean_norm) <= 0.0:
        raise ValueError("target mean norm must be positive and finite")
    valid_coords = array[mask].astype(np.float64)
    norms = np.linalg.norm(valid_coords, axis=1)
    if np.any(norms <= 1e-8):
        raise ValueError("valid tangent coordinates must have positive norm")
    mean_radius = float(norms.mean())
    scale = float(target_mean_norm) / mean_radius
    scaled = np.zeros_like(array, dtype=np.float32)
    scaled[mask] = (valid_coords * scale).astype(np.float32)
    post_norms = np.linalg.norm(scaled[mask].astype(np.float64), axis=1)
    return scaled, {
        "mean_radius_pre_scale": mean_radius,
        "canonical_tangent_scale": scale,
        "mean_radius_post_scale": float(post_norms.mean()),
    }


def hyperbolic_query_candidate_logits(
    base_coords: torch.Tensor,
    anchor_ids: torch.Tensor,
    candidate_tangent: torch.Tensor,
    query_log_scale: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    if base_coords.ndim != 2 or candidate_tangent.ndim != 2:
        raise ValueError("query and candidate coordinates must be 2-D")
    if base_coords.shape[1] != candidate_tangent.shape[1]:
        raise ValueError("query and candidate dimensions must match")
    query_tangent = base_coords[anchor_ids] * torch.exp(query_log_scale).clamp_min(float(eps))
    return -hyperbolic_distance_tangent_matrix(query_tangent, candidate_tangent)


def train_hyperbolic_query_candidate(
    base_coords: np.ndarray,
    valid: np.ndarray,
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = CANDIDATE_WEIGHT_DECAY,
    query_weight_decay: float | None = None,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
    validation_anchor_ids: np.ndarray | None = None,
    validation_target_ids: np.ndarray | None = None,
    validation_anchor_valid: np.ndarray | None = None,
):
    """Learn hyperbolic candidate coords ranked by Lorentz distance from scaled fused motif queries."""
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    base = np.asarray(base_coords, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if base.ndim != 2 or base.shape[0] != mask.shape[0]:
        raise ValueError("base coordinates and validity mask must match")
    item_count, dim = base.shape
    if dim != COORD_DIM:
        raise ValueError("hyperbolic tangent coordinates must have dimension 32")
    catalog_ids = np.asarray(catalog_ids, dtype=np.int64)
    if len(np.unique(catalog_ids)) != len(catalog_ids):
        raise ValueError("candidate catalog ids must be unique")
    in_catalog = np.zeros(item_count, dtype=bool)
    in_catalog[catalog_ids] = True
    if np.any(mask & ~in_catalog):
        raise ValueError("all valid base items must belong to the candidate catalog")
    catalog_index = {int(item): index for index, item in enumerate(catalog_ids)}
    base_t = torch.as_tensor(base, dtype=torch.float32, device=device_obj)
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    keep = np.asarray([
        bool(mask[int(anchor)]) and int(target) in catalog_index
        for anchor, target in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no hyperbolic query-candidate event has a valid query coordinate")
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device_obj)
    query_wd = float(weight_decay if query_weight_decay is None else query_weight_decay)
    candidates = nn.Embedding(len(catalog_ids), dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    query_log_scale = nn.Parameter(torch.zeros(1, device=device_obj))
    candidate_parameters = list(candidates.parameters())
    query_parameters = [query_log_scale]
    parameters = candidate_parameters + query_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": candidate_parameters, "weight_decay": float(weight_decay)},
            {"params": query_parameters, "weight_decay": query_wd},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            logits = hyperbolic_query_candidate_logits(
                base_t, batch_anchor, candidates.weight, query_log_scale
            )
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic query-candidate loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[hyperbolic-qc] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    candidates.eval()
    with torch.no_grad():
        candidate_tangent = candidates.weight.detach()
        hyperbolic_candidates = expmap0(candidate_tangent)
        projected = logmap0(hyperbolic_candidates).detach().cpu().numpy().astype(np.float32)
        coords = np.zeros((item_count, dim), dtype=np.float32)
        coords[catalog_ids] = projected
        coords[~mask] = 0.0
        hits = {1: 0, 5: 0, 10: 0}
        for start in range(0, event_count, int(batch_size)):
            chunk_anchor = anchor_t[start:start + int(batch_size)]
            chunk_target = target_t[start:start + int(batch_size)]
            logits = hyperbolic_query_candidate_logits(
                base_t, chunk_anchor, candidates.weight, query_log_scale
            )
            for k in hits:
                top = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                hits[k] += int((top == chunk_target.unsqueeze(1)).any(dim=1).sum().item())
        accuracies = {f"top{k}": hits[k] / float(event_count) for k in hits}
        query_scale = float(torch.exp(query_log_scale.detach()).cpu())
        stats = {
            "events": int(event_count),
            "dropped_events": int(len(keep) - event_count),
            "catalog": int(len(catalog_ids)),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "query_weight_decay": query_wd,
            "hyperbolic_model": HYPERBOLIC_MODEL,
            "curvature": float(CURVATURE),
            "query_log_scale": float(query_log_scale.detach().cpu()),
            "query_scale": query_scale,
            "initial_loss": float(first_loss),
            "final_loss": float(last_loss),
            "training_top1": accuracies["top1"],
            "training_top5": accuracies["top5"],
            "training_top10": accuracies["top10"],
        }
        if validation_anchor_ids is not None and validation_target_ids is not None:
            v_anchor = np.asarray(validation_anchor_ids, dtype=np.int64)
            v_target = np.asarray(validation_target_ids, dtype=np.int64)
            if v_anchor.shape != v_target.shape:
                raise ValueError("validation anchor/target arrays must align")
            v_mask = (
                np.asarray(validation_anchor_valid, dtype=bool)
                if validation_anchor_valid is not None
                else mask[v_anchor]
            )
            v_keep = np.asarray([
                bool(v_mask[i]) and int(v_target[i]) in catalog_index and int(v_anchor[i]) < item_count
                for i in range(len(v_anchor))
            ])
            v_a = torch.as_tensor(v_anchor[v_keep], dtype=torch.long, device=device_obj)
            v_t = torch.as_tensor(
                np.asarray([catalog_index[int(t)] for t in v_target[v_keep]], dtype=np.int64),
                dtype=torch.long, device=device_obj,
            )
            v_hits = {1: 0, 5: 0, 10: 0}
            for start in range(0, len(v_a), int(batch_size)):
                chunk_anchor = v_a[start:start + int(batch_size)]
                chunk_target = v_t[start:start + int(batch_size)]
                logits = hyperbolic_query_candidate_logits(
                    base_t, chunk_anchor, candidates.weight, query_log_scale
                )
                for k in v_hits:
                    top = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                    v_hits[k] += int((top == chunk_target.unsqueeze(1)).any(dim=1).sum().item())
            stats["validation_events"] = int(len(v_a))
            stats["outer_validation_top1"] = v_hits[1] / max(len(v_a), 1)
            stats["outer_validation_top5"] = v_hits[5] / max(len(v_a), 1)
            stats["outer_validation_top10"] = v_hits[10] / max(len(v_a), 1)
        valid_tangent = projected[mask[catalog_ids]]
        norms = np.linalg.norm(valid_tangent.astype(np.float64), axis=1) if len(valid_tangent) else np.zeros(0)
        stats["tangent_norm_mean"] = float(norms.mean()) if len(norms) else 0.0
        stats["tangent_norm_p95"] = float(np.quantile(norms, 0.95)) if len(norms) else 0.0
        stats["tangent_norm_max"] = float(norms.max()) if len(norms) else 0.0
        stats["logmap_expmap_roundtrip_max_abs"] = float(
            np.max(np.abs(projected - candidate_tangent.detach().cpu().numpy()))
        )
        manifold = (
            -hyperbolic_candidates[:, :1].square()
            + hyperbolic_candidates[:, 1:].square().sum(dim=-1, keepdim=True)
        )
        stats["hyperboloid_constraint_max_abs"] = float((manifold + 1.0).abs().max().item())
        stats["valid_catalog_items"] = int(mask[catalog_ids].sum())
    return coords, stats


def train_hyperbolic_residual(
    base_coords: np.ndarray,
    valid: np.ndarray,
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = CANDIDATE_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
    validation_anchor_ids: np.ndarray | None = None,
    validation_target_ids: np.ndarray | None = None,
    validation_anchor_valid: np.ndarray | None = None,
):
    """Learn hyperbolic tangent residuals on the fixed v3 item coordinates via Lorentz distance ranking."""
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    base = np.asarray(base_coords, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if base.ndim != 2 or base.shape[0] != mask.shape[0]:
        raise ValueError("base coordinates and validity mask must have matching item rows")
    item_count, dim = base.shape
    if dim != COORD_DIM:
        raise ValueError("hyperbolic tangent coordinates must have dimension 32")
    base_t = torch.as_tensor(base, dtype=torch.float32, device=device_obj)
    valid_t = torch.as_tensor(mask, dtype=torch.bool, device=device_obj)
    catalog_ids = np.asarray(catalog_ids, dtype=np.int64)
    if len(np.unique(catalog_ids)) != len(catalog_ids):
        raise ValueError("candidate catalog ids must be unique")
    catalog_index = {int(item): index for index, item in enumerate(catalog_ids)}
    catalog_t = torch.as_tensor(catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    keep = np.asarray([
        bool(mask[int(anchor)]) and int(target) in catalog_index
        for anchor, target in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no hyperbolic ranking event has a valid base coordinate")
    target_index = np.asarray([catalog_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_t = torch.as_tensor(target_index, dtype=torch.long, device=device_obj)

    residual = nn.Embedding(item_count, dim).to(device_obj)
    nn.init.zeros_(residual.weight)
    parameters = list(residual.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=float(lr), weight_decay=float(weight_decay))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        residual.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target = target_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            logits = hyperbolic_ranking_logits(
                base_t, residual.weight, batch_anchor, catalog_t, self_logit=NO_SELF_LOGIT
            )
            loss = F.cross_entropy(logits, batch_target)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[hyperbolic] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    residual.eval()
    with torch.no_grad():
        tangent_full = base_t + residual.weight
        hyperbolic_full = expmap0(tangent_full)
        projected_raw = logmap0(hyperbolic_full).detach().cpu().numpy().astype(np.float32)
        projected = projected_raw.copy()
        projected[~mask] = 0.0
        hits = {1: 0, 5: 0, 10: 0}
        for start in range(0, event_count, int(batch_size)):
            chunk_anchor = anchor_t[start:start + int(batch_size)]
            chunk_target = target_t[start:start + int(batch_size)]
            logits = hyperbolic_ranking_logits(
                base_t, residual.weight, chunk_anchor, catalog_t, self_logit=NO_SELF_LOGIT
            )
            for k in hits:
                top = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                hits[k] += int((top == chunk_target.unsqueeze(1)).any(dim=1).sum().item())
        accuracies = {f"top{k}": hits[k] / float(event_count) for k in hits}
        stats = {
            "events": int(event_count),
            "dropped_events": int(len(keep) - event_count),
            "catalog": int(len(catalog_ids)),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "hyperbolic_model": HYPERBOLIC_MODEL,
            "curvature": float(CURVATURE),
            "self_exclusion": True,
            "initial_loss": float(first_loss),
            "final_loss": float(last_loss),
            "training_top1": accuracies["top1"],
            "training_top5": accuracies["top5"],
            "training_top10": accuracies["top10"],
        }
        if validation_anchor_ids is not None and validation_target_ids is not None:
            v_anchor = np.asarray(validation_anchor_ids, dtype=np.int64)
            v_target = np.asarray(validation_target_ids, dtype=np.int64)
            if v_anchor.shape != v_target.shape:
                raise ValueError("validation anchor/target arrays must align")
            v_mask = (
                np.asarray(validation_anchor_valid, dtype=bool)
                if validation_anchor_valid is not None
                else mask[v_anchor]
            )
            v_keep = np.asarray([
                bool(v_mask[i]) and int(v_target[i]) in catalog_index and int(v_anchor[i]) < item_count
                for i in range(len(v_anchor))
            ])
            v_a = torch.as_tensor(v_anchor[v_keep], dtype=torch.long, device=device_obj)
            v_t = torch.as_tensor(
                np.asarray([catalog_index[int(t)] for t in v_target[v_keep]], dtype=np.int64),
                dtype=torch.long, device=device_obj,
            )
            v_hits = {1: 0, 5: 0, 10: 0}
            for start in range(0, len(v_a), int(batch_size)):
                chunk_anchor = v_a[start:start + int(batch_size)]
                chunk_target = v_t[start:start + int(batch_size)]
                logits = hyperbolic_ranking_logits(
                    base_t, residual.weight, chunk_anchor, catalog_t, self_logit=NO_SELF_LOGIT
                )
                for k in v_hits:
                    top = torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                    v_hits[k] += int((top == chunk_target.unsqueeze(1)).any(dim=1).sum().item())
            stats["validation_events"] = int(len(v_a))
            stats["outer_validation_top1"] = v_hits[1] / max(len(v_a), 1)
            stats["outer_validation_top5"] = v_hits[5] / max(len(v_a), 1)
            stats["outer_validation_top10"] = v_hits[10] / max(len(v_a), 1)
        finite_norms = projected[mask].astype(np.float64)
        norms = np.linalg.norm(finite_norms, axis=1) if len(finite_norms) else np.zeros(0)
        stats["tangent_norm_mean"] = float(norms.mean()) if len(norms) else 0.0
        stats["tangent_norm_p95"] = float(np.quantile(norms, 0.95)) if len(norms) else 0.0
        stats["tangent_norm_max"] = float(norms.max()) if len(norms) else 0.0
        tangent_np = tangent_full.detach().cpu().numpy()
        if mask.any():
            stats["logmap_expmap_roundtrip_max_abs"] = float(
                np.max(np.abs(projected_raw[mask] - tangent_np[mask]))
            )
            manifold = -hyperbolic_full[:, :1].square() + hyperbolic_full[:, 1:].square().sum(dim=-1, keepdim=True)
            stats["hyperboloid_constraint_max_abs"] = float(
                (manifold[mask] + 1.0).abs().max().item()
            )
        else:
            stats["logmap_expmap_roundtrip_max_abs"] = 0.0
            stats["hyperboloid_constraint_max_abs"] = 0.0
    return projected, stats


class HyperbolicTarget:
    """Hash-bound frozen 32-d hyperbolic-tangent target for the Stage2 trainer."""

    REQUIRED = {"coords", "valid", "item_ids", "content_digest", "graph_sha256",
                "train_sha256", "items_sha256", "embedding_sha256", "seed",
                "coord_dim", "second_order", "fusion_epochs", "fusion_batch_size",
                "event_count", "catalog_size", "target_space", "curvature",
                "base_target_sha256", "base_target_digest"}
    HASH_KEYS = ("graph_sha256", "train_sha256", "items_sha256", "embedding_sha256")

    def __init__(self, path_map: str | Path | None = None, *, verify_sha: bool = True,
                 verify_digest: bool = True) -> None:
        if path_map is None:
            self.path = repo_root().joinpath(*TARGET_REL)
        else:
            self.path = Path(path_map)
        if not self.path.is_file():
            raise FileNotFoundError("missing MotifGraphSID hyperbolic target: " + str(self.path))
        if verify_sha:
            if TARGET_SHA256 == "PENDING":
                raise ValueError("MotifGraphSID hyperbolic target sha256 constant is unset")
            verify_file_sha256(self.path, TARGET_SHA256, "hyperbolic motif target")
        with np.load(self.path, allow_pickle=False) as data:
            missing = self.REQUIRED.difference(data.files)
            if missing:
                raise ValueError("hyperbolic target lacks " + ", ".join(sorted(missing)))
            self.coords = np.asarray(data["coords"], dtype=np.float32)
            self.valid = np.asarray(data["valid"], dtype=np.uint8).astype(bool)
            self.item_ids = np.asarray(data["item_ids"], dtype=np.int64)
            self.digest = str(data["content_digest"].item())
            self.hashes = {key: str(data[key].item()) for key in self.HASH_KEYS}
            self.target_space = str(data["target_space"].item())
            self.curvature = float(data["curvature"].item())
            self.base_target_sha256 = str(data["base_target_sha256"].item())
            self.base_target_digest = str(data["base_target_digest"].item())
            self.seed = int(data["seed"].item())
            self.coord_dim = int(data["coord_dim"].item())
            self.second_order = float(data["second_order"].item())
            self.fusion_epochs = int(data["fusion_epochs"].item())
            self.fusion_batch_size = int(data["fusion_batch_size"].item())
            self.event_count = int(data["event_count"].item())
            self.catalog_size = int(data["catalog_size"].item())
        if self.coords.ndim != 2 or self.coords.shape[1] != self.coord_dim:
            raise ValueError("hyperbolic coordinate shape mismatch")
        if self.coord_dim != COORD_DIM:
            raise ValueError("unexpected MotifGraphSID coordinate dimension")
        if self.valid.shape != (self.coords.shape[0],) or self.item_ids.shape != (self.coords.shape[0],):
            raise ValueError("hyperbolic target mask/item mapping shape mismatch")
        if not np.array_equal(np.sort(self.item_ids), np.arange(len(self.item_ids), dtype=np.int64)):
            raise ValueError("hyperbolic target item mapping is not contiguous")
        expected = {"graph_sha256": GRAPH_SHA256, "train_sha256": TRAIN_SHA256,
                    "items_sha256": ITEMS_SHA256, "embedding_sha256": EMBEDDING_SHA256}
        if self.hashes != expected:
            raise ValueError("hyperbolic target input hashes disagree with frozen identities")
        if self.target_space != TARGET_SPACE:
            raise ValueError("unexpected hyperbolic target space")
        if abs(self.curvature - CURVATURE) > 1e-12:
            raise ValueError("hyperbolic target curvature mismatch")
        if self.base_target_sha256 != BASE_TARGET_SHA256 or self.base_target_digest != BASE_TARGET_DIGEST:
            raise ValueError("hyperbolic base target identity mismatch")
        if np.any(~np.isfinite(self.coords)):
            raise ValueError("hyperbolic target contains non-finite coordinates")
        if np.any(self.coords[~self.valid] != 0.0):
            raise ValueError("invalid hyperbolic target rows must be zero")
        if self.valid.any() and np.any(
            np.linalg.norm(self.coords[self.valid], axis=1) <= 1e-8
        ):
            raise ValueError("valid hyperbolic target rows must be non-zero")
        if verify_digest:
            header = {
                "seed": self.seed, "coord_dim": self.coord_dim,
                "second_order": self.second_order,
                "fusion_epochs": self.fusion_epochs,
                "fusion_batch_size": self.fusion_batch_size,
                "event_count": self.event_count,
                "catalog_size": self.catalog_size,
                "target_space": self.target_space,
                "curvature": self.curvature,
                "base_target_sha256": self.base_target_sha256,
                "base_target_digest": self.base_target_digest,
                **self.hashes,
            }
            actual = compute_target_digest(self.coords, self.valid.astype(np.uint8),
                                           self.item_ids, header)
            if actual != self.digest:
                raise ValueError("hyperbolic target content digest mismatch")
            if TARGET_DIGEST != "PENDING" and self.digest != TARGET_DIGEST:
                raise ValueError("hyperbolic target digest disagrees with frozen identity")

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.from_numpy(self.coords).to(device),
                torch.from_numpy(self.valid.astype(np.bool_)).to(device))



def build_readout(input_dim: int, output_dim: int = COORD_DIM) -> nn.Linear:
    head = nn.Linear(int(input_dim), int(output_dim), bias=True)
    nn.init.xavier_normal_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def structure_distillation_loss(head: nn.Module, quantized: torch.Tensor,
                                target: torch.Tensor, valid: torch.Tensor, *,
                                weight: float = 1.0, delta: float = HUBER_DELTA) -> torch.Tensor:
    """Mean Huber loss over valid rows/components, multiplied by ``weight``."""
    if float(weight) == 0.0:
        return quantized.sum() * 0.0
    prediction = head(quantized)
    mask = valid.to(dtype=torch.bool)
    if not bool(mask.any()):
        return prediction.sum() * 0.0
    diff = prediction[mask] - target[mask]
    absolute = diff.abs()
    huber = torch.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta)
    return float(weight) * huber.mean()


def attention_weighted_live_view_reverse_kl_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Reverse hyperbolic KL from the live fused-anchor Lorentz prototype
    student to an attention-weighted probability-space teacher built from
    LIVE per-view Lorentz prototype distributions over the valid self-excluded
    support P.

    Teacher per-view logits use live view directions against detached fused
    prototypes; detached normalized attention weights aggregate live per-view
    probabilities. The student reuses or computes live fused-anchor Lorentz
    prototype logits against detached prototypes with the same self mask.
    The divergence is reverse KL(q || p) rather than forward KL(p || q).
    Gradients flow to live view projections and live fused anchor rows;
    attention weights and prototypes receive zero consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_probs = []
    for view_dir in view_directions:
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite live-view hyperbolic teacher logits")
        view_probs.append(torch.softmax(view_logits, dim=1))
    teacher_probs = (
        weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
    ).sum(dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite live-view hyperbolic student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    student_probs = torch.exp(student_log_probs)
    return (
        student_probs * (student_log_probs - teacher_log_probs)
    ).sum(dim=1).mean()


def train_attention_weighted_live_view_reverse_kl_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus an attention-weighted reverse-KL hyperbolic reverse-consensus
    term over the self-excluded valid prototype support P at fixed unit weight
    1.0.

    The teacher is the detached-attention probability-space aggregation of LIVE
    per-view Lorentz prototype distributions against detached fused-unit
    prototypes; the student is the live fused-anchor Lorentz prototype
    distribution reusing live stop-gradient prototype CE logits. The divergence
    is reverse KL(q || p). The Euclidean reverse-consensus branch is absent.
    Consistency gradients reach live view projections and live fused anchor
    rows; attention weights, fused prototypes and candidate table receive zero
    reverse-consensus gradient. Hyperbolic geometry stays strictly in
    next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_reverse_kl_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v121-reverse-kl-live-view-hyperbolic-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_reverse_kl_hyperbolic_reverse_consensus": True,
        "live_view_uniform_probability_mean_hyperbolic_reverse_consensus": False,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_reverse_kl": True,
        "reverse_consensus_hyperbolic_uniform_probability_mean": False,
        "reverse_consensus_hyperbolic_logit_consensus": False,
        "reverse_consensus_hyperbolic_per_view_kl": False,
        "reverse_consensus_hyperbolic_live_prototype": False,
        "reverse_consensus_hyperbolic_symmetric_kl": False,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_prototype_gradient": False,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_REVERSE_KL_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def attention_weighted_live_view_geometric_mean_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed hyperbolic KL from an attention-weighted geometric-mean
    (log-opinion-pool) teacher built from LIVE per-view Lorentz prototype
    distributions to the live fused-anchor Lorentz prototype student over the
    valid self-excluded support P.

    Per-view teacher logits use live view directions against detached fused
    prototypes; detached normalized attention weights w_{i,v} combine per-view
    log probabilities as sum_v w_{i,v} log p_{i,v}, followed by self-excluded
    normalization (geometric mean / product-of-experts consensus in probability
    space). The student reuses or computes live fused-anchor Lorentz prototype
    logits against detached prototypes with the same self mask. The divergence
    is forward KL(p_teacher || p_student). Gradients flow to live view
    projections and live fused anchor rows; attention weights and prototypes
    receive zero consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_log_probs = []
    for view_dir in view_directions:
        view_anchor = view_dir[anchor_item_ids].to(dtype=fused_directions.dtype)
        view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite live-view hyperbolic teacher logits")
        view_log_probs.append(torch.log_softmax(view_logits, dim=1))
    pooled_log_probs = (
        weights.unsqueeze(-1) * torch.stack(view_log_probs, dim=1)
    ).sum(dim=1)
    pooled_log_probs = pooled_log_probs.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(pooled_log_probs).all()):
        raise RuntimeError("non-finite geometric-mean hyperbolic teacher log-probabilities")
    teacher_log_probs = torch.log_softmax(pooled_log_probs, dim=1)
    teacher_probs = torch.exp(teacher_log_probs)
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite live-view hyperbolic student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def train_attention_weighted_live_view_geometric_mean_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with the v3 main next-item ranking objective unchanged
    (full-catalog Euclidean CE + valid-catalog stop-gradient Lorentz prototype
    CE), plus an attention-weighted geometric-mean (log-opinion-pool)
    hyperbolic reverse-consensus KL over the self-excluded valid prototype
    support P at fixed unit weight 1.0.

    The teacher aggregates LIVE per-view Lorentz prototype distributions
    against detached fused-unit prototypes via detached normalized attention
    weights in log-probability space: log p_teacher is the attention-weighted
    geometric mean of per-view probabilities, normalized after self exclusion.
    The student is the live fused-anchor Lorentz prototype distribution reusing
    live stop-gradient prototype CE logits. Consistency gradients reach live
    view projections and live fused anchor rows; attention weights, fused
    prototypes and candidate table receive zero reverse-consensus gradient.
    Hyperbolic geometry stays strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_geometric_mean_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v122-geometric-mean-live-view-hyperbolic-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_geometric_mean_hyperbolic_reverse_consensus": True,
        "attention_weighted_live_view_reverse_kl_hyperbolic_reverse_consensus": False,
        "live_view_uniform_probability_mean_hyperbolic_reverse_consensus": False,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_geometric_mean_log_opinion_pool_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_geometric_mean_log_opinion_pool": True,
        "reverse_consensus_hyperbolic_reverse_kl": False,
        "reverse_consensus_hyperbolic_uniform_probability_mean": False,
        "reverse_consensus_hyperbolic_logit_consensus": False,
        "reverse_consensus_hyperbolic_per_view_kl": False,
        "reverse_consensus_hyperbolic_live_prototype": False,
        "reverse_consensus_hyperbolic_symmetric_kl": False,
        "reverse_consensus_hyperbolic_teacher_views_detached": False,
        "reverse_consensus_hyperbolic_teacher_views_gradient": True,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": False,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": True,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_prototype_gradient": False,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_GEOMETRIC_MEAN_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def attention_weighted_live_view_detached_teacher_reverse_consensus_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed hyperbolic KL from an attention-weighted probability-space
    teacher built from DETACHED per-view teacher directions against detached
    fused prototypes to the LIVE fused-anchor Lorentz prototype student over
    the valid self-excluded support P.

    Only the per-view teacher view anchor directions are detached; attention
    weights and fused prototypes remain detached, the live fused-anchor student
    reuses or computes stop-gradient-prototype Lorentz logits, and the
    divergence is forward KL(p_teacher || p_student). Consistency gradients
    reach live fused anchor rows only; view projections, attention weights and
    prototypes receive zero consistency gradient.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor of size >= 2")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    view_probs = []
    for view_dir in view_directions:
        view_anchor = view_dir.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
        view_logits = view_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(view_logits).all()):
            raise RuntimeError("non-finite detached-view hyperbolic teacher logits")
        view_probs.append(torch.softmax(view_logits, dim=1))
    teacher_probs = (
        weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
    ).sum(dim=1)
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions,
            anchor_item_ids,
            prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (
            int(anchor_item_ids.numel()),
            int(prototype_catalog_ids.numel()),
        )
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(prototype_logits).all()):
        raise RuntimeError("non-finite live fused-anchor hyperbolic student logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def train_attention_weighted_live_view_detached_teacher_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
    views: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    *,
    anchor_ids: np.ndarray,
    target_ids: np.ndarray,
    full_catalog_ids: np.ndarray,
    prototype_catalog_ids: np.ndarray,
    epochs: int = FUSION_EPOCHS,
    batch_size: int = FUSION_BATCH_SIZE,
    lr: float = FUSION_LR,
    weight_decay: float = FUSION_WEIGHT_DECAY,
    seed: int = SEED,
    device: str | torch.device = "cpu",
    log_every: int = 0,
):
    """Train ViewFusion with v3 main next-item ranking objective unchanged
    plus v111 arithmetic-probability-mean forward-KL hyperbolic reverse
    consensus whose per-view teacher directions are detached.

    The live fused-anchor student reuses live stop-gradient prototype CE
    logits; attention weights and fused prototypes are detached. Detaching the
    teacher view anchors removes consistency gradients from view projections
    while preserving v3 main CE gradient paths. Hyperbolic geometry stays
    strictly in next-item ranking.
    """
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    views_t = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=device_obj) for v in views]
    valid_t = [torch.as_tensor(np.asarray(v, dtype=bool), device=device_obj) for v in valid]
    fusion = ViewFusion().to(device_obj)
    full_catalog_ids = np.asarray(full_catalog_ids, dtype=np.int64)
    prototype_catalog_ids = np.asarray(prototype_catalog_ids, dtype=np.int64)
    if len(np.unique(full_catalog_ids)) != len(full_catalog_ids):
        raise ValueError("full catalog ids must be unique")
    if len(np.unique(prototype_catalog_ids)) != len(prototype_catalog_ids):
        raise ValueError("prototype catalog ids must be unique")
    full_index = {int(item): index for index, item in enumerate(full_catalog_ids)}
    prototype_index = {int(item): index for index, item in enumerate(prototype_catalog_ids)}
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
    target_ids = np.asarray(target_ids, dtype=np.int64)
    if anchor_ids.shape != target_ids.shape:
        raise ValueError("anchor/target event arrays must align")
    with torch.no_grad():
        _, item_valid = fusion(views_t, valid_t)
        valid_cpu = item_valid.detach().cpu().numpy()
    keep = np.asarray([
        bool(valid_cpu[int(a)]) and int(t) in full_index and int(t) in prototype_index
        for a, t in zip(anchor_ids, target_ids)
    ])
    anchor_ids = anchor_ids[keep]
    target_ids = target_ids[keep]
    if len(anchor_ids) == 0:
        raise ValueError("no held-out event has a valid fusion view")
    target_full = np.asarray([full_index[int(t)] for t in target_ids], dtype=np.int64)
    target_proto = np.asarray([prototype_index[int(t)] for t in target_ids], dtype=np.int64)
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
    target_proto_t = torch.as_tensor(target_proto, dtype=torch.long, device=device_obj)
    candidates = nn.Embedding(len(full_catalog_ids), fusion.fusion_dim).to(device_obj)
    nn.init.xavier_normal_(candidates.weight)
    fusion_parameters = list(fusion.parameters())
    candidate_parameters = list(candidates.parameters())
    parameters = fusion_parameters + candidate_parameters
    optimizer = torch.optim.AdamW(
        [
            {"params": fusion_parameters, "weight_decay": float(weight_decay)},
            {"params": candidate_parameters, "weight_decay": float(CANDIDATE_WEIGHT_DECAY)},
        ],
        lr=float(lr),
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    event_count = len(anchor_ids)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        candidates.train()
        permutation = torch.randperm(event_count, generator=generator)
        losses = []
        for start in range(0, event_count, int(batch_size)):
            batch_indices = permutation[start:start + int(batch_size)].to(device_obj)
            batch_anchor = anchor_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = attention_weighted_live_view_detached_teacher_reverse_consensus_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                proto_catalog_t,
                prototype_logits=p_logits,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite hyperbolic fusion ranking loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)):
            print(f"[v123-detached-teacher-live-view-hyperbolic-reverse-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
    fusion.eval()
    candidates.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        accuracies = {}
        for k in (1, 5, 10):
            total_hits = 0
            for start in range(0, event_count, int(batch_size)):
                chunk = slice(start, min(start + int(batch_size), event_count))
                logits = v3_faithful_euclidean_logits(fused_all[anchor_t[chunk]], candidates.weight)
                hits = (torch.topk(logits, k=min(k, logits.shape[1]), dim=1).indices
                        == target_full_t[chunk].unsqueeze(1)).any(dim=1)
                total_hits += int(hits.sum().item())
            accuracies[f"top{k}"] = total_hits / float(event_count)
    stats = {
        "events": int(event_count),
        "dropped_events": int(len(keep) - event_count),
        "catalog": int(len(full_catalog_ids)),
        "prototype_catalog": int(len(prototype_catalog_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "attention_weighted_live_view_detached_teacher_hyperbolic_reverse_consensus": True,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "valid_catalog_hyperbolic_prototype_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean_live_views",
        "reverse_consensus_consistency_geometry": "hyperbolic_lorentz_distance",
        "reverse_consensus_consistency_support": "valid_self_excluded_prototype_catalog",
        "reverse_consensus_euclidean_branch": False,
        "reverse_consensus_hyperbolic_branch": True,
        "reverse_consensus_hyperbolic_weight": 1.0,
        "reverse_consensus_hyperbolic_teacher_views_detached": True,
        "reverse_consensus_hyperbolic_teacher_views_gradient": False,
        "reverse_consensus_hyperbolic_teacher_attention_detached": True,
        "reverse_consensus_hyperbolic_teacher_attention_gradient": False,
        "reverse_consensus_hyperbolic_teacher_detached": True,
        "reverse_consensus_hyperbolic_prototype_stop_gradient": True,
        "reverse_consensus_hyperbolic_reused_prototype_logits": True,
        "reverse_consensus_hyperbolic_view_gradient": False,
        "reverse_consensus_hyperbolic_attention_gradient": False,
        "reverse_consensus_hyperbolic_anchor_gradient": True,
        "reverse_consensus_hyperbolic_self_exclusion": True,
        "protected_v3_main_unchanged": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_VIEW_DETACHED_TEACHER_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats
