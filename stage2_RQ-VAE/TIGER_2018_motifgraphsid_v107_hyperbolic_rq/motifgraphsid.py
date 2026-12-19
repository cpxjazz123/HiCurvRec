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
ATTENTION_WEIGHTED_REVERSE_CONSENSUS_AND_PER_VIEW_LORENTZ_SELF_DISTILLATION_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_reverse_consensus_and_per_view_lorentz_self_distillation_dual_geometry"
ATTENTION_WEIGHTED_REVERSE_CONSENSUS_AND_PER_VIEW_LORENTZ_PROTOTYPE_LABEL_CE_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_reverse_consensus_and_per_view_lorentz_prototype_label_ce_dual_geometry"
ATTENTION_WEIGHTED_LIVE_ATTENTION_TEACHER_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_live_attention_teacher_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_DETACHED_LIVE_TEACHER_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_detached_live_teacher_reverse_consensus_dual_geometry"
CROSS_GEOMETRY_SYMMETRIC_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_cross_geometry_symmetric_consensus_dual_geometry"
LORENTZ_TO_EUCLIDEAN_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_lorentz_to_euclidean_consistency_dual_geometry"
DETACHED_TABLE_LORENTZ_TO_EUCLIDEAN_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_detached_table_lorentz_to_euclidean_consistency_dual_geometry"
DETACHED_TABLE_EUCLIDEAN_TO_LORENTZ_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_detached_table_euclidean_to_lorentz_consistency_dual_geometry"
DETACHED_TABLE_SYMMETRIC_CONSISTENCY_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_detached_table_symmetric_bidirectional_consistency_dual_geometry"
DETACHED_TABLE_MIXTURE_EUCLIDEAN_TO_LORENTZ_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_detached_table_mixture_euclidean_to_lorentz_consistency_dual_geometry"
V3_REVERSE_DETACHED_TABLE_EUCLIDEAN_TO_LORENTZ_CONSISTENCY_MODEL = "lorentz_hyperboloid_view_fusion_v3_dual_geometry_detached_table_euclidean_to_lorentz_consistency"
DUAL_CONSISTENCY_UNIT_BUDGET_EQUAL_MIXTURE_MODEL = "lorentz_hyperboloid_view_fusion_dual_consistency_unit_budget_equal_mixture_dual_geometry"
PROTOTYPE_SUPPORT_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_prototype_support_self_excluded_attention_reverse_consensus_dual_geometry"
DUAL_SUPPORT_ATTENTION_REVERSE_CONSENSUS_UNIT_BUDGET_MODEL = "lorentz_hyperboloid_view_fusion_dual_support_attention_reverse_consensus_unit_budget_mixture_dual_geometry"
CONFIDENCE_WEIGHTED_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_confidence_weighted_attention_reverse_consensus_dual_geometry"
SELF_EXCLUDED_FULL_CATALOG_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_self_excluded_full_catalog_attention_reverse_consensus_dual_geometry"
SELF_EXCLUDED_FULL_CATALOG_EUCLIDEAN_AND_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_self_excluded_full_catalog_euclidean_and_attention_reverse_consensus_dual_geometry"
HYPERBOLIC_PROTOTYPE_SPACE_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_hyperbolic_prototype_space_attention_reverse_consensus_dual_geometry"
DUAL_GEOMETRY_ATTENTION_REVERSE_CONSENSUS_MIXTURE_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_euclidean_hyperbolic_attention_reverse_consensus_unit_budget_mixture_dual_geometry"
SELF_EXCLUDED_DUAL_GEOMETRY_ATTENTION_REVERSE_CONSENSUS_MIXTURE_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_self_excluded_full_catalog_euclidean_and_hyperbolic_attention_reverse_consensus_unit_budget_mixture_dual_geometry"
THREE_WAY_ATTENTION_REVERSE_CONSENSUS_MIXTURE_DUAL_GEOMETRY_MODEL = "lorentz_hyperboloid_view_fusion_full_and_self_excluded_euclidean_and_hyperbolic_prototype_attention_reverse_consensus_three_way_unit_budget_mixture_dual_geometry"
ATTENTION_WEIGHTED_PROTOTYPE_SUPPORT_EUCLIDEAN_TO_LORENTZ_CONSISTENCY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_prototype_support_euclidean_to_lorentz_consistency_dual_geometry"
ATTENTION_WEIGHTED_PROTOTYPE_SUPPORT_LORENTZ_TO_EUCLIDEAN_CONSISTENCY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_prototype_support_lorentz_to_euclidean_consistency_dual_geometry"
ATTENTION_WEIGHTED_LOGIT_CONSENSUS_PROTOTYPE_SUPPORT_EUCLIDEAN_TO_LORENTZ_CONSISTENCY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_logit_consensus_prototype_support_euclidean_to_lorentz_consistency_dual_geometry"
ATTENTION_WEIGHTED_LOGIT_CONSENSUS_PROTOTYPE_SUPPORT_LORENTZ_TO_EUCLIDEAN_CONSISTENCY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_logit_consensus_prototype_support_lorentz_to_euclidean_consistency_dual_geometry"
ATTENTION_WEIGHTED_LOGIT_CONSENSUS_PROTOTYPE_SUPPORT_LORENTZ_TO_LORENTZ_CONSISTENCY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_logit_consensus_prototype_support_lorentz_to_lorentz_consistency_dual_geometry"
ATTENTION_WEIGHTED_LOGIT_CONSENSUS_FULL_CATALOG_EUCLIDEAN_CONSISTENCY_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_logit_consensus_full_catalog_euclidean_consistency_dual_geometry"
ATTENTION_WEIGHTED_LORENTZ_CANDIDATE_TABLE_REVERSE_CONSENSUS_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_lorentz_candidate_table_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LORENTZ_RAW_CANDIDATE_TABLE_REVERSE_CONSENSUS_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_lorentz_raw_candidate_table_reverse_consensus_dual_geometry"
ATTENTION_WEIGHTED_LORENTZ_TANH_CANDIDATE_TABLE_REVERSE_CONSENSUS_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_lorentz_tanh_candidate_table_reverse_consensus_dual_geometry"
BOUNDED_TANH_RADIAL_LORENTZ_CANDIDATE_TABLE_LABEL_CE_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_reverse_consensus_and_bounded_tanh_lorentz_candidate_table_label_ce_dual_geometry"
ATTENTION_WEIGHTED_LORENTZ_TANH_TEACHER_EUCLIDEAN_STUDENT_REVERSE_CONSENSUS_MODEL = "lorentz_hyperboloid_view_fusion_attention_weighted_lorentz_tanh_candidate_table_teacher_euclidean_student_reverse_consensus_dual_geometry"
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
TARGET_REL = ("results", "research", "motifgraphsid", "motifgraphsid_target_v107_hyperbolic.npz")
TARGET_SHA256 = "cac9162ad620cce7032d82a023637a13f763e48ffac2ff2452ee6610d4db8d71"
TARGET_DIGEST = "b74cb2c3659390e52d8d5e0345fc4591ba982fc0cc337ce1adbc6915c07f0b79"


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


def self_excluded_full_catalog_euclidean_cross_entropy(
    anchor_tangent: torch.Tensor,
    candidate_weight: torch.Tensor,
    target_ids: torch.Tensor,
    anchor_catalog_ids: torch.Tensor,
) -> torch.Tensor:
    """Main full-catalog Euclidean CE with deterministic target-aware anchor-self mask.

    For each row whose target candidate column differs from the anchor self
    candidate column, the anchor self logit is masked to -inf so it contributes
    zero probability; when target equals anchor self (repeat item), the self
    logit is left unmasked so the positive target remains finite. The candidate
    self column is mapped through the caller's full-catalog column indices.
    """
    if anchor_tangent.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("anchor tangent and candidate weight must be 2-D")
    if anchor_tangent.shape[1] != candidate_weight.shape[1]:
        raise ValueError("anchor tangent dimensions must match candidate weights")
    if anchor_tangent.shape[0] != target_ids.shape[0]:
        raise ValueError("target ids must match anchor rows")
    if target_ids.ndim != 1 or anchor_catalog_ids.ndim != 1:
        raise ValueError("target ids and anchor catalog ids must be 1-D")
    if target_ids.shape != anchor_catalog_ids.shape:
        raise ValueError("target ids and anchor catalog ids must align")
    if target_ids.shape[0] == 0:
        raise ValueError("anchor batch must be non-empty")
    catalog_size = candidate_weight.shape[0]
    device = anchor_tangent.device
    targets = target_ids.to(device=device, dtype=torch.long)
    anchor_columns = anchor_catalog_ids.to(device=device, dtype=torch.long)
    if bool((anchor_columns < 0).any()) or bool((anchor_columns >= catalog_size).any()):
        raise ValueError("anchor catalog id outside candidate catalog")
    if bool((targets < 0).any()) or bool((targets >= catalog_size).any()):
        raise ValueError("target id outside candidate catalog")
    logits = v3_faithful_euclidean_logits(anchor_tangent, candidate_weight)
    rows = torch.arange(anchor_tangent.shape[0], device=device)
    mask_rows = targets != anchor_columns
    if bool(mask_rows.any()):
        self_mask = torch.zeros_like(logits, dtype=torch.bool)
        self_mask[mask_rows, anchor_columns[mask_rows]] = True
        logits = logits.masked_fill(self_mask, float("-inf"))
    if not bool(torch.isfinite(logits[rows, targets]).all()):
        raise RuntimeError("non-finite self-excluded main Euclidean target logits")
    return F.cross_entropy(logits, targets)


def hyperbolic_prototype_space_attention_reverse_consensus_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
) -> torch.Tensor:
    """KL from detached attention-weighted per-view Lorentz prototype teachers
    to the live fused anchor Lorentz prototype student distribution over P.

    Teacher per-view distributions are detached softmaxes of
    -d_Lorentz(view_anchor, detached_fused_prototype) over the valid prototype
    catalog P, with the anchor self prototype column masked to NO_SELF_LOGIT
    before softmax; attention weights are detached and normalized. The student
    uses -d_Lorentz(live_fused_anchor, detached_fused_prototype) over the same P
    with the same self mask. View directions, attention weights and fused
    prototypes are detached; only live fused anchor rows receive consistency
    gradient through their student Lorentz distances.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != fused_directions.shape[1]:
            raise ValueError("view direction dimensions must match fused directions")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.shape[0] == 0:
        raise ValueError("prototype catalog ids must be a non-empty 1-D tensor")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    prototypes = fused_directions.detach()[prototype_catalog_ids]
    self_mask = (
        prototype_catalog_ids.to(fused_directions.device).unsqueeze(0)
        == anchor_item_ids.to(fused_directions.device).unsqueeze(1)
    )
    with torch.no_grad():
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
            view_logits = view_logits.masked_fill(self_mask, float(NO_SELF_LOGIT))
            view_probs.append(torch.softmax(view_logits, dim=1))
        view_probs = torch.stack(view_probs, dim=1)
        teacher_probs = (
            weights.to(dtype=view_probs.dtype).unsqueeze(-1) * view_probs
        ).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_logits = -hyperbolic_distance_tangent_matrix(
        fused_directions[anchor_item_ids], prototypes
    )
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite hyperbolic prototype-space attention logits")
    student_logits = student_logits.masked_fill(self_mask, float(NO_SELF_LOGIT))
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def self_excluded_dual_geometry_attention_reverse_consensus_mixture_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    anchor_catalog_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
) -> torch.Tensor:
    """Fixed symmetric 0.5/0.5 mixture of v87 full-catalog-minus-self Euclidean
    attention reverse consensus and v89 Lorentz prototype-space attention reverse
    consensus; both components detach teachers/views/attention/probes and send
    gradients only to live fused anchor rows.
    """
    euclidean = self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        candidate_weight,
        anchor_item_ids,
        anchor_catalog_ids,
    )
    hyperbolic = hyperbolic_prototype_space_attention_reverse_consensus_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        anchor_item_ids,
        prototype_catalog_ids,
    )
    return 0.5 * euclidean + 0.5 * hyperbolic


def three_way_attention_reverse_consensus_mixture_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    anchor_catalog_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
) -> torch.Tensor:
    """Fixed symmetric equal 1/3 each mixture of v41 full-catalog Euclidean,
    v87 full-catalog-minus-self Euclidean, and v89 Lorentz prototype-space
    attention reverse consensus; all components detach teachers/views/attention/
    probes and send gradients only to live fused anchor rows.
    """
    euclidean_full = attention_weighted_reverse_consensus_euclidean_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        candidate_weight,
        anchor_item_ids,
    )
    euclidean_self = self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        candidate_weight,
        anchor_item_ids,
        anchor_catalog_ids,
    )
    hyperbolic = hyperbolic_prototype_space_attention_reverse_consensus_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        anchor_item_ids,
        prototype_catalog_ids,
    )
    return (euclidean_full + euclidean_self + hyperbolic) / 3.0


def dual_geometry_attention_reverse_consensus_mixture_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
) -> torch.Tensor:
    """Fixed symmetric 0.5/0.5 mixture of v41 full-catalog Euclidean attention
    reverse consensus and v89 Lorentz prototype-space attention reverse
    consensus; both components detach teachers/views/attention/probes and send
    gradients only to live fused anchor rows.
    """
    euclidean = attention_weighted_reverse_consensus_euclidean_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        candidate_weight,
        anchor_item_ids,
    )
    hyperbolic = hyperbolic_prototype_space_attention_reverse_consensus_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        anchor_item_ids,
        prototype_catalog_ids,
    )
    return 0.5 * euclidean + 0.5 * hyperbolic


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


def attention_weighted_reverse_consensus_live_attention_teacher_euclidean_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """KL from full-catalog Euclidean per-view teacher distributions aggregated
    with live normalized ViewFusion attention weights to live fused-anchor
    full-catalog Euclidean candidate-table student.

    Per-view probabilities and candidate-table probe rows are detached, while
    attention weights are live in the probability-space teacher mixture
    p_i = sum_v w_{i,v} p_{i,v}. The loss is KL(p_i || q_i) without detaching
    p_i, so consistency gradients reach attention parameters through both the
    live teacher mixture weights and the fused student path; per-view
    directions and candidate-table probe receive zero consistency gradient.
    """
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    if candidate_weight.ndim != 2 or fused_directions.ndim != 2:
        raise ValueError("candidate weight and fused directions must be 2-D")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        view_probs = torch.stack(
            [
                torch.softmax(
                    view_dir.detach()[anchor_item_ids].to(
                        dtype=fused_directions.dtype
                    )
                    @ probe_weight.T,
                    dim=1,
                )
                for view_dir in view_directions
            ],
            dim=1,
        )
    weights = attention_weights[anchor_item_ids].to(
        dtype=fused_directions.dtype
    )
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    teacher_probs = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite live-attention teacher or Euclidean student logits")
    teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_reverse_consensus_detached_live_teacher_euclidean_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """Equal unit-budget mixture of detached-attention and live-attention
    probability-space teachers over full-catalog Euclidean per-view softmaxes,
    both scored against the live fused-anchor Euclidean candidate-table student.

    Per-view probabilities and candidate-table probe rows are detached. The
    detached teacher term uses normalized sg(a_i) weights and contributes no
    attention gradient; the live teacher term uses normalized live a_i weights
    and contributes gradients to attention through the teacher mixture and
    fused student path. Loss = 0.5 KL(sg(p_det)||q) + 0.5 KL(p_live||q).
    """
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    if candidate_weight.ndim != 2 or fused_directions.ndim != 2:
        raise ValueError("candidate weight and fused directions must be 2-D")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        view_probs = torch.stack(
            [
                torch.softmax(
                    view_dir.detach()[anchor_item_ids].to(
                        dtype=fused_directions.dtype
                    )
                    @ probe_weight.T,
                    dim=1,
                )
                for view_dir in view_directions
            ],
            dim=1,
        )
        det_weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        det_weights = det_weights / det_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-12)
        det_teacher = (det_weights.unsqueeze(-1) * view_probs).sum(dim=1)
        det_teacher_log = torch.log(det_teacher.clamp_min(1e-12))
    live_weights = attention_weights[anchor_item_ids].to(
        dtype=fused_directions.dtype
    )
    live_weights = live_weights / live_weights.sum(
        dim=1, keepdim=True
    ).clamp_min(1e-12)
    live_teacher = (live_weights.unsqueeze(-1) * view_probs).sum(dim=1)
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    if not bool(torch.isfinite(live_teacher).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError(
            "non-finite detached-live teacher mixture or Euclidean student logits"
        )
    live_teacher_log = torch.log(live_teacher.clamp_min(1e-12))
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    detached_term = (
        det_teacher * (det_teacher_log - student_log_probs)
    ).sum(dim=1).mean()
    live_term = (
        live_teacher * (live_teacher_log - student_log_probs)
    ).sum(dim=1).mean()
    return 0.5 * detached_term + 0.5 * live_term


def per_view_lorentz_prototype_label_ce_loss(
    view_directions: Sequence[torch.Tensor],
    fused_directions: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    target_prototype_ids: torch.Tensor,
    *,
    view_masks: Sequence[torch.Tensor] | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Uniform-average per-view Lorentz prototype label cross-entropy.

    Each live view direction is scored in curvature-c=1 origin tangent Lorentz
    distance against detached fused-unit prototypes from the valid prototype
    support, with the anchor self prototype column masked. For every view with
    at least one valid anchor row, cross-entropy is evaluated against the target
    prototype index; losses are averaged uniformly over available views.
    Gradients reach live view projections only; fused prototypes are detached.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor with >=2 rows")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    if target_prototype_ids.shape != anchor_item_ids.shape:
        raise ValueError("target prototype ids must align with anchor item ids")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if view_masks is not None and len(view_masks) != len(view_directions):
        raise ValueError("view masks must match view directions")
    prototype_tangent = fused_directions.detach()[prototype_catalog_ids]
    view_losses = []
    for view_index, view_dir in enumerate(view_directions):
        if view_dir.ndim != 2 or view_dir.shape[1] != prototype_tangent.shape[1]:
            raise ValueError("view direction dimensions must match prototypes")
        if view_masks is None:
            valid = torch.ones(
                anchor_item_ids.shape[0],
                dtype=torch.bool,
                device=anchor_item_ids.device,
            )
        else:
            valid = view_masks[view_index].to(
                dtype=torch.bool, device=anchor_item_ids.device
            )
            if valid.shape != anchor_item_ids.shape:
                raise ValueError("view mask must align with anchor item ids")
        if not bool(valid.any()):
            continue
        active_ids = anchor_item_ids[valid]
        logits = -hyperbolic_distance_tangent_matrix(
            view_dir[active_ids], prototype_tangent
        )
        self_mask = prototype_catalog_ids.unsqueeze(0) == active_ids.unsqueeze(1)
        logits = logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("non-finite per-view Lorentz prototype label logits")
        view_losses.append(
            F.cross_entropy(logits, target_prototype_ids[valid].to(device=logits.device))
        )
    if not view_losses:
        raise ValueError("no view has a valid anchor row for per-view Lorentz label CE")
    return torch.stack(view_losses).mean()


def per_view_lorentz_self_distillation_loss(
    view_directions: Sequence[torch.Tensor],
    fused_directions: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    *,
    view_masks: Sequence[torch.Tensor] | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Uniform-average KL from detached fused-anchor Lorentz prototype teacher
    to live per-view Lorentz prototype students over the valid self-excluded
    prototype support P.

    Teacher probabilities use detached fused anchors against detached fused
    prototypes with anchor self column masked. For each view with at least one
    valid anchor row, student log-probabilities use the live view direction
    against the same detached prototypes and same self mask; per-view KL is
    averaged uniformly over available views. Gradients reach live view
    directions only.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a 1-D tensor with >=2 rows")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if view_masks is not None and len(view_masks) != len(view_directions):
        raise ValueError("view masks must match view directions")
    prototype_tangent = fused_directions.detach()[prototype_catalog_ids]
    self_mask_all = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        teacher_logits = -hyperbolic_distance_tangent_matrix(
            fused_directions.detach()[anchor_item_ids], prototype_tangent
        )
        teacher_logits = teacher_logits.masked_fill(
            self_mask_all, float(self_logit)
        )
        if not bool(torch.isfinite(teacher_logits).all()):
            raise RuntimeError("non-finite per-view self-distillation teacher logits")
        teacher_probs = torch.softmax(teacher_logits, dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    view_losses = []
    for view_index, view_dir in enumerate(view_directions):
        if view_dir.ndim != 2 or view_dir.shape[1] != prototype_tangent.shape[1]:
            raise ValueError("view direction dimensions must match prototypes")
        if view_masks is None:
            valid = torch.ones(
                anchor_item_ids.shape[0],
                dtype=torch.bool,
                device=anchor_item_ids.device,
            )
        else:
            valid = view_masks[view_index].to(
                dtype=torch.bool, device=anchor_item_ids.device
            )
            if valid.shape != anchor_item_ids.shape:
                raise ValueError("view mask must align with anchor item ids")
        if not bool(valid.any()):
            continue
        active_ids = anchor_item_ids[valid]
        student_logits = -hyperbolic_distance_tangent_matrix(
            view_dir[active_ids], prototype_tangent
        )
        self_mask = prototype_catalog_ids.unsqueeze(0) == active_ids.unsqueeze(1)
        student_logits = student_logits.masked_fill(self_mask, float(self_logit))
        if not bool(torch.isfinite(student_logits).all()):
            raise RuntimeError("non-finite per-view self-distillation student logits")
        student_log_probs = torch.log_softmax(student_logits, dim=1)
        view_losses.append(
            (
                teacher_probs[valid]
                * (teacher_log_probs[valid] - student_log_probs)
            ).sum(dim=1).mean()
        )
    if not view_losses:
        raise ValueError("no view has a valid anchor row for self-distillation")
    return torch.stack(view_losses).mean()


def cross_geometry_symmetric_consistency_loss(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    candidate_weight: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Symmetric stop-gradient KL between Euclidean table and Lorentz prototype rankings.

    Both distributions are defined on the same valid prototype catalog. The
    Euclidean branch uses the live candidate table rows indexed by
    ``prototype_table_rows`` and live fused anchors. The Lorentz branch uses
    the live fused anchors against detached fused prototype directions. Each
    KL direction detaches its teacher distribution; prototypes are detached, so
    gradients reach fused anchor rows and (through the Euclidean student branch)
    the candidate table without leaking into the prototype construction.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    anchor_fused = fused_directions[anchor_item_ids]
    table_logits = anchor_fused @ candidate_weight[prototype_table_rows].T
    prototype_logits = stop_gradient_prototype_hyperbolic_logits(
        fused_directions, anchor_item_ids, prototype_catalog_ids, self_logit=self_logit
    )
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    table_logits = table_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(table_logits).all()) or not bool(
        torch.isfinite(prototype_logits).all()
    ):
        raise RuntimeError("non-finite cross-geometry ranking logits")
    table_log_probs = torch.log_softmax(table_logits, dim=1)
    prototype_log_probs = torch.log_softmax(prototype_logits, dim=1)
    table_probs_teacher = torch.softmax(table_logits.detach(), dim=1)
    prototype_probs_teacher = torch.softmax(prototype_logits.detach(), dim=1)
    kl_prototype_to_table = (
        prototype_probs_teacher
        * (
            torch.log(prototype_probs_teacher.clamp_min(1e-12))
            - table_log_probs
        )
    ).sum(dim=1).mean()
    kl_table_to_prototype = (
        table_probs_teacher
        * (
            torch.log(table_probs_teacher.clamp_min(1e-12))
            - prototype_log_probs
        )
    ).sum(dim=1).mean()
    return 0.5 * (kl_prototype_to_table + kl_table_to_prototype)


def cross_geometry_lorentz_to_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    candidate_weight: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """One-way KL from detached Lorentz prototype ranking to Euclidean table student.

    Both distributions are defined on the same valid prototype catalog. The
    teacher is the detached softmax of stop-gradient Lorentz prototype logits
    (live fused anchors against detached fused prototypes). The student is the
    live self-excluded Euclidean candidate-table softmax. Only the Euclidean
    student receives gradients, reaching fused anchor rows and candidate-table
    rows; detached teacher probabilities and detached prototypes contribute
    zero gradient. If ``prototype_logits`` is supplied, it is reused as the
    detached Lorentz teacher logits (shape must match anchors x prototypes).
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    anchor_fused = fused_directions[anchor_item_ids]
    table_logits = anchor_fused @ candidate_weight[prototype_table_rows].T
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    table_logits = table_logits.masked_fill(self_mask, float(self_logit))
    if prototype_logits is None:
        with torch.no_grad():
            prototype_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_directions, anchor_item_ids, prototype_catalog_ids,
                self_logit=self_logit,
            )
    else:
        expected_shape = (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel()))
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.detach().masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(table_logits).all()) or not bool(
        torch.isfinite(prototype_logits).all()
    ):
        raise RuntimeError("non-finite cross-geometry ranking logits")
    teacher_probs = torch.softmax(prototype_logits.detach(), dim=1)
    student_log_probs = torch.log_softmax(table_logits, dim=1)
    return (
        teacher_probs
        * (
            torch.log(teacher_probs.clamp_min(1e-12))
            - student_log_probs
        )
    ).sum(dim=1).mean()


def cross_geometry_lorentz_to_detached_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    candidate_weight: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """One-way KL from detached Lorentz teacher to detached-table Euclidean student.

    Both distributions are defined on the same valid prototype catalog. The
    teacher is the detached softmax of stop-gradient Lorentz prototype logits
    (live fused anchors against detached fused prototypes). The student is the
    self-excluded Euclidean softmax computed with the live fused anchors against
    the detached candidate-table probe rows ``candidate_weight.detach()``. Both
    teacher probabilities and prototypes are detached, and the candidate table
    probe is detached, so only the live fused anchor rows receive gradients;
    candidate-table weights get zero cross-consistency gradient.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    anchor_fused = fused_directions[anchor_item_ids]
    table_probe = candidate_weight.detach()[prototype_table_rows]
    table_logits = anchor_fused @ table_probe.T
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    table_logits = table_logits.masked_fill(self_mask, float(self_logit))
    if prototype_logits is None:
        with torch.no_grad():
            prototype_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_directions, anchor_item_ids, prototype_catalog_ids,
                self_logit=self_logit,
            )
    else:
        expected_shape = (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel()))
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.detach().masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(table_logits).all()) or not bool(
        torch.isfinite(prototype_logits).all()
    ):
        raise RuntimeError("non-finite cross-geometry ranking logits")
    teacher_probs = torch.softmax(prototype_logits.detach(), dim=1)
    student_log_probs = torch.log_softmax(table_logits, dim=1)
    return (
        teacher_probs
        * (
            torch.log(teacher_probs.clamp_min(1e-12))
            - student_log_probs
        )
    ).sum(dim=1).mean()


def cross_geometry_detached_euclidean_to_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    candidate_weight: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Reverse one-way KL from detached-table Euclidean teacher to Lorentz student.

    Both distributions are defined on the same valid prototype catalog. The
    teacher is the self-excluded Euclidean softmax computed from detached fused
    anchors and detached candidate-table probe rows ``candidate_weight.detach()``.
    The student is the self-excluded Lorentz prototype softmax computed from live
    fused anchors against detached fused prototype directions. Teacher
    probabilities, candidate-table probe and Lorentz prototypes are detached, so
    only live fused anchor rows receive consistency gradients; candidate-table
    weights receive zero cross-consistency gradient. If ``prototype_logits`` is
    supplied, it is reused as the live Lorentz student logits (shape must match
    anchors x prototypes) without detaching the live anchor path.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    anchor_fused = fused_directions[anchor_item_ids]
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        table_probe = candidate_weight.detach()[prototype_table_rows]
        teacher_logits = anchor_fused.detach() @ table_probe.T
        teacher_logits = teacher_logits.masked_fill(self_mask, float(self_logit))
        teacher_probs = torch.softmax(teacher_logits, dim=1)
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions, anchor_item_ids, prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel()))
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(teacher_logits).all()) or not bool(
        torch.isfinite(prototype_logits).all()
    ):
        raise RuntimeError("non-finite cross-geometry ranking logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs
        * (
            torch.log(teacher_probs.clamp_min(1e-12))
            - student_log_probs
        )
    ).sum(dim=1).mean()


def v3_reverse_detached_table_euclidean_to_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    candidate_weight: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """v3-base reverse one-way KL: detached-table Euclidean teacher to Lorentz student.

    Exact delegation to ``cross_geometry_detached_euclidean_to_lorentz_consistency_loss``:
    teacher probabilities, candidate-table probe rows and Lorentz prototypes are
    detached; only live fused anchor rows receive gradients. If
    ``prototype_logits`` is supplied, it is reused as the live Lorentz student
    logits without detaching the live anchor path.
    """
    return cross_geometry_detached_euclidean_to_lorentz_consistency_loss(
        fused_directions,
        anchor_item_ids,
        candidate_weight,
        prototype_catalog_ids,
        prototype_table_rows,
        prototype_logits=prototype_logits,
        self_logit=self_logit,
    )


def attention_weighted_reverse_consensus_prototype_support_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """KL from detached attention-weighted per-view Euclidean distributions to
    live fused Euclidean student on the self-excluded valid-prototype support.

    Both teacher per-view softmaxes and the live fused student softmax are over
    the same valid prototype catalog with anchor self logits masked. Detached
    attention weights, view directions and candidate-table probe rows construct
    the teacher; only live fused anchor rows receive gradients; candidate-table
    weights, view projections and attention weights receive zero consistency
    gradient.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype-support consistency needs at least two prototypes")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        probe_weight = candidate_weight.detach()[prototype_table_rows]
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = []
        for view_dir in view_directions:
            view_logits = (
                view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
                @ probe_weight.T
            )
            view_logits = view_logits.masked_fill(self_mask, float(self_logit))
            view_probs.append(torch.softmax(view_logits, dim=1))
        teacher_probs = (
            weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
        ).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    student_logits = student_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite prototype-support attention ranking logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs
        * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_reverse_consensus_prototype_support_euclidean_to_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed cross-geometry KL from detached attention-weighted per-view
    Euclidean prototype-support teacher to live fused anchor Lorentz prototype
    student over the same self-excluded valid prototype catalog P.

    The teacher per-view softmaxes use detached view directions and detached
    candidate-table probe rows over P with anchor self prototype column masked;
    attention weights are detached and normalized. The student reuses or computes
    live fused anchor Lorentz prototype logits against detached fused prototypes
    with the same self mask. Candidate-table weights, view directions, attention
    weights and prototypes receive zero consistency gradient; only live fused
    anchor rows receive gradients through the student Lorentz path.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    anchor_fused = fused_directions[anchor_item_ids]
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        probe_weight = candidate_weight.detach()[prototype_table_rows]
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = []
        for view_dir in view_directions:
            view_anchor = view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
            view_logits = view_anchor @ probe_weight.T
            view_logits = view_logits.masked_fill(self_mask, float(self_logit))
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
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(prototype_logits).all()
    ):
        raise RuntimeError("non-finite attention-weighted prototype-to-Lorentz logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_reverse_consensus_prototype_support_lorentz_to_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed cross-geometry KL from detached attention-weighted per-view
    Lorentz prototype teacher to live fused anchor Euclidean prototype-support
    student over the same self-excluded valid prototype catalog P.

    Teacher per-view Lorentz softmaxes use detached view directions and detached
    fused-unit prototypes with anchor self prototype column masked; attention
    weights are detached and normalized. Student logits use live fused anchors
    against detached candidate-table probe rows over P with the same self mask.
    Candidate-table weights, view directions, attention weights and prototypes
    receive zero consistency gradient; only live fused anchor rows receive
    gradients through the live Euclidean student path.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = []
        for view_dir in view_directions:
            view_anchor = view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
            view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
            view_logits = view_logits.masked_fill(self_mask, float(self_logit))
            view_probs.append(torch.softmax(view_logits, dim=1))
        teacher_probs = (
            weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
        ).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
        probe_weight = candidate_weight.detach()[prototype_table_rows]
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    student_logits = student_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite attention-weighted Lorentz-to-prototype-Euclid logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_logit_consensus_prototype_support_euclidean_to_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed cross-geometry KL from detached attention-weighted per-view
    Euclidean prototype-support logit consensus teacher to live fused anchor
    Lorentz prototype student over the same self-excluded valid prototype catalog P.

    Teacher per-view Euclidean logits are computed from detached view directions
    and detached candidate-table probe rows, aggregated by detached normalized
    attention weights in logit space, and masked at the anchor self prototype
    column before a single softmax. The student reuses or computes live fused
    anchor Lorentz prototype logits against detached fused prototypes with the
    same self mask. Candidate-table weights, view directions, attention weights
    and prototypes receive zero consistency gradient; only live fused anchor rows
    receive gradients through the student Lorentz path.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    anchor_fused = fused_directions[anchor_item_ids]
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        probe_weight = candidate_weight.detach()[prototype_table_rows]
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        consensus_logits = torch.zeros(
            (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel())),
            dtype=fused_directions.dtype,
            device=fused_directions.device,
        )
        for index, view_dir in enumerate(view_directions):
            view_anchor = view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
            view_logits = view_anchor @ probe_weight.T
            consensus_logits = (
                consensus_logits + weights[:, index].unsqueeze(1) * view_logits
            )
        consensus_logits = consensus_logits.masked_fill(self_mask, float(self_logit))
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
        expected_shape = (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel()))
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(prototype_logits).all()
    ):
        raise RuntimeError("non-finite logit-consensus prototype-to-Lorentz logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_logit_consensus_prototype_support_lorentz_to_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed cross-geometry KL from detached attention-weighted per-view
    Lorentz prototype logit-consensus teacher to live fused anchor Euclidean
    prototype-support student over the same self-excluded valid prototype catalog P.

    Teacher per-view Lorentz prototype logits use detached view directions and
    detached fused-unit prototypes, are aggregated by detached normalized
    attention weights in logit space, and are masked at the anchor self prototype
    column before a single softmax. Student logits use live fused anchors against
    detached candidate-table probe rows over P with the same self mask. Candidate-
    table weights, view directions, attention weights and prototypes receive zero
    consistency gradient; only live fused anchor rows receive gradients through
    the live Euclidean student path.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        prototypes = fused_directions.detach()[prototype_catalog_ids]
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        consensus_logits = torch.zeros(
            (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel())),
            dtype=fused_directions.dtype,
            device=fused_directions.device,
        )
        for index, view_dir in enumerate(view_directions):
            view_anchor = view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
            view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
            consensus_logits = (
                consensus_logits + weights[:, index].unsqueeze(1) * view_logits
            )
        consensus_logits = consensus_logits.masked_fill(self_mask, float(self_logit))
        teacher_probs = torch.softmax(consensus_logits, dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
        probe_weight = candidate_weight.detach()[prototype_table_rows]
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    student_logits = student_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite logit-consensus Lorentz-to-prototype-Euclid logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_reverse_consensus_lorentz_tanh_teacher_euclidean_student_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """KL from detached attention-weighted per-view bounded-tanh Lorentz
    candidate-table prototype teacher to live fused-anchor full-catalog
    Euclidean candidate-table student (v41 student).

    For detached candidate-table row W_j with r_j = ||W_j||_2, teacher
    prototypes are v_j = (tanh(r_j) / max(r_j, 1e-12)) W_j with ||v_j|| < 1.
    Each detached view direction produces Lorentz logits over full catalog C
    via stable curvature c=1 exp_0 distance (eps 1e-6, no self mask), and
    detached normalized attention weights aggregate per-view softmax
    probabilities in probability space. The live fused-anchor student scores
    against the same detached candidate-table probe in Euclidean logit space.
    Teacher probabilities/views/attention/candidate table are detached;
    consistency gradients reach only live fused anchor rows.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    if candidate_weight.shape[0] < 2:
        raise ValueError("candidate-table teacher needs at least two rows")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        norms = probe_weight.norm(dim=1, keepdim=True).clamp_min(1e-12)
        bounded_prototypes = probe_weight * (torch.tanh(norms) / norms)
        weights = attention_weights.detach()[anchor_item_ids].to(
            dtype=fused_directions.dtype
        )
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = torch.stack(
            [
                torch.softmax(
                    -hyperbolic_distance_tangent_matrix(
                        view_dir.detach()[anchor_item_ids].to(
                            dtype=fused_directions.dtype
                        ),
                        bounded_prototypes,
                    ),
                    dim=1,
                )
                for view_dir in view_directions
            ],
            dim=1,
        )
        teacher_probs = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite Lorentz teacher to Euclidean student logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def bounded_tanh_radial_lorentz_candidate_table_logits(
    fused_directions: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """Label-ranking logits from live fused anchors to live candidate-table rows
    mapped through a bounded radial tangent chart and curvature c=1 Lorentz
    origin exponential map (eps 1e-6).

    For each candidate row W_j with r_j = ||W_j||_2, the prototype is
    v_j = (tanh(r_j) / max(r_j, 1e-12)) W_j, so ||v_j||_2 = tanh(r_j) < 1.
    Both fused anchors and candidate-table rows remain attached for ranking
    gradients; no self mask is applied over the full catalog C.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if fused_directions.shape[1] != candidate_weight.shape[1]:
        raise ValueError("fused direction and candidate dimensions must match")
    if candidate_weight.shape[0] < 2:
        raise ValueError("label ranking needs at least two candidate rows")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    norms = candidate_weight.norm(dim=1, keepdim=True).clamp_min(1e-12)
    bounded_prototypes = candidate_weight * (torch.tanh(norms) / norms)
    return -hyperbolic_distance_tangent_matrix(
        fused_directions[anchor_item_ids], bounded_prototypes
    )


def attention_weighted_reverse_consensus_lorentz_tanh_candidate_table_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """KL from detached attention-weighted per-view full-catalog Euclidean
    teacher to live fused-anchor Lorentz student over bounded-tanh radial
    candidate-table tangent prototypes.

    The teacher is the v41 detached attention-weighted probability-space mean
    of per-view Euclidean softmax distributions over the full candidate table
    (C rows, no self mask). For each detached candidate-table row W_j with
    r_j = ||W_j||_2, the student uses the bounded tangent prototype
    v_j = (tanh(r_j) / max(r_j, 1e-12)) W_j, so ||v_j||_2 = tanh(r_j) < 1
    preserves the learned candidate norm as radial coordinate while preventing
    unbounded exponential norm growth. Teacher probabilities, view directions,
    attention weights and candidate-table probe receive zero consistency
    gradient; only live fused anchor rows receive gradient.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    if candidate_weight.shape[0] < 2:
        raise ValueError("tanh candidate-table consistency needs at least two rows")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = torch.stack(
            [
                torch.softmax(
                    view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
                    @ probe_weight.T,
                    dim=1,
                )
                for view_dir in view_directions
            ],
            dim=1,
        )
        teacher_probs = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
        probe_norms = probe_weight.norm(dim=1, keepdim=True).clamp_min(1e-12)
        bounded_prototypes = probe_weight * (torch.tanh(probe_norms) / probe_norms)
    student_logits = -hyperbolic_distance_tangent_matrix(
        fused_directions[anchor_item_ids], bounded_prototypes
    )
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite Lorentz tanh candidate-table reverse logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_reverse_consensus_lorentz_raw_candidate_table_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """KL from detached attention-weighted per-view full-catalog Euclidean
    teacher to live fused-anchor Lorentz student over raw candidate-table rows.

    The teacher is the v41 detached attention-weighted probability-space mean
    of per-view Euclidean softmax distributions over the full candidate table
    (C rows, no self mask). The student maps detached *unnormalized*
    candidate-table rows directly through the stable curvature c=1 Lorentz
    origin exponential map via hyperbolic distance, preserving learned row
    norms as radial coordinates. Teacher probabilities, view directions,
    attention weights and candidate-table probe receive zero consistency
    gradient; only live fused anchor rows receive gradient.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    if candidate_weight.shape[0] < 2:
        raise ValueError("raw candidate-table consistency needs at least two rows")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = torch.stack(
            [
                torch.softmax(
                    view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
                    @ probe_weight.T,
                    dim=1,
                )
                for view_dir in view_directions
            ],
            dim=1,
        )
        teacher_probs = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_logits = -hyperbolic_distance_tangent_matrix(
        fused_directions[anchor_item_ids], probe_weight
    )
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite Lorentz raw candidate-table reverse logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_reverse_consensus_lorentz_candidate_table_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """KL from detached attention-weighted per-view full-catalog Euclidean
    teacher to live fused-anchor Lorentz candidate-table student.

    The teacher is the v41 detached attention-weighted probability-space mean
    of per-view Euclidean softmax distributions over the full candidate table
    (C rows, no self mask). The student maps detached candidate-table rows to
    unit origin-tangent-chart prototype directions and scores live fused anchors
    with stable curvature c=1 Lorentz distance via exp_0. Teacher probabilities,
    view directions, attention weights and candidate-table probe receive zero
    consistency gradient; only live fused anchor rows receive gradient.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    if candidate_weight.shape[0] < 2:
        raise ValueError("candidate-table consistency needs at least two rows")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = torch.stack(
            [
                torch.softmax(
                    view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
                    @ probe_weight.T,
                    dim=1,
                )
                for view_dir in view_directions
            ],
            dim=1,
        )
        teacher_probs = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
        probe_unit = torch.nn.functional.normalize(
            probe_weight, p=2.0, dim=1, eps=1e-12
        )
    student_logits = -hyperbolic_distance_tangent_matrix(
        fused_directions[anchor_item_ids], probe_unit
    )
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite Lorentz candidate-table reverse logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_logit_consensus_full_catalog_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """KL from detached attention-weighted per-view full-catalog Euclidean
    logit-consensus teacher to live fused-anchor full-catalog Euclidean student.

    Per-view teacher logits are computed from detached view directions and the
    detached full candidate table over all catalog rows (no self mask, matching
    v3/v41), aggregated with detached normalized attention weights in logit
    space, and passed through one softmax. The student uses live fused anchors
    scored against the same detached candidate table. Teacher probabilities,
    view directions, attention weights and candidate table receive zero
    consistency gradient; only live fused anchor rows receive gradient.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    if candidate_weight.shape[0] < 2:
        raise ValueError("full-catalog consistency needs at least two catalog rows")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        consensus_logits = torch.zeros(
            (int(anchor_item_ids.numel()), int(probe_weight.shape[0])),
            dtype=fused_directions.dtype,
            device=fused_directions.device,
        )
        for index, view_dir in enumerate(view_directions):
            view_anchor = view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
            view_logits = view_anchor @ probe_weight.T
            consensus_logits = (
                consensus_logits + weights[:, index].unsqueeze(1) * view_logits
            )
        teacher_probs = torch.softmax(consensus_logits, dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite full-catalog Euclidean logit-consensus logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def attention_weighted_logit_consensus_prototype_support_lorentz_to_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Directed hyperbolic KL from detached attention-weighted per-view Lorentz
    prototype logit-consensus teacher to live fused anchor Lorentz prototype
    student over the same self-excluded valid prototype catalog P.

    Teacher per-view Lorentz prototype logits use detached view directions and
    detached fused-unit prototypes, are aggregated by detached normalized
    attention weights in logit space, and are masked at the anchor self prototype
    column before a single softmax. The student reuses or computes live fused
    anchor Lorentz prototype logits against detached fused prototypes with the
    same self mask. View directions, attention weights and fused prototypes
    receive zero consistency gradient; only live fused anchor rows receive
    gradients through the live Lorentz student path.
    """
    if fused_directions.ndim != 2:
        raise ValueError("fused fusion directions must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_catalog_ids.numel() < 2:
        raise ValueError("prototype catalog ids must be a non-empty 1-D tensor of size >= 2")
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
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        consensus_logits = torch.zeros(
            (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel())),
            dtype=fused_directions.dtype,
            device=fused_directions.device,
        )
        for index, view_dir in enumerate(view_directions):
            view_anchor = view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
            view_logits = -hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
            consensus_logits = (
                consensus_logits + weights[:, index].unsqueeze(1) * view_logits
            )
        consensus_logits = consensus_logits.masked_fill(self_mask, float(self_logit))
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
        expected_shape = (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel()))
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(prototype_logits).all()
    ):
        raise RuntimeError("non-finite hyperbolic logit-consensus Lorentz-to-Lorentz logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def confidence_weighted_attention_reverse_consensus_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
) -> torch.Tensor:
    """Confidence-weighted KL from detached attention-weighted per-view full-catalog
    Euclidean teacher to live fused Euclidean student.

    For detached teacher p_i (attention-weighted probability mean of detached
    per-view full-catalog softmaxes), compute detached entropy h_i and weight
    w_i = clamp(1 - h_i / log(C), 0, 1) with C the full catalog size. Return the
    weighted mean of per-anchor KL(p_i || q_i) with sum_i w_i normalization.
    Teacher probabilities, view directions, attention weights, candidate-table
    probe and entropy weights are detached; only live fused anchor rows receive
    gradient.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        if probe_weight.shape[0] < 2:
            raise ValueError("confidence weighting needs at least two catalog items")
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = torch.stack(
            [
                torch.softmax(view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
                              @ probe_weight.T, dim=1)
                for view_dir in view_directions
            ],
            dim=1,
        )
        teacher_probs = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
        entropy = -(teacher_probs * teacher_log_probs).sum(dim=1)
        log_catalog = torch.log(
            torch.tensor(float(probe_weight.shape[0]), dtype=teacher_probs.dtype,
                         device=teacher_probs.device)
        ).clamp_min(1e-12)
        certainty_weights = (1.0 - entropy / log_catalog).clamp(0.0, 1.0)
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite confidence-weighted attention ranking logits")
    student_log_probs = torch.log_softmax(student_logits, dim=1)
    per_anchor_kl = (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1)
    return (
        certainty_weights * per_anchor_kl
    ).sum() / certainty_weights.sum().clamp_min(1e-12)


def self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    anchor_catalog_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Full-catalog attention-weighted Euclidean reverse consensus with the
    anchor-self column excluded from both teacher and student distributions.

    For each anchor row, each detached per-view full-catalog softmax masks the
    anchor self column to -inf before attention probability averaging; the live
    fused Euclidean student full-catalog logits mask the same self column before
    log-softmax. Teacher and student normalize over the full catalog minus self
    (C-1 support rows, not restricted to prototype support), and the returned
    loss is the unweighted batch-mean KL(p_i || q_i).
    Teacher probabilities, view directions, attention weights and candidate-table
    probe are detached; only live fused anchor rows receive consistency gradient.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    if anchor_item_ids.ndim != 1 or anchor_item_ids.shape[0] == 0:
        raise ValueError("anchor item ids must be a non-empty 1-D tensor")
    if bool((anchor_item_ids < 0).any()) or bool(
        (anchor_item_ids >= fused_directions.shape[0]).any()
    ):
        raise ValueError("anchor item id outside fused catalog")
    if anchor_catalog_ids is None:
        anchor_catalog_ids = anchor_item_ids
    if anchor_catalog_ids.ndim != 1 or anchor_catalog_ids.shape != anchor_item_ids.shape:
        raise ValueError("anchor catalog ids must align with anchor item ids")
    if bool((anchor_catalog_ids < 0).any()) or bool(
        (anchor_catalog_ids >= candidate_weight.shape[0]).any()
    ):
        raise ValueError("anchor catalog id outside candidate catalog")
    rows = torch.arange(anchor_item_ids.shape[0], device=anchor_item_ids.device)
    self_mask = torch.zeros(
        (anchor_item_ids.shape[0], candidate_weight.shape[0]),
        dtype=torch.bool,
        device=fused_directions.device,
    )
    self_mask[rows, anchor_catalog_ids.to(device=fused_directions.device)] = True
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = torch.stack(
            [
                torch.softmax(
                    (view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
                     @ probe_weight.T).masked_fill(self_mask, float("-inf")),
                    dim=1,
                )
                for view_dir in view_directions
            ],
            dim=1,
        )
        teacher_probs = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    student_logits = fused_directions[anchor_item_ids] @ probe_weight.T
    if not bool(torch.isfinite(teacher_probs).all()) or not bool(
        torch.isfinite(student_logits).all()
    ):
        raise RuntimeError("non-finite self-excluded attention ranking logits")
    student_logits = student_logits.masked_fill(self_mask, float("-inf"))
    student_log_probs = torch.log_softmax(student_logits, dim=1).masked_fill(self_mask, 0.0)
    return (
        teacher_probs * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


def dual_support_attention_reverse_consensus_unit_budget_mixture_loss(
    fused_directions: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    candidate_weight: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Fixed 0.5/0.5 unit-budget mixture of full-catalog and prototype-support
    attention-weighted Euclidean reverse consensus.

    Both components use detached attention weights, detached per-view directions
    and detached candidate-table probe rows with live fused anchor Euclidean
    students; the prototype-support component restricts teacher and student
    softmaxes to the valid-prototype support with self logits masked. Total
    consistency budget is 1.0.
    """
    full_consistency = attention_weighted_reverse_consensus_euclidean_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        candidate_weight,
        anchor_item_ids,
    )
    prototype_consistency = (
        attention_weighted_reverse_consensus_prototype_support_euclidean_consistency_loss(
            fused_directions,
            view_directions,
            attention_weights,
            candidate_weight,
            anchor_item_ids,
            prototype_catalog_ids,
            prototype_table_rows,
            self_logit=self_logit,
        )
    )
    return 0.5 * full_consistency + 0.5 * prototype_consistency


def dual_consistency_unit_budget_mixture_loss(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    candidate_weight: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Unit-budget equal 0.5/0.5 mixture of v41 and v82 consistency terms.

    The v41 component is the full-catalog attention-weighted Euclidean
    reverse-consensus KL from detached attention/view/detached-table teacher
    to the live fused Euclidean student. The v82 component is the reverse
    one-way detached-table Euclidean-to-Lorentz KL on the self-excluded valid
    prototype support with detached teacher/probe/prototypes and live fused
    Lorentz student. Both components keep their original stop-gradient
    boundaries; the fixed 0.5/0.5 convex mixture preserves a single unit
    consistency budget.
    """
    attention_consistency = attention_weighted_reverse_consensus_euclidean_consistency_loss(
        fused_directions,
        view_directions,
        attention_weights,
        candidate_weight,
        anchor_item_ids,
    )
    cross_consistency = v3_reverse_detached_table_euclidean_to_lorentz_consistency_loss(
        fused_directions,
        anchor_item_ids,
        candidate_weight,
        prototype_catalog_ids,
        prototype_table_rows,
        prototype_logits=prototype_logits,
        self_logit=self_logit,
    )
    return 0.5 * attention_consistency + 0.5 * cross_consistency


def cross_geometry_detached_table_symmetric_consistency_loss(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    candidate_weight: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Symmetric KL consistency using detached candidate-table probe in both directions.

    Both distributions are defined on the same self-excluded valid prototype
    catalog. The Euclidean distribution uses live fused anchors against detached
    candidate-table probe rows ``candidate_weight.detach()``. The Lorentz
    distribution uses live fused anchors against detached fused prototype
    directions. Each KL direction detaches its teacher distribution; candidate
    table probe and Lorentz prototypes are detached, so gradients from this
    symmetric consistency reach only live fused anchor rows and candidate-table
    weights receive zero cross-consistency gradient.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    anchor_fused = fused_directions[anchor_item_ids]
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    table_probe = candidate_weight.detach()[prototype_table_rows]
    table_logits = anchor_fused @ table_probe.T
    table_logits = table_logits.masked_fill(self_mask, float(self_logit))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions, anchor_item_ids, prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel()))
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(table_logits).all()) or not bool(
        torch.isfinite(prototype_logits).all()
    ):
        raise RuntimeError("non-finite cross-geometry ranking logits")
    table_log_probs = torch.log_softmax(table_logits, dim=1)
    prototype_log_probs = torch.log_softmax(prototype_logits, dim=1)
    table_probs_teacher = torch.softmax(table_logits.detach(), dim=1)
    prototype_probs_teacher = torch.softmax(prototype_logits.detach(), dim=1)
    kl_prototype_to_table = (
        prototype_probs_teacher
        * (
            torch.log(prototype_probs_teacher.clamp_min(1e-12))
            - table_log_probs
        )
    ).sum(dim=1).mean()
    kl_table_to_prototype = (
        table_probs_teacher
        * (
            torch.log(table_probs_teacher.clamp_min(1e-12))
            - prototype_log_probs
        )
    ).sum(dim=1).mean()
    return 0.5 * (kl_prototype_to_table + kl_table_to_prototype)


def cross_geometry_detached_table_mixture_euclidean_to_lorentz_consistency_loss(
    fused_directions: torch.Tensor,
    anchor_item_ids: torch.Tensor,
    candidate_weight: torch.Tensor,
    prototype_catalog_ids: torch.Tensor,
    prototype_table_rows: torch.Tensor,
    view_directions: Sequence[torch.Tensor],
    attention_weights: torch.Tensor,
    *,
    prototype_logits: torch.Tensor | None = None,
    self_logit: float = NO_SELF_LOGIT,
) -> torch.Tensor:
    """Reverse one-way KL from detached-table mixture teacher to Lorentz student.

    Both teacher components and the Lorentz student are defined on the same
    self-excluded valid prototype support. The detached Euclidean teacher is the
    fixed 0.5/0.5 probability mixture of (i) detached fused-anchor logits against
    detached candidate-table probe rows and (ii) the detached attention-weighted
    probability mean of the per-view Euclidean table logits over the same
    support (view directions, attention weights and candidate-table probe all
    detached). The Lorentz student uses live fused anchors against detached
    fused prototypes. Only live fused anchor rows receive consistency gradients;
    candidate-table weights, view projections and attention weights receive
    zero cross-consistency gradient. If ``prototype_logits`` is supplied, it is
    reused as the live Lorentz student logits without detaching the live anchor
    path.
    """
    if fused_directions.ndim != 2 or candidate_weight.ndim != 2:
        raise ValueError("fused directions and candidate weight must be 2-D")
    if prototype_catalog_ids.ndim != 1 or prototype_table_rows.ndim != 1:
        raise ValueError("prototype catalog ids and table rows must be 1-D")
    if prototype_catalog_ids.shape != prototype_table_rows.shape:
        raise ValueError("prototype catalog ids and table rows must align")
    if prototype_catalog_ids.numel() < 2:
        raise ValueError("cross-geometry consistency needs at least two prototypes")
    if not view_directions:
        raise ValueError("at least one view direction is required")
    if attention_weights.ndim != 2:
        raise ValueError("attention weights must be 2-D")
    if attention_weights.shape != (fused_directions.shape[0], len(view_directions)):
        raise ValueError("attention weights must match items and views")
    for view_dir in view_directions:
        if view_dir.ndim != 2 or view_dir.shape[1] != candidate_weight.shape[1]:
            raise ValueError("view direction dimensions must match candidate weights")
    anchor_fused = fused_directions[anchor_item_ids]
    self_mask = prototype_catalog_ids.unsqueeze(0) == anchor_item_ids.unsqueeze(1)
    with torch.no_grad():
        table_probe = candidate_weight.detach()[prototype_table_rows]
        fused_teacher_logits = fused_directions.detach()[anchor_item_ids] @ table_probe.T
        fused_teacher_logits = fused_teacher_logits.masked_fill(
            self_mask, float(self_logit)
        )
        fused_teacher_probs = torch.softmax(fused_teacher_logits, dim=1)
        weights = attention_weights.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = []
        for view_dir in view_directions:
            view_logits = (
                view_dir.detach()[anchor_item_ids].to(dtype=fused_directions.dtype)
                @ table_probe.T
            )
            view_logits = view_logits.masked_fill(self_mask, float(self_logit))
            view_probs.append(torch.softmax(view_logits, dim=1))
        view_teacher_probs = (
            weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
        ).sum(dim=1)
        teacher_probs = 0.5 * (fused_teacher_probs + view_teacher_probs)
        teacher_log_probs = torch.log(teacher_probs.clamp_min(1e-12))
    if prototype_logits is None:
        prototype_logits = stop_gradient_prototype_hyperbolic_logits(
            fused_directions, anchor_item_ids, prototype_catalog_ids,
            self_logit=self_logit,
        )
    else:
        expected_shape = (int(anchor_item_ids.numel()), int(prototype_catalog_ids.numel()))
        if prototype_logits.ndim != 2 or tuple(prototype_logits.shape) != expected_shape:
            raise ValueError("prototype logits shape must match anchors x prototypes")
        prototype_logits = prototype_logits.masked_fill(self_mask, float(self_logit))
    if not bool(torch.isfinite(teacher_log_probs).all()) or not bool(
        torch.isfinite(prototype_logits).all()
    ):
        raise RuntimeError("non-finite cross-geometry ranking logits")
    student_log_probs = torch.log_softmax(prototype_logits, dim=1)
    return (
        teacher_probs
        * (teacher_log_probs - student_log_probs)
    ).sum(dim=1).mean()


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


def train_attention_weighted_live_attention_reverse_consensus_dual_geometry_view_fusion(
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
    temperature, and v41 attention-weighted Euclidean reverse consensus with
    live (non-detached) attention mixture weights in the teacher aggregation.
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
            consistency = attention_weighted_reverse_consensus_live_attention_teacher_euclidean_loss(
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
            print(f"[v104-live-attention-reverse] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_live_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_teacher": True,
        "teacher_attention_detached": False,
        "live_attention_teacher_gradient": True,
        "logit_consensus_teacher": False,
        "reverse_consensus_self_exclusion": False,
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LIVE_ATTENTION_TEACHER_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_detached_live_teacher_reverse_consensus_dual_geometry_view_fusion(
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
    valid-catalog stop-gradient Lorentz prototype CE, and v41 Euclidean reverse
    consensus using an equal unit-budget mixture of detached-attention and
    live-attention probability-space teachers.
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
            consistency = attention_weighted_reverse_consensus_detached_live_teacher_euclidean_loss(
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
            print(f"[v105-detached-live-reverse] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_teacher_aggregation": "equal_unit_budget_detached_and_live_attention_probability_mixture",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_teacher": True,
        "detached_teacher_mixture": True,
        "live_teacher_mixture": True,
        "detached_teacher_mixture_weight": 0.5,
        "live_teacher_mixture_weight": 0.5,
        "teacher_attention_detached": False,
        "live_attention_teacher_gradient": True,
        "logit_consensus_teacher": False,
        "reverse_consensus_self_exclusion": False,
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_DETACHED_LIVE_TEACHER_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_reverse_consensus_and_per_view_lorentz_prototype_label_ce_dual_geometry_view_fusion(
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
    per_view_mode: str = "label_ce",
):
    """Train ViewFusion with v3-exact full-catalog Euclidean CE plus
    valid-catalog stop-gradient Lorentz prototype CE, v41 detached-attention
    full-catalog Euclidean reverse consensus, and an additive uniform-average
    per-view Lorentz objective at fixed unit weight 1.0.

    ``per_view_mode='label_ce'`` (v106) supervises views against target labels;
    ``per_view_mode='self_distillation'`` (v107) distills the detached fused
    anchor Lorentz prototype distribution into each live view student.
    """
    if per_view_mode not in ("label_ce", "self_distillation"):
        raise ValueError(f"unsupported per_view_mode: {per_view_mode}")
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
            if per_view_mode == "label_ce":
                per_view_loss = per_view_lorentz_prototype_label_ce_loss(
                    view_directions,
                    fused_all,
                    proto_catalog_t,
                    batch_anchor,
                    batch_target_proto,
                    view_masks=[mask[batch_anchor] for mask in valid_t],
                    self_logit=NO_SELF_LOGIT,
                )
            else:
                per_view_loss = per_view_lorentz_self_distillation_loss(
                    view_directions,
                    fused_all,
                    proto_catalog_t,
                    batch_anchor,
                    view_masks=[mask[batch_anchor] for mask in valid_t],
                    self_logit=NO_SELF_LOGIT,
                )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
                + 1.0 * per_view_loss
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
            print(f"[v107-{per_view_mode}] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "attention_weighted_teacher": True,
        "teacher_attention_detached": True,
        "live_attention_teacher_gradient": False,
        "logit_consensus_teacher": False,
        "reverse_consensus_self_exclusion": False,
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": False,
        **(
            {
                "per_view_lorentz_prototype_label_ce": True,
                "per_view_lorentz_prototype_label_ce_weight": 1.0,
                "per_view_lorentz_prototype_label_ce_average": "uniform_over_available_views",
                "per_view_prototype_stop_gradient": True,
                "per_view_attention_used": False,
                "protected_v3_v41_base_unchanged": True,
            }
            if per_view_mode == "label_ce"
            else {
                "per_view_lorentz_self_distillation": True,
                "per_view_lorentz_self_distillation_weight": 1.0,
                "per_view_lorentz_self_distillation_average": "uniform_over_available_views",
                "per_view_fused_teacher_detached": True,
                "per_view_prototype_stop_gradient": True,
                "per_view_label_supervision": False,
                "per_view_attention_used": False,
                "protected_v3_v41_base_unchanged": True,
            }
        ),
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": (
            ATTENTION_WEIGHTED_REVERSE_CONSENSUS_AND_PER_VIEW_LORENTZ_PROTOTYPE_LABEL_CE_DUAL_GEOMETRY_MODEL
            if per_view_mode == "label_ce"
            else ATTENTION_WEIGHTED_REVERSE_CONSENSUS_AND_PER_VIEW_LORENTZ_SELF_DISTILLATION_DUAL_GEOMETRY_MODEL
        ),
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_reverse_consensus_and_per_view_lorentz_self_distillation_dual_geometry_view_fusion(
    *args,
    **kwargs,
):
    """v107 trainer wrapper: v3/v41 base plus fused-anchor Lorentz
    self-distillation into live per-view students at fixed unit weight 1.0.
    """
    return train_attention_weighted_reverse_consensus_and_per_view_lorentz_prototype_label_ce_dual_geometry_view_fusion(
        *args, per_view_mode="self_distillation", **kwargs
    )


def train_cross_geometry_symmetric_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3-exact full-catalog Euclidean CE, valid-catalog
    stop-gradient Lorentz prototype CE, attention-weighted Euclidean reverse
    consensus, and symmetric cross-geometry consistency between the live
    Euclidean candidate table and detached Lorentz prototypes.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("cross-geometry consistency needs at least two table prototypes")
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            cross_consistency = cross_geometry_symmetric_consistency_loss(
                fused_all, batch_anchor, candidates.weight,
                cross_proto_t, cross_table_rows_t,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * cross_consistency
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
            print(f"[v76-cross-geometry] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "cross_geometry_support": int(len(cross_proto_ids)),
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
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "cross_geometry_consistency_symmetric": True,
        "cross_geometry_consistency_space": "valid_prototype_catalog_euclidean_vs_lorentz",
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": CROSS_GEOMETRY_SYMMETRIC_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_lorentz_to_euclidean_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3-exact full-catalog Euclidean CE, valid-catalog
    stop-gradient Lorentz prototype CE, attention-weighted Euclidean reverse
    consensus, and one-way detached Lorentz-to-Euclidean cross-geometry
    consistency on the shared valid-prototype support.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("cross-geometry consistency needs at least two table prototypes")
    reuse_prototype_logits = len(prototype_table_pairs) == len(prototype_catalog_ids)
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            cross_consistency = cross_geometry_lorentz_to_euclidean_consistency_loss(
                fused_all, batch_anchor, candidates.weight,
                cross_proto_t, cross_table_rows_t,
                prototype_logits=p_logits if reuse_prototype_logits else None,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * cross_consistency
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
            print(f"[v77-lorentz-to-euclidean] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "cross_geometry_support": int(len(cross_proto_ids)),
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
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "cross_geometry_consistency_symmetric": False,
        "cross_geometry_consistency_direction": "prototype_lorentz_to_table_euclid",
        "cross_geometry_consistency_space": "valid_prototype_catalog_euclidean_vs_lorentz",
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "cross_geometry_reused_prototype_logits": bool(reuse_prototype_logits),
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": LORENTZ_TO_EUCLIDEAN_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_detached_table_lorentz_to_euclidean_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3-exact full-catalog Euclidean CE, valid-catalog
    stop-gradient Lorentz prototype CE, attention-weighted Euclidean reverse
    consensus, and one-way detached Lorentz-to-Euclidean cross-geometry
    consistency using a detached candidate-table probe.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("cross-geometry consistency needs at least two table prototypes")
    reuse_prototype_logits = len(prototype_table_pairs) == len(prototype_catalog_ids)
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            cross_consistency = cross_geometry_lorentz_to_detached_euclidean_consistency_loss(
                fused_all, batch_anchor, candidates.weight,
                cross_proto_t, cross_table_rows_t,
                prototype_logits=p_logits if reuse_prototype_logits else None,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * cross_consistency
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
            print(f"[v78-detached-table] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "cross_geometry_support": int(len(cross_proto_ids)),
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
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "cross_geometry_consistency_symmetric": False,
        "cross_geometry_consistency_direction": "prototype_lorentz_to_detached_table_euclid",
        "cross_geometry_consistency_space": "valid_prototype_catalog_euclidean_vs_lorentz",
        "cross_geometry_table_detached": True,
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "cross_geometry_reused_prototype_logits": bool(reuse_prototype_logits),
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": DETACHED_TABLE_LORENTZ_TO_EUCLIDEAN_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_reverse_detached_table_euclidean_to_lorentz_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3-exact full-catalog Euclidean CE, valid-catalog
    stop-gradient Lorentz prototype CE, attention-weighted Euclidean reverse
    consensus, and reverse one-way Euclidean-to-Lorentz cross-geometry
    consistency using a detached candidate-table probe.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("cross-geometry consistency needs at least two table prototypes")
    reuse_prototype_logits = len(prototype_table_pairs) == len(prototype_catalog_ids)
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            cross_consistency = cross_geometry_detached_euclidean_to_lorentz_consistency_loss(
                fused_all, batch_anchor, candidates.weight,
                cross_proto_t, cross_table_rows_t,
                prototype_logits=p_logits if reuse_prototype_logits else None,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * cross_consistency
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
            print(f"[v79-reverse-detached-table] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "cross_geometry_support": int(len(cross_proto_ids)),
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
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "cross_geometry_consistency_symmetric": False,
        "cross_geometry_consistency_direction": "detached_table_euclid_to_prototype_lorentz",
        "cross_geometry_consistency_space": "valid_prototype_catalog_euclidean_vs_lorentz",
        "cross_geometry_table_detached": True,
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "cross_geometry_reused_prototype_logits": bool(reuse_prototype_logits),
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": DETACHED_TABLE_EUCLIDEAN_TO_LORENTZ_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_detached_table_symmetric_consistency_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3-exact full-catalog Euclidean CE, valid-catalog
    stop-gradient Lorentz prototype CE, attention-weighted Euclidean reverse
    consensus, and symmetric bidirectional consistency using a detached
    candidate-table probe in both directions.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("cross-geometry consistency needs at least two table prototypes")
    reuse_prototype_logits = len(prototype_table_pairs) == len(prototype_catalog_ids)
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            cross_consistency = cross_geometry_detached_table_symmetric_consistency_loss(
                fused_all, batch_anchor, candidates.weight,
                cross_proto_t, cross_table_rows_t,
                prototype_logits=p_logits if reuse_prototype_logits else None,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * cross_consistency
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
            print(f"[v80-detached-table-symmetric] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "cross_geometry_support": int(len(cross_proto_ids)),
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
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "cross_geometry_consistency_symmetric": True,
        "cross_geometry_consistency_direction": "detached_table_symmetric_bidirectional",
        "cross_geometry_consistency_space": "valid_prototype_catalog_euclidean_vs_lorentz",
        "cross_geometry_table_detached": True,
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "cross_geometry_reused_prototype_logits": bool(reuse_prototype_logits),
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": DETACHED_TABLE_SYMMETRIC_CONSISTENCY_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_detached_table_mixture_euclidean_to_lorentz_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3-exact full-catalog Euclidean CE, valid-catalog
    stop-gradient Lorentz prototype CE, attention-weighted Euclidean reverse
    consensus, and reverse one-way Euclidean-to-Lorentz cross-geometry
    consistency whose detached Euclidean teacher is the fixed 0.5/0.5
    probability mixture of detached fused-anchor table logits and detached
    attention-weighted per-view table logits over the self-excluded valid
    prototype support.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("cross-geometry consistency needs at least two table prototypes")
    reuse_prototype_logits = len(prototype_table_pairs) == len(prototype_catalog_ids)
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            cross_consistency = cross_geometry_detached_table_mixture_euclidean_to_lorentz_consistency_loss(
                fused_all, batch_anchor, candidates.weight,
                cross_proto_t, cross_table_rows_t,
                view_directions, attention_weights,
                prototype_logits=p_logits if reuse_prototype_logits else None,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * cross_consistency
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
            print(f"[v81-detached-table-mixture] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "cross_geometry_support": int(len(cross_proto_ids)),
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
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "cross_geometry_consistency_symmetric": False,
        "cross_geometry_consistency_direction": "detached_table_mixture_euclid_to_prototype_lorentz",
        "cross_geometry_consistency_space": "valid_prototype_catalog_self_excluded_euclidean_mixture_vs_lorentz",
        "cross_geometry_teacher_mixture_weight_fused": 0.5,
        "cross_geometry_teacher_mixture_weight_attention_views": 0.5,
        "cross_geometry_teacher_aggregation": "equal_probability_mixture_fused_and_attention_weighted_views",
        "cross_geometry_table_detached": True,
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "cross_geometry_view_teacher_detached": True,
        "cross_geometry_attention_weights_detached": True,
        "cross_geometry_reused_prototype_logits": bool(reuse_prototype_logits),
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": DETACHED_TABLE_MIXTURE_EUCLIDEAN_TO_LORENTZ_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_v3_reverse_detached_table_euclidean_to_lorentz_consistency_dual_geometry_view_fusion(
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
    """Train ViewFusion on the v3 dual-geometry base with a single reverse
    detached-table Euclidean-to-Lorentz consistency term and no auxiliary
    attention-weighted Euclidean reverse-consensus term.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("cross-geometry consistency needs at least two table prototypes")
    reuse_prototype_logits = len(prototype_table_pairs) == len(prototype_catalog_ids)
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            fused_all, _ = fusion(views_t, valid_t)
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            cross_consistency = v3_reverse_detached_table_euclidean_to_lorentz_consistency_loss(
                fused_all, batch_anchor, candidates.weight,
                cross_proto_t, cross_table_rows_t,
                prototype_logits=p_logits if reuse_prototype_logits else None,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * cross_consistency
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
            print(f"[v82-v3-reverse-consistency] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "cross_geometry_support": int(len(cross_proto_ids)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(VIEW_NORMALIZE),
        "fuse_normalize": bool(FUSE_NORMALIZE),
        "candidate_weight_decay": float(CANDIDATE_WEIGHT_DECAY),
        "candidate_table": True,
        "stop_gradient_prototypes": True,
        "reverse_consensus_consistency": False,
        "reverse_consensus_consistency_weight": 0.0,
        "attention_weighted_reverse_consensus_consistency_dual_geometry": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "cross_geometry_consistency_symmetric": False,
        "cross_geometry_consistency_direction": "detached_table_euclid_to_prototype_lorentz",
        "cross_geometry_consistency_space": "valid_prototype_catalog_euclidean_vs_lorentz",
        "cross_geometry_table_detached": True,
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "cross_geometry_reused_prototype_logits": bool(reuse_prototype_logits),
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": V3_REVERSE_DETACHED_TABLE_EUCLIDEAN_TO_LORENTZ_CONSISTENCY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_dual_consistency_unit_budget_mixture_dual_geometry_view_fusion(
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
    """Train ViewFusion on the v3 dual-geometry base with a fixed 0.5/0.5
    single-unit-budget mixture of v41 attention-weighted Euclidean
    reverse-consensus and v82 reverse detached-table Euclidean-to-Lorentz
    consistency.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("cross-geometry consistency needs at least two table prototypes")
    reuse_prototype_logits = len(prototype_table_pairs) == len(prototype_catalog_ids)
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            consistency_mixture = dual_consistency_unit_budget_mixture_loss(
                fused_all, batch_anchor, candidates.weight,
                cross_proto_t, cross_table_rows_t,
                view_directions, attention_weights,
                prototype_logits=p_logits if reuse_prototype_logits else None,
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(p_logits, batch_target_proto)
                + REVERSE_CONSENSUS_CONSISTENCY_WEIGHT * consistency_mixture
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
            print(f"[v83-dual-consistency-mixture] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "cross_geometry_support": int(len(cross_proto_ids)),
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
        "reverse_consensus_consistency_weight": 0.5,
        "reverse_consensus_consistency_space": "full_catalog_euclidean_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": 0.5,
        "cross_geometry_consistency_symmetric": False,
        "cross_geometry_consistency_direction": "detached_table_euclid_to_prototype_lorentz",
        "cross_geometry_consistency_space": "valid_prototype_catalog_euclidean_vs_lorentz",
        "cross_geometry_table_detached": True,
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "cross_geometry_reused_prototype_logits": bool(reuse_prototype_logits),
        "dual_consistency_unit_budget_equal_mixture": True,
        "consistency_budget_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "consistency_mixture_attention_weight": 0.5,
        "consistency_mixture_reverse_detached_table_weight": 0.5,
        "v3_base_without_attention_reverse_consensus": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": DUAL_CONSISTENCY_UNIT_BUDGET_EQUAL_MIXTURE_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_prototype_support_attention_reverse_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion on the v3 dual-geometry base with attention-weighted
    Euclidean reverse consensus over the same self-excluded valid-prototype
    support as the stop-gradient Lorentz prototype CE.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("prototype-support consistency needs at least two table prototypes")
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            consistency = attention_weighted_reverse_consensus_prototype_support_euclidean_consistency_loss(
                fused_all, view_directions, attention_weights,
                candidates.weight, batch_anchor, cross_proto_t, cross_table_rows_t,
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
            print(f"[v84-proto-support-attn-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "consistency_prototype_support": int(len(cross_proto_ids)),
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
        "reverse_consensus_consistency_space": "valid_prototype_catalog_euclidean_logits_self_excluded",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "reverse_consensus_self_exclusion": True,
        "prototype_support_aligned_reverse_consensus": True,
        "cross_geometry_consistency": False,
        "cross_geometry_consistency_weight": 0.0,
        "v3_base_without_attention_reverse_consensus": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": PROTOTYPE_SUPPORT_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_dual_support_attention_reverse_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion on the v3 dual-geometry base with a fixed 0.5/0.5
    single-unit-budget mixture of full-catalog and prototype-support
    self-excluded attention-weighted Euclidean reverse consensus.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("prototype-support consistency needs at least two table prototypes")
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            consistency = dual_support_attention_reverse_consensus_unit_budget_mixture_loss(
                fused_all, view_directions, attention_weights,
                candidates.weight, batch_anchor, cross_proto_t, cross_table_rows_t,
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
            print(f"[v85-dual-support-attn-mixture] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "consistency_prototype_support": int(len(cross_proto_ids)),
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
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "dual_support_attention_reverse_consensus_equal_mixture": True,
        "consistency_budget_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "consistency_mixture_full_catalog_weight": 0.5,
        "consistency_mixture_prototype_support_weight": 0.5,
        "full_catalog_attention_reverse_consensus": True,
        "prototype_support_self_excluded_attention_reverse_consensus": True,
        "full_catalog_reverse_consensus_self_exclusion": False,
        "prototype_support_reverse_consensus_self_exclusion": True,
        "cross_geometry_consistency": False,
        "cross_geometry_consistency_weight": 0.0,
        "v3_base_without_attention_reverse_consensus": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": DUAL_SUPPORT_ATTENTION_REVERSE_CONSENSUS_UNIT_BUDGET_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_confidence_weighted_attention_reverse_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3/v41 dual-geometry ranking and confidence-weighted
    full-catalog attention reverse consensus.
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
            consistency = confidence_weighted_attention_reverse_consensus_euclidean_consistency_loss(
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
            print(f"[v86-confidence-weighted-attn] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "confidence_weighted_reverse_consensus_consistency": True,
        "confidence_weighting": "entropy_certainty_1_minus_h_over_log_C",
        "confidence_entropy_normalization": "log_full_catalog_size",
        "cross_geometry_consistency": False,
        "cross_geometry_consistency_weight": 0.0,
        "v3_base_without_attention_reverse_consensus": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": CONFIDENCE_WEIGHTED_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_self_excluded_full_catalog_attention_reverse_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3/v41 dual-geometry ranking and self-excluded
    full-catalog attention reverse consensus.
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
            batch_anchor_catalog = torch.as_tensor(
                [full_index[int(item)] for item in batch_anchor.detach().cpu().tolist()],
                dtype=torch.long,
                device=device_obj,
            )
            consistency = self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                candidates.weight,
                batch_anchor,
                anchor_catalog_ids=batch_anchor_catalog,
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
            print(f"[v87-self-excluded-full-attn] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_space": "full_catalog_euclidean_logits_self_excluded",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "self_excluded_full_catalog_attention_reverse_consensus": True,
        "full_catalog_attention_reverse_consensus": True,
        "full_catalog_reverse_consensus_self_exclusion": True,
        "confidence_weighted_reverse_consensus_consistency": False,
        "cross_geometry_consistency": False,
        "cross_geometry_consistency_weight": 0.0,
        "v3_base_without_attention_reverse_consensus": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": SELF_EXCLUDED_FULL_CATALOG_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_self_excluded_full_catalog_euclidean_and_attention_reverse_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion with target-aware self-excluded main full-catalog
    Euclidean CE, stop-gradient Lorentz prototype CE, and v87 self-excluded
    full-catalog attention reverse consensus.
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
    anchor_catalog_t = torch.as_tensor(
        np.asarray([full_index[int(a)] for a in anchor_ids], dtype=np.int64),
        dtype=torch.long,
        device=device_obj,
    )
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
            batch_anchor_catalog = anchor_catalog_t[batch_indices]
            batch_target_full = target_full_t[batch_indices]
            batch_target_proto = target_proto_t[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            main_ce = self_excluded_full_catalog_euclidean_cross_entropy(
                fused_all[batch_anchor],
                candidates.weight,
                batch_target_full,
                batch_anchor_catalog,
            )
            p_logits = stop_gradient_prototype_hyperbolic_logits(
                fused_all, batch_anchor, proto_catalog_t, self_logit=NO_SELF_LOGIT
            )
            consistency = self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                candidates.weight,
                batch_anchor,
                anchor_catalog_ids=batch_anchor_catalog,
            )
            loss = (
                main_ce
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
            print(f"[v88-self-excluded-full-euclid-attn] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_space": "full_catalog_euclidean_logits_self_excluded",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "self_excluded_full_catalog_attention_reverse_consensus": True,
        "full_catalog_attention_reverse_consensus": True,
        "full_catalog_reverse_consensus_self_exclusion": True,
        "self_excluded_full_catalog_euclidean_cross_entropy": True,
        "target_aware_identity_self_mask": True,
        "confidence_weighted_reverse_consensus_consistency": False,
        "cross_geometry_consistency": False,
        "cross_geometry_consistency_weight": 0.0,
        "v3_base_without_attention_reverse_consensus": False,
        "self_exclusion_euclidean": True,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": SELF_EXCLUDED_FULL_CATALOG_EUCLIDEAN_AND_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_hyperbolic_prototype_space_attention_reverse_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3/v41 dual-geometry ranking and hyperbolic
    prototype-space attention reverse consensus.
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
            consistency = hyperbolic_prototype_space_attention_reverse_consensus_consistency_loss(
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
            print(f"[v89-hyperbolic-proto-attn] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_space": "prototype_catalog_lorentz_hyperbolic_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "hyperbolic_prototype_space_attention_reverse_consensus_consistency": True,
        "hyperbolic_prototype_space_consistency_curvature": float(CURVATURE),
        "hyperbolic_prototype_space_consistency_self_exclusion": True,
        "hyperbolic_prototype_space_consistency_prototype_catalog": int(len(prototype_catalog_ids)),
        "euclidean_full_catalog_attention_reverse_consensus": False,
        "self_excluded_full_catalog_attention_reverse_consensus": False,
        "confidence_weighted_reverse_consensus_consistency": False,
        "cross_geometry_consistency": False,
        "cross_geometry_consistency_weight": 0.0,
        "v3_base_without_attention_reverse_consensus": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": HYPERBOLIC_PROTOTYPE_SPACE_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_dual_geometry_attention_reverse_consensus_mixture_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3/v41 dual-geometry ranking and fixed 0.5/0.5
    Euclidean full-catalog + hyperbolic prototype-space attention consensus.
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
            consistency = dual_geometry_attention_reverse_consensus_mixture_loss(
                fused_all,
                view_directions,
                attention_weights,
                candidates.weight,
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
            print(f"[v90-dual-geometry-attn-mixture] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_space": "dual_geometry_mixture_full_catalog_euclidean_and_prototype_lorentz_hyperbolic_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "dual_geometry_attention_reverse_consensus_mixture": True,
        "consistency_budget_weight": 1.0,
        "euclidean_full_catalog_attention_reverse_consensus_weight": 0.5,
        "hyperbolic_prototype_space_attention_reverse_consensus_weight": 0.5,
        "euclidean_full_catalog_attention_reverse_consensus": True,
        "hyperbolic_prototype_space_attention_reverse_consensus_consistency": True,
        "hyperbolic_prototype_space_consistency_curvature": float(CURVATURE),
        "hyperbolic_prototype_space_consistency_self_exclusion": True,
        "hyperbolic_prototype_space_consistency_prototype_catalog": int(len(prototype_catalog_ids)),
        "confidence_weighted_reverse_consensus_consistency": False,
        "cross_geometry_consistency": False,
        "cross_geometry_consistency_weight": 0.0,
        "v3_base_without_attention_reverse_consensus": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": DUAL_GEOMETRY_ATTENTION_REVERSE_CONSENSUS_MIXTURE_DUAL_GEOMETRY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_logit_consensus_prototype_support_lorentz_to_lorentz_consistency_dual_geometry_view_fusion(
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
    """Train ViewFusion on the v3 dual-geometry base with one directed
    attention-weighted logit-consensus prototype-support Lorentz-to-Lorentz
    consistency term.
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
    prototype_table_pairs = [
        (int(item), full_index[int(item)])
        for item in prototype_catalog_ids
        if int(item) in full_index
    ]
    if len(prototype_table_pairs) < 2:
        raise ValueError("cross-geometry consistency needs at least two table prototypes")
    reuse_prototype_logits = len(prototype_table_pairs) == len(prototype_catalog_ids)
    cross_proto_ids = np.asarray([pair[0] for pair in prototype_table_pairs], dtype=np.int64)
    cross_table_rows = np.asarray([pair[1] for pair in prototype_table_pairs], dtype=np.int64)
    proto_catalog_t = torch.as_tensor(prototype_catalog_ids, dtype=torch.long, device=device_obj)
    cross_proto_t = torch.as_tensor(cross_proto_ids, dtype=torch.long, device=device_obj)
    cross_table_rows_t = torch.as_tensor(cross_table_rows, dtype=torch.long, device=device_obj)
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
            consistency = attention_weighted_logit_consensus_prototype_support_lorentz_to_lorentz_consistency_loss(
                fused_all,
                view_directions,
                attention_weights,
                batch_anchor,
                cross_proto_t,
                prototype_logits=p_logits if reuse_prototype_logits else None,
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
            print(f"[v97-hyperbolic-logit-consensus-lorentz-to-lorentz] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency": False,
        "reverse_consensus_consistency_weight": 0.0,
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_teacher": True,
        "logit_consensus_teacher": True,
        "reverse_consensus_self_exclusion": True,
        "cross_geometry_support": int(len(cross_proto_ids)),
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "cross_geometry_consistency_symmetric": False,
        "cross_geometry_consistency_direction": "attention_weighted_logit_consensus_lorentz_prototype_support_to_prototype_lorentz",
        "cross_geometry_consistency_space": "valid_prototype_catalog_attention_weighted_logit_consensus_lorentz_vs_lorentz",
        "cross_geometry_table_detached": True,
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "cross_geometry_reused_prototype_logits": bool(reuse_prototype_logits),
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LOGIT_CONSENSUS_PROTOTYPE_SUPPORT_LORENTZ_TO_LORENTZ_CONSISTENCY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_logit_consensus_full_catalog_euclidean_consistency_dual_geometry_view_fusion(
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
    temperature, and attention-weighted full-catalog Euclidean logit-consensus
    reverse consistency.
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
            consistency = attention_weighted_logit_consensus_full_catalog_euclidean_consistency_loss(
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
            print(f"[v98-full-catalog-euclid-logit-consensus] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_logit_consensus",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_teacher": True,
        "logit_consensus_teacher": True,
        "reverse_consensus_self_exclusion": False,
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LOGIT_CONSENSUS_FULL_CATALOG_EUCLIDEAN_CONSISTENCY_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_lorentz_candidate_table_reverse_consensus_dual_geometry_view_fusion(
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
    temperature, and attention-weighted probability-mean teacher aligned to a
    live fused-anchor Lorentz candidate-table student.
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
            consistency = attention_weighted_reverse_consensus_lorentz_candidate_table_consistency_loss(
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
            print(f"[v99-lorentz-candidate-table-reverse] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_space": "full_catalog_lorentz_candidate_table",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_teacher": True,
        "logit_consensus_teacher": False,
        "student_geometry": "lorentz_candidate_table",
        "student_candidate_table_detached": True,
        "candidate_table_unit_normalized_for_student": True,
        "reverse_consensus_self_exclusion": False,
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LORENTZ_CANDIDATE_TABLE_REVERSE_CONSENSUS_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_lorentz_raw_candidate_table_reverse_consensus_dual_geometry_view_fusion(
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
    temperature, and attention-weighted probability-mean teacher aligned to a
    live fused-anchor Lorentz student over raw unnormalized candidate-table rows.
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
            consistency = attention_weighted_reverse_consensus_lorentz_raw_candidate_table_consistency_loss(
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
            print(f"[v100-lorentz-raw-candidate-table-reverse] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_space": "full_catalog_lorentz_raw_candidate_table",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_teacher": True,
        "logit_consensus_teacher": False,
        "student_geometry": "lorentz_raw_candidate_table",
        "student_candidate_table_detached": True,
        "candidate_table_unit_normalized_for_student": False,
        "candidate_table_radial_coordinates_learned": True,
        "reverse_consensus_self_exclusion": False,
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LORENTZ_RAW_CANDIDATE_TABLE_REVERSE_CONSENSUS_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_lorentz_tanh_candidate_table_reverse_consensus_dual_geometry_view_fusion(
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
    temperature, and attention-weighted probability-mean teacher aligned to a
    live fused-anchor Lorentz student over bounded-tanh radial candidate rows.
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
            consistency = attention_weighted_reverse_consensus_lorentz_tanh_candidate_table_consistency_loss(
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
            print(f"[v101-lorentz-tanh-candidate-table-reverse] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency_space": "full_catalog_lorentz_tanh_candidate_table",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_teacher": True,
        "logit_consensus_teacher": False,
        "student_geometry": "lorentz_tanh_candidate_table",
        "student_candidate_table_detached": True,
        "candidate_table_unit_normalized_for_student": False,
        "candidate_table_radial_coordinates_learned": True,
        "candidate_table_bounded_tanh_radial_prototypes": True,
        "reverse_consensus_self_exclusion": False,
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LORENTZ_TANH_CANDIDATE_TABLE_REVERSE_CONSENSUS_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_reverse_consensus_bounded_tanh_lorentz_candidate_table_ce_dual_geometry_view_fusion(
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
    """Train ViewFusion with v3-exact full-catalog Euclidean CE, v41
    attention-weighted probability-space full-catalog Euclidean reverse
    consensus, and a label-supervised bounded-tanh radial candidate-table
    Lorentz CE replacing the old stop-gradient prototype CE.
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
    anchor_t = torch.as_tensor(anchor_ids, dtype=torch.long, device=device_obj)
    target_full_t = torch.as_tensor(target_full, dtype=torch.long, device=device_obj)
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
            optimizer.zero_grad(set_to_none=True)
            fused_all, _, view_directions, attention_weights = fusion.forward_with_views(
                views_t, valid_t, return_attention=True
            )
            query = fused_all[batch_anchor]
            e_logits = v3_faithful_euclidean_logits(query, candidates.weight)
            h_logits = bounded_tanh_radial_lorentz_candidate_table_logits(
                fused_all, candidates.weight, batch_anchor
            )
            consistency = attention_weighted_reverse_consensus_euclidean_consistency_loss(
                fused_all, view_directions, attention_weights, candidates.weight, batch_anchor
            )
            loss = (
                F.cross_entropy(e_logits, batch_target_full)
                + F.cross_entropy(h_logits, batch_target_full)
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
            print(f"[v102-lorentz-candidate-label-ce] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "stop_gradient_prototypes": False,
        "reverse_consensus_consistency": True,
        "reverse_consensus_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "reverse_consensus_consistency_space": "full_catalog_euclidean_logits",
        "reverse_consensus_consistency_teacher_aggregation": "attention_weighted_probability_mean",
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_teacher": True,
        "logit_consensus_teacher": False,
        "reverse_consensus_self_exclusion": False,
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": False,
        "cross_geometry_consistency": False,
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": False,
        "prototype_weight": 0.0,
        "lorentz_label_ce": True,
        "lorentz_label_ce_weight": 1.0,
        "lorentz_label_ce_support": int(len(full_catalog_ids)),
        "lorentz_label_ce_self_exclusion": False,
        "lorentz_candidate_prototype_source": "live_candidate_table",
        "lorentz_candidate_prototypes_bounded_tanh_radial": True,
        "lorentz_candidate_prototypes_live": True,
        "old_stop_gradient_prototype_ce_removed": True,
        "hyperbolic_model": BOUNDED_TANH_RADIAL_LORENTZ_CANDIDATE_TABLE_LABEL_CE_MODEL,
        "curvature": float(CURVATURE),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "training_top1": accuracies["top1"],
        "training_top5": accuracies["top5"],
        "training_top10": accuracies["top10"],
    }
    return fusion, candidates, stats


def train_attention_weighted_lorentz_tanh_teacher_euclidean_student_reverse_consensus_dual_geometry_view_fusion(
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
    """Train ViewFusion on the unchanged v3 dual-geometry base plus a directed
    cross-geometry KL from detached attention-weighted per-view bounded-tanh
    Lorentz candidate-table prototype teacher to live fused-anchor full-catalog
    Euclidean candidate-table student (v41 student).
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
            consistency = attention_weighted_reverse_consensus_lorentz_tanh_teacher_euclidean_student_loss(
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
            print(f"[v103-lorentz-teacher-euclid-student-reverse] epoch={epoch} loss={mean_loss:.6f}", flush=True)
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
        "reverse_consensus_consistency": False,
        "reverse_consensus_consistency_weight": 0.0,
        "attention_weighted_reverse_consensus_consistency_dual_geometry": True,
        "attention_weighted_teacher": True,
        "logit_consensus_teacher": False,
        "reverse_consensus_self_exclusion": False,
        "consistency_budget_weight": 1.0,
        "confidence_weighted_reverse_consensus_consistency": False,
        "v3_base_without_attention_reverse_consensus": True,
        "cross_geometry_consistency": True,
        "cross_geometry_consistency_weight": float(REVERSE_CONSENSUS_CONSISTENCY_WEIGHT),
        "cross_geometry_consistency_symmetric": False,
        "cross_geometry_consistency_direction": "attention_weighted_lorentz_tanh_candidate_table_teacher_to_euclidean_student",
        "cross_geometry_consistency_space": "full_catalog_euclidean_logits",
        "cross_geometry_table_detached": True,
        "cross_geometry_prototype_detached": True,
        "cross_geometry_teacher_detached": True,
        "cross_geometry_reused_prototype_logits": False,
        "teacher_geometry": "lorentz_bounded_tanh_candidate_table",
        "teacher_candidate_prototypes_bounded_tanh_radial": True,
        "student_geometry": "euclidean_full_catalog_candidate_table",
        "self_exclusion_euclidean": False,
        "self_exclusion_prototype": True,
        "prototype_weight": 1.0,
        "hyperbolic_model": ATTENTION_WEIGHTED_LORENTZ_TANH_TEACHER_EUCLIDEAN_STUDENT_REVERSE_CONSENSUS_MODEL,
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
