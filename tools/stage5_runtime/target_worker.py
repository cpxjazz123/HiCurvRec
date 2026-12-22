#!/usr/bin/env python3
"""Deterministic target-coordinate worker for the Stage5 MCP server.

The worker runs in a pinned single-thread deterministic environment, verifies
the exact canonical view cache contract, trains the MotifGraphSID v3 fusion
target with fixed source constants, and serializes the resulting target NPZ
with deterministic ZIP metadata.  It never uses a tolerance to accept a view
cache mismatch.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.research.motif_view_contract import (  # noqa: E402
    DETERMINISTIC_ENV,
    array_fingerprint,
    pin_deterministic_environment,
    save_npz_deterministic,
    sha256_file,
    verify_views_contract,
)

pin_deterministic_environment()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

_V3_TREE = _REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_motifgraphsid_v3_det_rq"
if str(_V3_TREE) not in sys.path:
    sys.path.insert(0, str(_V3_TREE))
import motifgraphsid as M  # noqa: E402

VIEW_DIM = int(M.VIEW_DIM)
SUPPORTED_SPECS = {
    "A": "A",
    "v3": "A",
    "E": "E",
    "F": "F",
    "G": "G",
    "G_full": "G_full",
    "g_full": "G_full",
    "G_p4": "G_p4",
    "g_p4": "G_p4",
    "G_k13": "G_k13",
    "g_k13": "G_k13",
    "G_c4": "G_c4",
    "g_c4": "G_c4",
    "G_uniform": "G_uniform",
    "g_uniform": "G_uniform",
    "G1_uniform": "G1_uniform",
    "g1_uniform": "G1_uniform",
    "G1": "G1",
    "g1": "G1",
    "G2": "G2",
    "g2": "G2",
    "G1_G2": "G1_G2",
    "g1_g2": "G1_G2",
    "G3": "G3",
    "g3": "G3",
    "G4": "G4",
    "g4": "G4",
    "G5": "G5",
    "g5": "G5",
    "G6": "G6",
    "g6": "G6",
    "G7": "G7",
    "g7": "G7",
    "G8": "G8",
    "g8": "G8",
    "G9": "G9",
    "g9": "G9",
    "G10": "G10",
    "g10": "G10",
    "G11": "G11",
    "g11": "G11",
    "G12": "G12",
    "g12": "G12",
    "G13": "G13",
    "g13": "G13",
    "G_direct_uniform": "G_direct_uniform",
    "g_direct_uniform": "G_direct_uniform",
}
_CONTINUOUS_COMMON = {
    "view_names": ("P4", "K1,3", "C4"),
    "projection_normalize": False,
    "residual_alpha": None,
}
CONTINUOUS_SPEC_VIEWS = {
    "G": {**_CONTINUOUS_COMMON, "uniform_attention": False},
    "G_full": {
        "view_names": ("full_graph",),
        "uniform_attention": False,
        "projection_normalize": False,
        "residual_alpha": None,
    },
    "G_p4": {
        "view_names": ("P4",),
        "uniform_attention": False,
        "projection_normalize": False,
        "residual_alpha": None,
    },
    "G_k13": {
        "view_names": ("K1,3",),
        "uniform_attention": False,
        "projection_normalize": False,
        "residual_alpha": None,
    },
    "G_c4": {
        "view_names": ("C4",),
        "uniform_attention": False,
        "projection_normalize": False,
        "residual_alpha": None,
    },
    "G_uniform": {**_CONTINUOUS_COMMON, "uniform_attention": True},
    "G1_uniform": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": True,
        "projection_normalize": True,
    },
    "G1": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "projection_normalize": True,
    },
    "G2": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "residual_alpha": 0.5,
    },
    "G1_G2": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "projection_normalize": True,
        "residual_alpha": 0.5,
    },
    "G3": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": True,
    },
    "G4": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "residual_alpha": 0.5,
        "uniform_init": True,
        "freeze_projections": True,
    },
    "G5": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": False,
    },
    "G6": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": True,
        "local_neighbor_k": 10,
        "local_neighbor_temperature": 1.0,
    },
    "G7": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": True,
        "local_neighbor_k": 10,
        "local_neighbor_temperature": 1.0,
        "combine_global_correlation": True,
    },
    "G8": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": True,
        "local_neighbor_k": 10,
        "local_neighbor_temperature": 1.0,
        "combine_global_correlation": True,
        "global_attention": True,
    },
    "G9": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": True,
        "local_neighbor_k": 10,
        "local_neighbor_temperature": 1.0,
        "combine_global_correlation": True,
        "attention_kl_weight": 1.0,
    },
    "G10": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": True,
        "local_neighbor_k": 10,
        "local_neighbor_temperature": 1.0,
        "combine_global_correlation": True,
        "center_logits_per_view": True,
    },
    "G11": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": True,
        "local_neighbor_k": 10,
        "local_neighbor_temperature": 1.0,
        "combine_global_correlation": True,
        "attention_kl_weight": 1.0,
        "support_gated_attention": True,
    },
    "G12": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": True,
        "local_neighbor_k": 10,
        "local_neighbor_temperature": 1.0,
        "combine_global_correlation": True,
        "attention_kl_weight": 1.0,
        "kl_anchor_support_only": True,
    },
    "G13": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": False,
        "uniform_init": True,
        "freeze_projections": True,
        "local_neighbor_k": 10,
        "local_neighbor_temperature": 1.0,
        "combine_global_correlation": True,
        "attention_kl_weight": 1.0,
        "kl_anchor_non_support_only": True,
    },
    "G_direct_uniform": {
        **_CONTINUOUS_COMMON,
        "uniform_attention": True,
        "direct_uniform": True,
        "structural_training": False,
    },
}
CACHE_KEY_BY_VIEW = {
    "P4": "view_p4",
    "K1,3": "view_k13",
    "C4": "view_c4",
    "full_graph": "view_full",
}


def continuous_spec_view_config(spec: str) -> dict:
    canonical = SUPPORTED_SPECS.get(str(spec), str(spec))
    if canonical not in CONTINUOUS_SPEC_VIEWS:
        raise ValueError(
            f"Stage5: spec {spec!r} is not a continuous supervision spec; "
            f"continuous={sorted(CONTINUOUS_SPEC_VIEWS)}"
        )
    config = CONTINUOUS_SPEC_VIEWS[canonical]
    return {
        "view_names": tuple(config["view_names"]),
        "uniform_attention": bool(config["uniform_attention"]),
        "projection_normalize": bool(
            config.get("projection_normalize", False)
        ),
        "residual_alpha": config.get("residual_alpha"),
        "uniform_init": bool(config.get("uniform_init", False)),
        "freeze_projections": bool(config.get("freeze_projections", False)),
        "local_neighbor_k": config.get("local_neighbor_k"),
        "local_neighbor_temperature": float(
            config.get("local_neighbor_temperature", 1.0)
        ),
        "combine_global_correlation": bool(
            config.get("combine_global_correlation", False)
        ),
        "global_attention": bool(config.get("global_attention", False)),
        "attention_kl_weight": float(
            config.get("attention_kl_weight", 0.0)
        ),
        "center_logits_per_view": bool(
            config.get("center_logits_per_view", False)
        ),
        "support_gated_attention": bool(
            config.get("support_gated_attention", False)
        ),
        "kl_anchor_support_only": bool(
            config.get("kl_anchor_support_only", False)
        ),
        "kl_anchor_non_support_only": bool(
            config.get("kl_anchor_non_support_only", False)
        ),
        "direct_uniform": bool(config.get("direct_uniform", False)),
        "structural_training": bool(
            config.get("structural_training", True)
        ),
    }


def _geometry_for_spec(canonical_spec: str) -> str:
    if canonical_spec in ("E", "F"):
        return RELATION_GEOMETRY
    if canonical_spec in CONTINUOUS_SPEC_VIEWS:
        return CONTINUOUS_GEOMETRY
    return "euclidean"


def _has_relation_supervision(canonical_spec: str) -> bool:
    if canonical_spec == "G_direct_uniform":
        return False
    return canonical_spec in ("E", "F") or canonical_spec in CONTINUOUS_SPEC_VIEWS

RELATION_POOLS_REL = Path(
    "results/research/rq2_multigranularity_geometry/relation_supervision_pools.npz"
)
RELATION_METADATA_REL = Path(
    "results/research/rq2_multigranularity_geometry/"
    "relation_supervision_pools_metadata.json"
)
RELATION_MANIFEST_REL = Path(
    "results/research/rq2_multigranularity_geometry/manifest.json"
)
RELATION_POOLS_SHA256 = (
    "412744d477d577b8a18c12d28111220e1957e7790553ea03112ea1a1df209e40"
)
RELATION_METADATA_SHA256 = (
    "4bdb711a2a16fe7a7817b58a9d7d3594dd933c116d1ba6802142b158cad8d167"
)
RELATION_SUPPORT_MIN = 10
RELATION_THRESHOLDS = (0.83, 0.828, 0.825, 0.82, 0.81, 0.80)
RELATION_POOL_SIZE = 32768
RELATION_PAIR_SAMPLES = 512
RELATION_RNG_SEED = 42
RELATION_GRAD_CLIP_NORM = 1.0
RELATION_LOSS_WEIGHT = 1.0
RELATION_GEOMETRY = "euclidean"

CONTINUOUS_SUPERVISION_REL = Path(
    "results/research/motifgraphsid/continuous_relation_supervision"
    "/relation_continuous_similarity.npz"
)
CONTINUOUS_METADATA_REL = Path(
    "results/research/motifgraphsid/continuous_relation_supervision"
    "/metadata.json"
)
CONTINUOUS_MANIFEST_REL = Path(
    "results/research/motifgraphsid/continuous_relation_supervision"
    "/manifest.json"
)
CONTINUOUS_FILE_SHA256 = (
    "13bf2cb4cfdf458913ab42b210ecdefea89f37cf86d9d1b1477bfdb6b551dfc2"
)
CONTINUOUS_SIMILARITY_SHA256 = (
    "e40487da4ad9e32f1d44680821650d19f8dd228c41ade27ef45fcf59f0a995fd"
)
CONTINUOUS_METADATA_SHA256 = (
    "be02de99ab1fb406a27d25f6a5698167e565974a6c13b99003143ee275db5bb3"
)
CONTINUOUS_MANIFEST_SHA256 = (
    "56f83fbdc40d73b591ed3a03d1c0d3e6678a07a3cde02efd2e911b5ea5f9b313"
)
CONTINUOUS_GEOMETRY = "euclidean"
UNIFORM_REFERENCE_REL = Path(
    "results/research/motifgraphsid/stage5_targets/rq2_G_uniform/target.npz"
)


def relation_update_schedule(
    event_count: int, batch_size: int, epochs: int
) -> dict:
    if int(event_count) <= 0 or int(batch_size) <= 0 or int(epochs) <= 0:
        raise ValueError("Stage5: event_count, batch_size and epochs must be positive")
    updates_per_epoch = int(math.ceil(int(event_count) / int(batch_size)))
    return {
        "updates_per_epoch": updates_per_epoch,
        "total_updates": updates_per_epoch * int(epochs),
    }


def load_relation_supervision_pools(repo: Path) -> dict:
    repo = Path(repo)
    pools_path = repo / RELATION_POOLS_REL
    metadata_path = repo / RELATION_METADATA_REL
    manifest_path = repo / RELATION_MANIFEST_REL
    for label, path in (
        ("relation pools", pools_path),
        ("relation metadata", metadata_path),
        ("relation manifest", manifest_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Stage5: {label} missing: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(metadata, dict):
        raise RuntimeError("Stage5: relation manifest/metadata must be JSON objects")
    manifest_section = manifest.get("supervision_pools") or {}
    pools_sha = sha256_file(pools_path)
    metadata_sha = sha256_file(metadata_path)
    if pools_sha != RELATION_POOLS_SHA256:
        raise RuntimeError(
            f"Stage5: relation pools sha256 mismatch: {pools_sha} != {RELATION_POOLS_SHA256}"
        )
    if metadata_sha != RELATION_METADATA_SHA256:
        raise RuntimeError(
            "Stage5: relation metadata sha256 mismatch: "
            f"{metadata_sha} != {RELATION_METADATA_SHA256}"
        )
    if manifest_section.get("sha256") != pools_sha:
        raise RuntimeError("Stage5: relation pools sha256 disagrees with manifest")
    if manifest_section.get("metadata_sha256") != metadata_sha:
        raise RuntimeError("Stage5: relation metadata sha256 disagrees with manifest")
    expected = {
        "source_split": "train",
        "source_sha256": M.TRAIN_SHA256,
        "uses_only_training_interactions": True,
        "support_min": RELATION_SUPPORT_MIN,
        "thresholds": [float(x) for x in RELATION_THRESHOLDS],
        "pool_size": RELATION_POOL_SIZE,
        "seed": int(M.SEED),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(
                f"Stage5: relation metadata {key} mismatch: "
                f"{metadata.get(key)!r} != {value!r}"
            )
    from tools.research.rq2_multigranularity_geometry import load_supervision_pools

    item_ids, labels, thresholds, pools = load_supervision_pools(pools_path)
    item_ids = np.asarray(item_ids, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int32)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if thresholds.shape != (len(RELATION_THRESHOLDS),) or not np.allclose(
        thresholds, np.asarray(RELATION_THRESHOLDS, dtype=np.float64),
        atol=1e-12, rtol=0.0,
    ):
        raise RuntimeError("Stage5: relation pool thresholds mismatch")
    if labels.ndim != 2 or labels.shape[1] != item_ids.size:
        raise RuntimeError("Stage5: relation pool label shape mismatch")
    return {
        "item_ids": item_ids,
        "labels": labels,
        "thresholds": thresholds,
        "pools": pools,
        "pools_sha256": pools_sha,
        "metadata_sha256": metadata_sha,
        "manifest_sha256": sha256_file(manifest_path),
        "metadata": metadata,
        "manifest": manifest,
    }


def load_continuous_relation_supervision(repo: Path) -> dict:
    """Load and exact-verify the frozen continuous JS similarity artifact."""
    from tools.research.continuous_relation_supervision import (
        SCHEMA,
        load_continuous_supervision,
    )
    from tools.research.rq2_multigranularity_geometry import load_hierarchy

    repo = Path(repo)
    path = repo / CONTINUOUS_SUPERVISION_REL
    metadata_path = repo / CONTINUOUS_METADATA_REL
    manifest_path = repo / CONTINUOUS_MANIFEST_REL
    for label, item in (
        ("continuous similarity", path),
        ("continuous metadata", metadata_path),
        ("continuous manifest", manifest_path),
    ):
        if not item.is_file():
            raise FileNotFoundError(f"Stage5: {label} missing: {item}")
    file_sha = sha256_file(path)
    metadata_sha = sha256_file(metadata_path)
    manifest_sha = sha256_file(manifest_path)
    if file_sha != CONTINUOUS_FILE_SHA256:
        raise RuntimeError(
            "Stage5: continuous similarity file sha256 mismatch: "
            f"{file_sha} != {CONTINUOUS_FILE_SHA256}"
        )
    if metadata_sha != CONTINUOUS_METADATA_SHA256:
        raise RuntimeError(
            "Stage5: continuous metadata sha256 mismatch: "
            f"{metadata_sha} != {CONTINUOUS_METADATA_SHA256}"
        )
    if manifest_sha != CONTINUOUS_MANIFEST_SHA256:
        raise RuntimeError(
            "Stage5: continuous manifest sha256 mismatch: "
            f"{manifest_sha} != {CONTINUOUS_MANIFEST_SHA256}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or not isinstance(manifest, dict):
        raise RuntimeError("Stage5: continuous metadata/manifest must be objects")
    if metadata.get("schema") != SCHEMA:
        raise RuntimeError("Stage5: continuous metadata schema mismatch")
    if metadata.get("source_split") != "train":
        raise RuntimeError("Stage5: continuous supervision must use train only")
    if metadata.get("source_sha256") != M.TRAIN_SHA256:
        raise RuntimeError("Stage5: continuous supervision train hash mismatch")
    if int(metadata.get("support_min", -1)) != int(RELATION_SUPPORT_MIN):
        raise RuntimeError("Stage5: continuous supervision support_min mismatch")
    manifest_files = manifest.get("files") or {}
    if (manifest_files.get("relation_continuous_similarity.npz") or {}).get(
        "sha256"
    ) != file_sha:
        raise RuntimeError("Stage5: continuous manifest file hash mismatch")
    if (manifest_files.get("metadata.json") or {}).get("sha256") != metadata_sha:
        raise RuntimeError("Stage5: continuous manifest metadata hash mismatch")
    item_ids, similarity = load_continuous_supervision(path)
    array_fp = array_fingerprint(similarity)
    if array_fp != metadata.get("similarity_array"):
        raise RuntimeError("Stage5: continuous similarity array fingerprint mismatch")
    if array_fp["sha256"] != CONTINUOUS_SIMILARITY_SHA256:
        raise RuntimeError("Stage5: continuous similarity array sha256 mismatch")
    if array_fingerprint(item_ids) != metadata.get("item_ids_array"):
        raise RuntimeError("Stage5: continuous item_ids fingerprint mismatch")
    if similarity.shape != (item_ids.size, item_ids.size):
        raise RuntimeError("Stage5: continuous similarity shape mismatch")
    if not np.allclose(similarity, similarity.T, atol=1e-6, rtol=0.0):
        raise RuntimeError("Stage5: continuous similarity not symmetric")
    if float(similarity.min()) < 0.0 or float(similarity.max()) > 1.0:
        raise RuntimeError("Stage5: continuous similarity outside [0,1]")
    if not np.allclose(np.diag(similarity), 1.0, atol=1e-6, rtol=0.0):
        raise RuntimeError("Stage5: continuous similarity diagonal must be one")
    hierarchy = load_hierarchy(
        repo / "results/research/rq2_multigranularity_geometry"
        / "relation_train_hierarchy.npz"
    )
    if not np.array_equal(item_ids, hierarchy["item_ids"]):
        raise RuntimeError(
            "Stage5: continuous support items disagree with train hierarchy"
        )
    return {
        "item_ids": item_ids,
        "similarity": similarity,
        "hierarchy_item_ids": np.asarray(hierarchy["item_ids"], dtype=np.int64),
        "metadata": metadata,
        "manifest": manifest,
        "file_sha256": file_sha,
        "similarity_sha256": array_fp["sha256"],
        "metadata_sha256": metadata_sha,
        "manifest_sha256": manifest_sha,
    }


class Stage5ViewFusion(M.ViewFusion):
    """ViewFusion with optional projected-view normalization and residual weights."""

    def __init__(
        self,
        *,
        num_views: int = len(M.MOTIF_NAMES),
        view_dim: int = VIEW_DIM,
        fusion_dim: int = int(M.FUSION_DIM),
        projection_normalize: bool = False,
        residual_alpha: float | None = None,
        center_logits_per_view: bool = False,
        support_rows: torch.Tensor | None = None,
    ) -> None:
        if residual_alpha is not None:
            alpha = float(residual_alpha)
            if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
                raise ValueError(
                    f"Stage5: residual_alpha must be in [0,1], got {residual_alpha!r}"
                )
        else:
            alpha = None
        super().__init__(
            num_views=int(num_views),
            view_dim=int(view_dim),
            fusion_dim=int(fusion_dim),
        )
        self.projection_normalize = bool(projection_normalize)
        self.residual_alpha = alpha
        self.center_logits_per_view = bool(center_logits_per_view)
        self.support_rows = (
            None
            if support_rows is None
            else support_rows.detach().clone().to(dtype=torch.bool)
        )

    def decompose(self, views, valid) -> dict:
        if len(views) != self.num_views or len(valid) != self.num_views:
            raise ValueError("view count mismatch")
        masks = [item.to(dtype=torch.bool) for item in valid]
        normalized_inputs = []
        projected_raws = []
        projected_list = []
        for projection, view, item_mask in zip(
            self.projections, views, masks
        ):
            if bool(M.VIEW_NORMALIZE):
                norm = view.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                normalized = torch.where(
                    item_mask.unsqueeze(-1),
                    view / norm,
                    torch.zeros_like(view),
                )
            else:
                normalized = view
            normalized_inputs.append(normalized)
            raw = projection(normalized)
            projected_raws.append(raw)
            if self.projection_normalize:
                raw_norm = raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                projected = torch.where(
                    item_mask.unsqueeze(-1),
                    raw / raw_norm,
                    torch.zeros_like(raw),
                )
            else:
                projected = raw
            projected_list.append(projected)
        scores = torch.stack(
            [
                scorer(hidden).squeeze(-1)
                for scorer, hidden in zip(self.scorers, projected_list)
            ],
            dim=1,
        )
        mask = torch.stack(masks, dim=1)
        if self.center_logits_per_view:
            mask_float = mask.to(scores.dtype)
            counts = mask_float.sum(dim=0, keepdim=True).clamp_min(1.0)
            means = (scores * mask_float).sum(dim=0, keepdim=True) / counts
            scores = (scores - means) * mask_float
        masked_scores = scores.masked_fill(~mask, float(M.NO_VIEW_LOGIT))
        attention = torch.softmax(masked_scores, dim=1) * mask.to(scores.dtype)
        denominator = attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        has_any = mask.any(dim=1)
        attention = torch.where(
            has_any.unsqueeze(-1),
            attention / denominator,
            torch.zeros_like(attention),
        )
        if self.support_rows is not None:
            rows = self.support_rows.to(device=attention.device, dtype=torch.bool)
            if rows.numel() < attention.shape[0]:
                raise ValueError("support_rows length is smaller than item count")
            rows = rows[: attention.shape[0]]
            mask_float = mask.to(attention.dtype)
            count = mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)
            uniform_attention = (mask_float / count) * has_any.unsqueeze(-1).to(attention.dtype)
            attention = torch.where(
                rows.unsqueeze(-1), attention, uniform_attention
            )
        if self.residual_alpha is not None:
            mask_float = mask.to(attention.dtype)
            count = mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)
            uniform = mask_float / count
            weights = (
                (1.0 - float(self.residual_alpha)) * uniform
                + float(self.residual_alpha) * attention
            )
            weights = weights * mask_float
            weights = torch.where(
                has_any.unsqueeze(-1),
                weights,
                torch.zeros_like(weights),
            )
        else:
            weights = attention
        weighted = [
            weights[:, index:index + 1] * projected
            for index, projected in enumerate(projected_list)
        ]
        pre_fused = torch.stack(weighted, dim=1).sum(dim=1)
        fused = pre_fused
        if bool(M.FUSE_NORMALIZE):
            norm = fused.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            fused = torch.where(
                has_any.unsqueeze(-1),
                fused / norm,
                torch.zeros_like(fused),
            )
        return {
            "normalized_inputs": normalized_inputs,
            "projected_raw": projected_raws,
            "projected": projected_list,
            "weighted": weighted,
            "pre_fused": pre_fused,
            "fused": fused,
            "attention": attention,
            "weights": weights,
            "logits": scores,
            "masks": mask,
            "has_any": has_any,
        }

    def forward(self, views, valid):
        details = self.decompose(views, valid)
        return details["fused"], details["has_any"]


class GlobalViewFusion(M.ViewFusion):
    """Masked fusion with one shared view-logit vector for every item."""

    def __init__(
        self,
        *,
        num_views: int = len(M.MOTIF_NAMES),
        view_dim: int = VIEW_DIM,
        fusion_dim: int = int(M.FUSION_DIM),
    ) -> None:
        super().__init__(
            num_views=num_views, view_dim=view_dim, fusion_dim=fusion_dim
        )
        self.global_logits = nn.Parameter(torch.zeros(self.num_views))

    def decompose(self, views, valid):
        if len(views) != self.num_views or len(valid) != self.num_views:
            raise ValueError("view count mismatch")
        masks = [item.to(dtype=torch.bool) for item in valid]
        normalized_inputs = []
        projected_raws = []
        projected_list = []
        for projection, view, item_mask in zip(
            self.projections, views, masks
        ):
            normalized = view
            if bool(M.VIEW_NORMALIZE):
                norm = view.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                normalized = torch.where(
                    item_mask.unsqueeze(-1), view / norm, torch.zeros_like(view)
                )
            normalized_inputs.append(normalized)
            projected = projection(normalized)
            projected_raws.append(projected)
            projected_list.append(projected)
        mask = torch.stack(masks, dim=1)
        n_items = int(projected_list[0].shape[0])
        scores = self.global_logits.unsqueeze(0).expand(n_items, -1)
        masked_scores = scores.masked_fill(~mask, float(M.NO_VIEW_LOGIT))
        attention = torch.softmax(masked_scores, dim=1) * mask.to(scores.dtype)
        denominator = attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        has_any = mask.any(dim=1)
        attention = torch.where(
            has_any.unsqueeze(-1),
            attention / denominator,
            torch.zeros_like(attention),
        )
        weights = attention
        weighted = [
            weights[:, index:index + 1] * projected
            for index, projected in enumerate(projected_list)
        ]
        pre_fused = torch.stack(weighted, dim=1).sum(dim=1)
        fused = pre_fused
        if bool(M.FUSE_NORMALIZE):
            norm = fused.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            fused = torch.where(
                has_any.unsqueeze(-1),
                fused / norm,
                torch.zeros_like(fused),
            )
        return {
            "normalized_inputs": normalized_inputs,
            "projected_raw": projected_raws,
            "projected": projected_list,
            "weighted": weighted,
            "pre_fused": pre_fused,
            "fused": fused,
            "attention": attention,
            "weights": weights,
            "logits": scores,
            "masks": mask,
            "has_any": has_any,
        }

    def forward(self, views, valid):
        details = self.decompose(views, valid)
        return details["fused"], details["has_any"]


def freeze_attention_scorers(fusion) -> None:
    """Freeze all attention scorers at zero (uniform masked fusion)."""
    for scorer in fusion.scorers:
        nn.init.zeros_(scorer.weight)
        nn.init.zeros_(scorer.bias)
        for parameter in scorer.parameters():
            parameter.requires_grad_(False)


def _fusion_decomposition(fusion, views_t, valid_t) -> dict:
    if hasattr(fusion, "decompose"):
        return fusion.decompose(views_t, valid_t)
    masks = [item.to(dtype=torch.bool) for item in valid_t]
    normalized_inputs = []
    projected_raws = []
    projected_list = []
    for projection, view, item_mask in zip(
        fusion.projections, views_t, masks
    ):
        if bool(M.VIEW_NORMALIZE):
            norm = view.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            normalized = torch.where(
                item_mask.unsqueeze(-1),
                view / norm,
                torch.zeros_like(view),
            )
        else:
            normalized = view
        normalized_inputs.append(normalized)
        projected = projection(normalized)
        projected_raws.append(projected)
        projected_list.append(projected)
    scores = torch.stack(
        [
            scorer(hidden).squeeze(-1)
            for scorer, hidden in zip(fusion.scorers, projected_list)
        ],
        dim=1,
    )
    mask = torch.stack(masks, dim=1)
    masked_scores = scores.masked_fill(~mask, float(M.NO_VIEW_LOGIT))
    attention = torch.softmax(masked_scores, dim=1) * mask.to(scores.dtype)
    denominator = attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
    has_any = mask.any(dim=1)
    attention = torch.where(
        has_any.unsqueeze(-1),
        attention / denominator,
        torch.zeros_like(attention),
    )
    weighted = [
        attention[:, index:index + 1] * projected
        for index, projected in enumerate(projected_list)
    ]
    pre_fused = torch.stack(weighted, dim=1).sum(dim=1)
    fused = pre_fused
    if bool(M.FUSE_NORMALIZE):
        norm = fused.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        fused = torch.where(
            has_any.unsqueeze(-1),
            fused / norm,
            torch.zeros_like(fused),
        )
    return {
        "normalized_inputs": normalized_inputs,
        "projected_raw": projected_raws,
        "projected": projected_list,
        "weighted": weighted,
        "pre_fused": pre_fused,
        "fused": fused,
        "attention": attention,
        "weights": attention,
        "masks": mask,
        "has_any": has_any,
    }


def continuous_similarity_statistics(
    similarity: np.ndarray,
) -> tuple[float, float]:
    """Off-diagonal mean and variance of one continuous similarity matrix."""
    arr = np.asarray(similarity, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError("similarity must be a square 2-D matrix with n>=2")
    if not np.allclose(arr, arr.T, atol=1e-6, rtol=0.0):
        raise ValueError("similarity must be symmetric")
    n = int(arr.shape[0])
    diag = np.diag(arr)
    count = float(n * (n - 1))
    mean = float((arr.sum() - diag.sum()) / count)
    second = float(
        ((arr * arr).sum() - (diag * diag).sum()) / count
    )
    variance = max(second - mean * mean, 0.0)
    return mean, variance


def continuous_similarity_correlation_loss(
    coords_ref: torch.Tensor,
    target_similarity: torch.Tensor,
    target_mean: float,
    target_variance: float,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """1 - Pearson correlation between off-diagonal cosines and target s_ij."""
    if coords_ref.ndim != 2:
        raise ValueError("reference coordinates must be 2-D")
    n = int(coords_ref.shape[0])
    if target_similarity.ndim != 2 or target_similarity.shape != (n, n):
        raise ValueError("target similarity shape must match coordinates")
    if n < 2:
        raise ValueError("correlation loss requires at least two items")
    cosine = coords_ref @ coords_ref.transpose(0, 1)
    diag_c = torch.diagonal(cosine)
    diag_s = torch.diagonal(target_similarity)
    count = float(n * (n - 1))
    mean_c = (cosine.sum() - diag_c.sum()) / count
    second_c = (
        (cosine * cosine).sum() - (diag_c * diag_c).sum()
    ) / count
    cross = (
        (cosine * target_similarity).sum() - (diag_c * diag_s).sum()
    ) / count
    var_c = torch.clamp(second_c - mean_c * mean_c, min=0.0)
    mean_s = torch.as_tensor(
        float(target_mean), dtype=cosine.dtype, device=cosine.device
    )
    var_s = torch.as_tensor(
        float(target_variance), dtype=cosine.dtype, device=cosine.device
    )
    covariance = cross - mean_c * mean_s
    correlation = covariance / torch.sqrt(var_c * var_s + float(eps))
    return 1.0 - correlation


def local_topk_neighbor_mask(similarity: np.ndarray, k: int) -> np.ndarray:
    arr = np.asarray(similarity, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError("local neighbor similarity must be square with n>=2")
    n = int(arr.shape[0])
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("local neighbor k must be an integer")
    k = int(k)
    if k < 1 or k >= n:
        raise ValueError("local neighbor k must satisfy 1 <= k < n")
    mask = np.zeros((n, n), dtype=bool)
    for row in range(n):
        values = arr[row].copy()
        values[row] = -np.inf
        order = np.argsort(-values, kind="stable")[:k]
        if row in order:
            raise ValueError("local neighbor mask must exclude self")
        mask[row, order] = True
    return mask


def local_neighbor_contrastive_loss(
    coords_ref: torch.Tensor,
    positive_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Listwise top-k neighbor contrastive loss over unit-cosine logits."""
    if coords_ref.ndim != 2:
        raise ValueError("local neighbor coordinates must be 2-D")
    n = int(coords_ref.shape[0])
    if positive_mask.ndim != 2 or tuple(positive_mask.shape) != (n, n):
        raise ValueError("local neighbor mask shape must match coordinates")
    if not np.isfinite(temperature) or float(temperature) <= 0.0:
        raise ValueError("local neighbor temperature must be positive")
    mask = positive_mask.to(device=coords_ref.device, dtype=torch.bool)
    diag = torch.eye(n, dtype=torch.bool, device=coords_ref.device)
    if bool((mask & diag).any()):
        raise ValueError("local neighbor mask must exclude diagonal")
    if not bool(mask.any(dim=1).all()):
        raise ValueError("local neighbor mask needs at least one positive per row")
    unit = torch.nn.functional.normalize(coords_ref, p=2, dim=1, eps=float(eps))
    logits = (unit @ unit.transpose(0, 1)) / float(temperature)
    negative_fill = -1.0e9
    log_den = torch.logsumexp(logits.masked_fill(diag, negative_fill), dim=1)
    log_num = torch.logsumexp(
        logits.masked_fill(~mask, negative_fill), dim=1
    )
    return (log_den - log_num).mean()


def attention_uniform_kl_penalty(
    fusion, views, valid, row_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean KL(uniform_available || attention) over active valid rows."""
    details = fusion.decompose(views, valid)
    attention = details["attention"]
    mask = details["masks"]
    mask_float = mask.to(attention.dtype)
    has_any = details["has_any"]
    count = mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)
    uniform = mask_float / count
    log_uniform = torch.where(
        mask,
        torch.log(uniform.clamp_min(1e-12)),
        torch.zeros_like(uniform),
    )
    log_attention = torch.where(
        mask,
        torch.log(attention.clamp_min(1e-12)),
        torch.zeros_like(attention),
    )
    row_kl = (uniform * (log_uniform - log_attention)).sum(dim=1)
    active = has_any
    if row_mask is not None:
        rows = row_mask.to(device=attention.device, dtype=torch.bool)
        if rows.numel() < attention.shape[0]:
            raise ValueError("KL row_mask length is smaller than item count")
        active = has_any & rows[: attention.shape[0]]
    row_kl = torch.where(active, row_kl, torch.zeros_like(row_kl))
    denominator = active.to(attention.dtype).sum().clamp_min(1.0)
    return row_kl.sum() / denominator


def continuous_combined_relation_loss(
    coords_ref: torch.Tensor,
    target_similarity: torch.Tensor,
    target_mean: float,
    target_variance: float,
    positive_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Global Pearson loss plus log(N-1)-normalized local neighbor contrastive loss."""
    n = int(coords_ref.shape[0])
    if n < 3:
        raise ValueError("combined relation loss requires at least three items")
    global_loss = continuous_similarity_correlation_loss(
        coords_ref,
        target_similarity,
        target_mean,
        target_variance,
        eps=eps,
    )
    local_loss = local_neighbor_contrastive_loss(
        coords_ref,
        positive_mask,
        temperature=temperature,
    )
    return global_loss + local_loss / float(np.log(n - 1))


def _run_continuous_fusion_updates(
    fusion,
    optimizer,
    schedule,
    views_t,
    valid_t,
    relation_ids_t,
    similarity_t,
    target_mean,
    target_variance,
    *,
    local_positive_mask: torch.Tensor | None = None,
    local_neighbor_temperature: float = 1.0,
    combine_global_correlation: bool = False,
    attention_kl_weight: float = 0.0,
    kl_anchor_rows: torch.Tensor | None = None,
    epochs: int,
    log_every: int = 0,
    log_tag: str = "continuous-relation-fusion",
):
    first_loss = None
    last_loss = None
    first_kl = None
    last_kl = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        epoch_losses = []
        epoch_kls = []
        for _step in range(schedule["updates_per_epoch"]):
            optimizer.zero_grad(set_to_none=True)
            fused_all, _ = fusion(views_t, valid_t)
            rel_coords = fused_all[relation_ids_t]
            if local_positive_mask is not None:
                if bool(combine_global_correlation):
                    loss = continuous_combined_relation_loss(
                        rel_coords,
                        similarity_t,
                        target_mean,
                        target_variance,
                        local_positive_mask,
                        temperature=float(local_neighbor_temperature),
                    )
                else:
                    loss = local_neighbor_contrastive_loss(
                        rel_coords,
                        local_positive_mask,
                        temperature=float(local_neighbor_temperature),
                    )
            else:
                loss = continuous_similarity_correlation_loss(
                    rel_coords,
                    similarity_t,
                    target_mean,
                    target_variance,
                )
            if float(attention_kl_weight) > 0.0:
                kl_penalty = attention_uniform_kl_penalty(
                    fusion, views_t, valid_t, row_mask=kl_anchor_rows
                )
                loss = loss + float(attention_kl_weight) * kl_penalty
                epoch_kls.append(
                    float(kl_penalty.detach().cpu().item())
                )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(
                    f"Stage5: non-finite continuous relation loss at epoch {epoch}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in fusion.parameters() if p.requires_grad],
                RELATION_GRAD_CLIP_NORM,
            )
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))
        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        mean_kl = float(np.mean(epoch_kls)) if epoch_kls else None
        if first_loss is None:
            first_loss = mean_loss
            first_kl = mean_kl
        last_loss = mean_loss
        last_kl = mean_kl
        if log_every and (
            epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)
        ):
            print(
                f"[{log_tag}] epoch={epoch} loss={mean_loss:.6f}",
                flush=True,
            )
    return first_loss, last_loss, first_kl, last_kl


def train_continuous_relation_fusion(
    views,
    valid,
    relation_item_ids: np.ndarray,
    similarity: np.ndarray,
    *,
    view_names: tuple[str, ...] | None = None,
    uniform_attention: bool = False,
    projection_normalize: bool = False,
    residual_alpha: float | None = None,
    uniform_init: bool = False,
    freeze_projections: bool = False,
    uniform_reference_coords: np.ndarray | None = None,
    uniform_reference_valid: np.ndarray | None = None,
    uniform_reference_path: str | None = None,
    uniform_reference_sha256: str | None = None,
    local_neighbor_k: int | None = None,
    local_neighbor_temperature: float = 1.0,
    combine_global_correlation: bool = False,
    global_attention: bool = False,
    attention_kl_weight: float = 0.0,
    center_logits_per_view: bool = False,
    support_gated_attention: bool = False,
    kl_anchor_support_only: bool = False,
    kl_anchor_non_support_only: bool = False,
    epochs: int,
    batch_size: int,
    event_count: int,
    lr: float,
    weight_decay: float,
    seed: int,
    relation_seed: int,
    device: str | torch.device = "cpu",
    log_every: int = 0,
) -> dict:
    seed = int(seed)
    device_obj = torch.device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device_obj.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    views_t = [
        torch.as_tensor(np.asarray(view, dtype=np.float32), device=device_obj)
        for view in views
    ]
    valid_t = [
        torch.as_tensor(np.asarray(mask, dtype=bool), device=device_obj)
        for mask in valid
    ]
    relation_ids = np.asarray(relation_item_ids, dtype=np.int64)
    sim = np.asarray(similarity, dtype=np.float32)
    item_count = int(views_t[0].shape[0])
    if relation_ids.ndim != 1 or relation_ids.size < 2:
        raise ValueError("Stage5: continuous item_ids must be non-empty 1-D")
    if relation_ids.min() < 0 or relation_ids.max() >= item_count:
        raise ValueError("Stage5: continuous item id outside item range")
    if sim.shape != (relation_ids.size, relation_ids.size):
        raise ValueError("Stage5: continuous similarity shape mismatch")
    if sim.ndim != 2 or not np.allclose(sim, sim.T, atol=1e-6, rtol=0.0):
        raise ValueError("Stage5: continuous similarity must be symmetric 2-D")
    if float(sim.min()) < 0.0 or float(sim.max()) > 1.0:
        raise ValueError("Stage5: continuous similarity outside [0,1]")
    if not np.allclose(np.diag(sim), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("Stage5: continuous similarity diagonal must be one")
    relation_ids_t = torch.as_tensor(
        relation_ids, dtype=torch.long, device=device_obj
    )
    similarity_t = torch.as_tensor(sim, dtype=torch.float32, device=device_obj)
    target_mean, target_variance = continuous_similarity_statistics(sim)
    if not np.isfinite(local_neighbor_temperature) or float(local_neighbor_temperature) <= 0.0:
        raise ValueError("Stage5: local_neighbor_temperature must be positive")
    if not np.isfinite(float(attention_kl_weight)) or float(attention_kl_weight) < 0.0:
        raise ValueError("Stage5: attention_kl_weight must be finite and non-negative")
    if bool(combine_global_correlation) and local_neighbor_k is None:
        raise ValueError("Stage5: combine_global_correlation requires local_neighbor_k")
    if bool(global_attention):
        if not bool(uniform_init) or not bool(freeze_projections):
            raise ValueError(
                "Stage5: global_attention requires uniform_init and freeze_projections"
            )
        if bool(projection_normalize) or residual_alpha is not None:
            raise ValueError(
                "Stage5: global_attention requires unnormalized plain projections"
            )
    if bool(center_logits_per_view):
        if not bool(uniform_init) or not bool(freeze_projections):
            raise ValueError(
                "Stage5: center_logits_per_view requires uniform_init and freeze_projections"
            )
        if bool(global_attention):
            raise ValueError(
                "Stage5: center_logits_per_view is incompatible with global_attention"
            )
    if bool(support_gated_attention):
        if not bool(uniform_init) or not bool(freeze_projections):
            raise ValueError(
                "Stage5: support_gated_attention requires uniform_init and freeze_projections"
            )
        if bool(global_attention):
            raise ValueError(
                "Stage5: support_gated_attention is incompatible with global_attention"
            )
    if bool(kl_anchor_support_only) and bool(kl_anchor_non_support_only):
        raise ValueError(
            "Stage5: kl_anchor_support_only and kl_anchor_non_support_only are mutually exclusive"
        )
    if (
        bool(kl_anchor_support_only) or bool(kl_anchor_non_support_only)
    ) and float(attention_kl_weight) <= 0.0:
        raise ValueError(
            "Stage5: kl_anchor_* flags require attention_kl_weight > 0"
        )
    local_positive_mask_np = None
    local_positive_mask_t = None
    if local_neighbor_k is not None:
        local_positive_mask_np = local_topk_neighbor_mask(sim, int(local_neighbor_k))
        local_positive_mask_t = torch.as_tensor(
            local_positive_mask_np, dtype=torch.bool, device=device_obj
        )
    names = (
        tuple(view_names)
        if view_names is not None
        else (
            tuple(M.MOTIF_NAMES)
            if len(views) == len(M.MOTIF_NAMES)
            else tuple(f"view_{i}" for i in range(len(views)))
        )
    )
    if len(names) != len(views):
        raise ValueError("Stage5: view_names length must match views")
    if bool(freeze_projections) and not bool(uniform_init):
        raise ValueError("Stage5: freeze_projections requires uniform_init")
    if bool(uniform_init):
        if bool(uniform_attention) or bool(projection_normalize):
            raise ValueError("Stage5: uniform_init requires unnormalized projections")
        if uniform_reference_coords is None or uniform_reference_valid is None:
            raise ValueError("Stage5: uniform_init requires uniform_reference_coords and uniform_reference_valid")
    if not bool(uniform_init) and (
        bool(projection_normalize) or residual_alpha is not None
    ):
        fusion = Stage5ViewFusion(
            num_views=len(views),
            projection_normalize=bool(projection_normalize),
            residual_alpha=residual_alpha,
        ).to(device_obj)
    else:
        fusion = M.ViewFusion(num_views=len(views)).to(device_obj)
    schedule = relation_update_schedule(event_count, batch_size, epochs)
    support_rows = None
    if (
        bool(support_gated_attention)
        or bool(kl_anchor_support_only)
        or bool(kl_anchor_non_support_only)
    ):
        support_rows = torch.zeros(
            item_count, dtype=torch.bool, device=device_obj
        )
        support_rows[relation_ids_t] = True
    kl_anchor_rows = None
    if bool(kl_anchor_support_only):
        kl_anchor_rows = support_rows
    elif bool(kl_anchor_non_support_only):
        kl_anchor_rows = ~support_rows
    uniform_metadata = {
        "uniform_init": bool(uniform_init),
        "freeze_projections": bool(freeze_projections),
        "uniform_reference_target_path": uniform_reference_path,
        "uniform_reference_target_sha256": uniform_reference_sha256,
    }
    if bool(uniform_init):
        # Phase 1: deterministically recover the trained G_uniform projections.
        # This is a bitwise replay of the frozen uniform model, not a new control result.
        freeze_attention_scorers(fusion)
        optimizer = torch.optim.AdamW(
            [p for p in fusion.parameters() if p.requires_grad],
            lr=float(lr),
            weight_decay=float(weight_decay),
        )
        _phase1_first, phase1_last, _phase1_kl_first, _phase1_kl_last = (
            _run_continuous_fusion_updates(
                fusion, optimizer, schedule, views_t, valid_t, relation_ids_t,
                similarity_t, target_mean, target_variance, epochs=epochs,
                log_every=0, log_tag="uniform-replay",
            )
        )
        uniform_metadata["uniform_reference_final_loss"] = float(phase1_last)
        fusion.eval()
        with torch.no_grad():
            fused_u, item_valid_u = fusion(views_t, valid_t)
            coords_u = fused_u.detach().cpu().numpy().astype(np.float32)
            valid_u = item_valid_u.detach().cpu().numpy().astype(bool)
            coords_u[~valid_u] = 0.0
        ref_coords = np.asarray(uniform_reference_coords, dtype=np.float32)
        ref_valid = np.asarray(uniform_reference_valid, dtype=bool)
        if ref_coords.shape != coords_u.shape or ref_valid.shape != valid_u.shape:
            raise RuntimeError(
                f"Stage5: uniform reference shape mismatch: "
                f"got coords {coords_u.shape} valid {valid_u.shape}, "
                f"expected coords {ref_coords.shape} valid {ref_valid.shape}"
            )
        uniform_reference_max_abs_diff = float(
            np.max(np.abs(coords_u.astype(np.float64) - ref_coords.astype(np.float64)))
        )
        uniform_reference_exact_equal = bool(
            np.array_equal(coords_u.view(np.uint32), ref_coords.view(np.uint32))
            and np.array_equal(valid_u, ref_valid)
        )
        uniform_metadata.update({
            "uniform_reference_exact_equal": uniform_reference_exact_equal,
            "uniform_reference_coords_max_abs_diff": uniform_reference_max_abs_diff,
        })
        if not uniform_reference_exact_equal:
            raise RuntimeError(
                "Stage5: uniform reference structure mismatch "
                f"(max_abs_diff={uniform_reference_max_abs_diff:.3e})"
            )
        if bool(global_attention):
            adaptive_fusion = GlobalViewFusion(
                num_views=len(views)
            ).to(device_obj)
            load_result = adaptive_fusion.load_state_dict(
                fusion.state_dict(), strict=False
            )
            if load_result.unexpected_keys or any(
                key != "global_logits" for key in load_result.missing_keys
            ):
                raise RuntimeError(
                    "Stage5: unexpected GlobalViewFusion state transfer "
                    f"missing={load_result.missing_keys} "
                    f"unexpected={load_result.unexpected_keys}"
                )
            fusion = adaptive_fusion
        elif (
            residual_alpha is not None
            or float(attention_kl_weight) > 0.0
            or bool(center_logits_per_view)
            or bool(support_gated_attention)
        ):
            adaptive_fusion = Stage5ViewFusion(
                num_views=len(views),
                projection_normalize=bool(projection_normalize),
                residual_alpha=residual_alpha,
                center_logits_per_view=bool(center_logits_per_view),
                support_rows=(
                    support_rows if bool(support_gated_attention) else None
                ),
            ).to(device_obj)
            adaptive_fusion.load_state_dict(fusion.state_dict())
            fusion = adaptive_fusion
        # Initial adaptive forward with zero attention scorers must be identical.
        fusion.eval()
        with torch.no_grad():
            fused_init, item_valid_init = fusion(views_t, valid_t)
            coords_init = fused_init.detach().cpu().numpy().astype(np.float32)
            valid_init = item_valid_init.detach().cpu().numpy().astype(bool)
            coords_init[~valid_init] = 0.0
            adaptive_init_exact_equal = bool(
                np.array_equal(coords_init.view(np.uint32), coords_u.view(np.uint32))
                and np.array_equal(valid_init, valid_u)
            )
            adaptive_init_max_abs_diff = float(
                np.max(np.abs(coords_init.astype(np.float64) - coords_u.astype(np.float64)))
            )
            init_loss = continuous_similarity_correlation_loss(
                fused_init[relation_ids_t], similarity_t, target_mean, target_variance
            )
            adaptive_init_loss = float(init_loss.detach().cpu().item())
            adaptive_init_attention_kl = None
            if float(attention_kl_weight) > 0.0:
                init_kl = attention_uniform_kl_penalty(
                    fusion, views_t, valid_t
                )
                adaptive_init_attention_kl = float(
                    init_kl.detach().cpu().item()
                )
        uniform_metadata.update({
            "adaptive_init_exact_equal": adaptive_init_exact_equal,
            "adaptive_init_coords_max_abs_diff": adaptive_init_max_abs_diff,
            "adaptive_init_loss": adaptive_init_loss,
            "adaptive_init_attention_kl": adaptive_init_attention_kl,
        })
        if not adaptive_init_exact_equal:
            raise RuntimeError(
                "Stage5: adaptive init structure mismatch "
                f"(max_abs_diff={adaptive_init_max_abs_diff:.3e})"
            )
        projection_before = [p.detach().clone() for p in fusion.projections.parameters()]
        for parameter in fusion.projections.parameters():
            parameter.requires_grad_(not bool(freeze_projections))
        for scorer in fusion.scorers:
            if bool(global_attention):
                for parameter in scorer.parameters():
                    parameter.requires_grad_(False)
                continue
            with torch.no_grad():
                scorer.weight.zero_()
                scorer.bias.zero_()
            for parameter in scorer.parameters():
                parameter.requires_grad_(True)
        if bool(global_attention):
            fusion.global_logits.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            [p for p in fusion.parameters() if p.requires_grad],
            lr=float(lr),
            weight_decay=float(weight_decay),
        )
        first_loss, last_loss, first_kl, last_kl = (
            _run_continuous_fusion_updates(
                fusion, optimizer, schedule, views_t, valid_t, relation_ids_t,
                similarity_t, target_mean, target_variance,
                local_positive_mask=local_positive_mask_t,
                local_neighbor_temperature=float(local_neighbor_temperature),
                combine_global_correlation=bool(combine_global_correlation),
                attention_kl_weight=float(attention_kl_weight),
                kl_anchor_rows=kl_anchor_rows,
                epochs=epochs,
                log_every=log_every, log_tag="continuous-relation-fusion",
            )
        )
        projection_weights_unchanged = bool(all(
            torch.equal(p.detach(), before)
            for p, before in zip(fusion.projections.parameters(), projection_before)
        ))
        uniform_metadata["projection_weights_unchanged"] = projection_weights_unchanged
        if bool(freeze_projections) and not projection_weights_unchanged:
            raise RuntimeError("Stage5: frozen uniform projections changed during attention training")
    else:
        if bool(uniform_attention):
            freeze_attention_scorers(fusion)
        optimizer = torch.optim.AdamW(
            [p for p in fusion.parameters() if p.requires_grad],
            lr=float(lr),
            weight_decay=float(weight_decay),
        )
        first_loss, last_loss, first_kl, last_kl = (
            _run_continuous_fusion_updates(
                fusion, optimizer, schedule, views_t, valid_t, relation_ids_t,
                similarity_t, target_mean, target_variance,
                local_positive_mask=local_positive_mask_t,
                local_neighbor_temperature=float(local_neighbor_temperature),
                combine_global_correlation=bool(combine_global_correlation),
                attention_kl_weight=float(attention_kl_weight),
                kl_anchor_rows=kl_anchor_rows,
                epochs=epochs,
                log_every=log_every, log_tag="continuous-relation-fusion",
            )
        )
    fusion.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        coords = fused_all.detach().cpu().numpy().astype(np.float32)
        valid_mask = item_valid.detach().cpu().numpy().astype(bool)
        coords[~valid_mask] = 0.0
    attention = attention_diagnostics(
        fusion,
        views_t,
        valid_t,
        support_item_ids=relation_ids,
        view_names=names,
    )
    view_masking = view_masking_diagnostics(
        fusion,
        views_t,
        valid_t,
        relation_item_ids=relation_ids,
        similarity=sim,
        view_names=names,
    )
    global_logits_summary = None
    if bool(global_attention) and hasattr(fusion, "global_logits"):
        logits_values = (
            fusion.global_logits.detach().cpu().numpy().astype(np.float64)
        )
        global_logits_summary = {
            name: float(logits_values[index])
            for index, name in enumerate(names)
        }
    if local_positive_mask_np is not None and bool(combine_global_correlation):
        sampling_mode = "global_plus_local_topk_neighbor_contrastive"
        definition = (
            "s(i,j) = clip(1 - JS_2(P_i, P_j), 0, 1); "
            "global full-pair (1 - Pearson corr(h_i.h_j, s_ij) over all "
            "off-diagonal pairs) + normalized "
            f"(1 / log(N-1)) * train-only local top-{int(local_neighbor_k)} "
            "JSD neighbor listwise contrastive loss over unit-cosine logits; "
            "positives = deterministic row top-k target JSD neighbors; "
            "denominator = all other train-support items; temperature="
            f"{float(local_neighbor_temperature)}"
        )
    elif local_positive_mask_np is not None:
        sampling_mode = "local_topk_neighbor_contrastive"
        definition = (
            f"s(i,j) = clip(1 - JS_2(P_i, P_j), 0, 1); "
            f"train-only local top-{int(local_neighbor_k)} JSD neighbor "
            "listwise contrastive loss over unit-cosine logits; positives = "
            "deterministic row top-k target JSD neighbors; denominator = all "
            "other train-support items; temperature="
            f"{float(local_neighbor_temperature)}"
        )
    else:
        sampling_mode = "continuous_full_similarity_correlation"
        definition = (
            "s(i,j) = clip(1 - JS_2(P_i, P_j), 0, 1); "
            "1 - Pearson corr(h_i.h_j, s_ij) over all off-diagonal pairs of "
            "the 3087 train-support items"
        )
    if float(attention_kl_weight) > 0.0:
        definition = (
            definition
            + f" + {float(attention_kl_weight):g} * mean_i "
            "KL(uniform_available || softmax(attention_scores_i))"
        )
    if bool(center_logits_per_view):
        definition = (
            definition
            + " ; attention scorer logits are mean-centered per view over "
            "valid items before masked softmax"
        )
    if bool(support_gated_attention):
        definition = (
            definition
            + " ; adaptive attention applies only to relation-support items, "
            "non-support items use uniform available-view weights"
        )
    if bool(kl_anchor_support_only):
        definition = (
            definition
            + " ; KL anchor mean is normalized over relation-support valid rows"
        )
    if bool(kl_anchor_non_support_only):
        definition = (
            definition
            + " ; KL anchor mean is normalized over relation-non-support valid rows"
        )
    objective = (
        "global_plus_normalized_local_neighbor_contrastive"
        if local_positive_mask_np is not None
        and bool(combine_global_correlation)
        else (
            "local_topk_neighbor_contrastive"
            if local_positive_mask_np is not None
            else "global_pearson_correlation"
        )
    )
    if float(attention_kl_weight) > 0.0:
        objective = objective + "_plus_attention_kl"
    continuous_summary = {
        "definition": definition,
        "item_count": int(relation_ids.size),
        "sampling_mode": sampling_mode,
        "uses_all_pairs": (
            local_positive_mask_np is None or bool(combine_global_correlation)
        ),
        "local_neighbor_k": (
            None if local_neighbor_k is None else int(local_neighbor_k)
        ),
        "local_neighbor_temperature": (
            None
            if local_positive_mask_np is None
            else float(local_neighbor_temperature)
        ),
        "local_neighbor_combine_global": (
            bool(combine_global_correlation)
            if local_positive_mask_np is not None
            else False
        ),
        "offdiagonal_pairs": int(
            relation_ids.size * (relation_ids.size - 1) // 2
        ),
        "target_mean": float(target_mean),
        "target_variance": float(target_variance),
        "total_pair_terms": int(
            relation_ids.size * (relation_ids.size - 1) // 2
            * schedule["total_updates"]
        ),
        "rng_seed": None,
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "attention_kl_weight": float(attention_kl_weight),
        "attention_kl_initial": (
            float(uniform_metadata.get("adaptive_init_attention_kl"))
            if bool(uniform_init)
            and uniform_metadata.get("adaptive_init_attention_kl") is not None
            else (None if first_kl is None else float(first_kl))
        ),
        "attention_kl_final": (
            None if last_kl is None else float(last_kl)
        ),
        "center_logits_per_view": bool(center_logits_per_view),
        "support_gated_attention": bool(support_gated_attention),
        "kl_anchor_support_only": bool(kl_anchor_support_only),
        "kl_anchor_non_support_only": bool(kl_anchor_non_support_only),
        "positive_pair_fraction": float(
            (sim > 1e-6)[np.triu_indices(int(relation_ids.size), 1)].mean()
        ),
    }
    if bool(uniform_init):
        continuous_summary.update({
            "uniform_reference_final_loss": uniform_metadata.get(
                "uniform_reference_final_loss"
            ),
            "adaptive_init_loss": uniform_metadata.get("adaptive_init_loss"),
            "uniform_reference_exact_equal": uniform_metadata.get(
                "uniform_reference_exact_equal"
            ),
            "adaptive_init_exact_equal": uniform_metadata.get(
                "adaptive_init_exact_equal"
            ),
        })
    fusion_stats = {
        "events": int(event_count),
        "dropped_events": 0,
        "catalog": None,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(M.VIEW_NORMALIZE),
        "fuse_normalize": bool(M.FUSE_NORMALIZE),
        "updates_per_epoch": int(schedule["updates_per_epoch"]),
        "total_updates": int(schedule["total_updates"]),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "ranking_loss": False,
        "relation_supervision": True,
        "relation_loss_only": True,
        "relation_loss_weight": float(RELATION_LOSS_WEIGHT),
        "relation_pair_samples_per_update": None,
        "relation_pair_samples_per_class_per_level": None,
        "relation_rng_seed": None,
        "grad_clip_norm": float(RELATION_GRAD_CLIP_NORM),
        "candidate_weight_used": False,
        "candidate_weight_decay": 0.0,
        "relation_sampling_mode": sampling_mode,
        "relation_loss_objective": objective,
        "attention_kl_weight": float(attention_kl_weight),
        "attention_kl_initial": (
            float(uniform_metadata.get("adaptive_init_attention_kl"))
            if bool(uniform_init)
            and uniform_metadata.get("adaptive_init_attention_kl") is not None
            else (None if first_kl is None else float(first_kl))
        ),
        "attention_kl_final": (
            None if last_kl is None else float(last_kl)
        ),
        "center_logits_per_view": bool(center_logits_per_view),
        "support_gated_attention": bool(support_gated_attention),
        "kl_anchor_support_only": bool(kl_anchor_support_only),
        "kl_anchor_non_support_only": bool(kl_anchor_non_support_only),
        "local_neighbor_k": (
            None if local_neighbor_k is None else int(local_neighbor_k)
        ),
        "local_neighbor_temperature": (
            None
            if local_positive_mask_np is None
            else float(local_neighbor_temperature)
        ),
        "local_neighbor_combine_global": (
            bool(combine_global_correlation)
            if local_positive_mask_np is not None
            else False
        ),
        "view_names": list(names),
        "global_attention": bool(global_attention),
        "attention_scope": "global_views" if bool(global_attention) else "per_item",
        "global_logits": global_logits_summary,
        "uniform_attention": bool(uniform_attention),
        "attention_scorers_frozen": bool(uniform_attention),
        "projection_normalize": bool(projection_normalize),
        "residual_alpha": (
            None if residual_alpha is None else float(residual_alpha)
        ),
        "attention_mode": (
            (
                "uniform_init_frozen_projection_global_attention"
                if bool(global_attention)
                else "uniform_init_frozen_projection_adaptive"
            )
            if bool(uniform_init) and bool(freeze_projections)
            else (
                "uniform_init_joint_adaptive"
                if bool(uniform_init)
                else (
                    "uniform"
                    if bool(uniform_attention)
                    else (
                        "residual_adaptive"
                        if residual_alpha is not None
                        else "adaptive"
                    )
                )
            )
        ),
        "view_masking": view_masking,
        "continuous_supervision": continuous_summary,
    }
    if bool(uniform_init):
        fusion_stats.update(uniform_metadata)
        fusion_stats["uniform_init"] = True
        fusion_stats["freeze_projections"] = bool(freeze_projections)
        fusion_stats["uniform_reference_phase1_epochs"] = int(epochs)
        fusion_stats["uniform_reference_phase1_updates"] = int(
            schedule["total_updates"]
        )
    return {
        "coords": coords,
        "valid": valid_mask,
        "fusion_stats": fusion_stats,
        "attention": attention,
        "view_masking": view_masking,
        "continuous_supervision": continuous_summary,
    }


def same_anchor_pair_distance_diagnostics(
    coords: np.ndarray,
    relation_item_ids: np.ndarray,
    pools: dict,
    *,
    seed: int = RELATION_RNG_SEED,
    per_class: int = RELATION_PAIR_SAMPLES,
) -> dict:
    """Distance/order diagnostics for same-anchor relation triplets."""
    from tools.research.rq2_multigranularity_geometry import (
        sample_same_anchor_relation_pairs,
    )

    relation_ids = np.asarray(relation_item_ids, dtype=np.int64)
    ref = torch.from_numpy(
        np.asarray(coords, dtype=np.float32)[relation_ids]
    )
    sampled = sample_same_anchor_relation_pairs(
        pools, np.random.default_rng(int(seed)), per_class=int(per_class)
    )
    all_distances: dict[str, list[torch.Tensor]] = {
        "fine": [], "coarse": [], "inter": []
    }
    levels = {}
    for level in sorted(sampled):
        triplet = sampled[level]
        anchor = torch.from_numpy(
            np.asarray(triplet["anchor"], dtype=np.int64)
        )
        class_distances = {}
        for name, key in (("fine", "fine"), ("coarse", "coarse"), ("inter", "inter")):
            neighbor = torch.from_numpy(
                np.asarray(triplet[key], dtype=np.int64)
            )
            distance = torch.linalg.vector_norm(
                ref[anchor] - ref[neighbor], ord=2, dim=-1
            ).to(torch.float64)
            class_distances[name] = distance
            all_distances[name].append(distance)
        count = min(int(value.numel()) for value in class_distances.values())
        fine, coarse, inter = (
            class_distances[name][:count]
            for name in ("fine", "coarse", "inter")
        )
        levels[str(level)] = {
            "distances": {
                name: {
                    "mean": float(class_distances[name].mean()),
                    "std": float(class_distances[name].std(unbiased=False)),
                    "n": int(class_distances[name].numel()),
                }
                for name in ("fine", "coarse", "inter")
            },
            "ordering_probabilities": {
                "fine_lt_coarse": float(
                    (fine < coarse).to(torch.float64).mean()
                ),
                "coarse_lt_inter": float(
                    (coarse < inter).to(torch.float64).mean()
                ),
                "fine_lt_inter": float(
                    (fine < inter).to(torch.float64).mean()
                ),
            },
        }
    overall_distances = {}
    for name in ("fine", "coarse", "inter"):
        values = torch.cat(all_distances[name]) if all_distances[name] else torch.zeros(0)
        overall_distances[name] = {
            "mean": float(values.mean()) if values.numel() else None,
            "std": float(values.std(unbiased=False)) if values.numel() else None,
            "n": int(values.numel()),
        }
    overall_ordering = {
        key: float(np.mean([
            levels[level]["ordering_probabilities"][key] for level in levels
        ])) if levels else None
        for key in ("fine_lt_coarse", "coarse_lt_inter", "fine_lt_inter")
    }
    return {
        "sampling_mode": "same_anchor",
        "sample_seed": int(seed),
        "sample_per_class_per_level": int(per_class),
        "levels": levels,
        "overall_distances": overall_distances,
        "overall_ordering_probabilities": overall_ordering,
    }


@torch.no_grad()
def _fusion_attention_weights(fusion, views_t, valid_t):
    details = _fusion_decomposition(fusion, views_t, valid_t)
    return details["weights"], details["has_any"]


def _summary_values(values) -> dict:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {
            "mean": None, "std": None, "min": None, "max": None,
            "p10": None, "p50": None, "p90": None,
        }
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p10": float(np.quantile(arr, 0.10)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def _summary_matrix(values: np.ndarray, rows: np.ndarray, names) -> dict:
    return {
        name: _summary_values(values[rows, index])
        for index, name in enumerate(names)
    }


def _weights_entropy_and_max(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positive = weights > 0.0
    safe_log = np.where(positive, np.log(np.where(positive, weights, 1.0)), 0.0)
    entropy = -np.sum(weights * safe_log, axis=1)
    maximum = np.max(weights, axis=1) if weights.shape[1] else np.zeros(weights.shape[0])
    return entropy, maximum


def _norm_rows(tensor: torch.Tensor) -> np.ndarray:
    return np.linalg.norm(
        tensor.detach().cpu().numpy().astype(np.float64), axis=1
    )


def attention_diagnostics(
    fusion, views_t, valid_t, support_item_ids=None, view_names=None
) -> dict:
    details = _fusion_decomposition(fusion, views_t, valid_t)
    attention = details["attention"].detach().cpu().numpy().astype(np.float64)
    weights = details["weights"].detach().cpu().numpy().astype(np.float64)
    masks = details["masks"].detach().cpu().numpy().astype(bool)
    valid_rows = details["has_any"].detach().cpu().numpy().astype(bool)
    names = tuple(M.MOTIF_NAMES) if view_names is None else tuple(view_names)
    if len(names) != len(fusion.projections):
        raise ValueError("Stage5: attention view_names length mismatch")

    support_rows = np.zeros(valid_rows.shape[0], dtype=bool)
    if support_item_ids is not None:
        ids = np.asarray(support_item_ids, dtype=np.int64)
        if ids.size:
            if ids.min() < 0 or ids.max() >= valid_rows.shape[0]:
                raise RuntimeError("Stage5: attention support id outside item range")
            support_rows[ids] = True
    strata = {
        "valid": valid_rows,
        "relation_support": valid_rows & support_rows,
        "relation_non_support": valid_rows & ~support_rows,
    }
    attention_summary = {
        key: _summary_matrix(attention, rows, names)
        for key, rows in strata.items()
    }
    effective_summary = {
        key: _summary_matrix(weights, rows, names)
        for key, rows in strata.items()
    }
    attention_entropy, attention_max = _weights_entropy_and_max(attention)
    effective_entropy, effective_max = _weights_entropy_and_max(weights)

    def entropy_summaries(values: np.ndarray) -> dict:
        return {
            key: _summary_values(values[rows]) for key, rows in strata.items()
        }

    pattern_rows: dict[str, list[int]] = {}
    for row in np.where(valid_rows)[0]:
        available = tuple(
            name for index, name in enumerate(names) if masks[row, index]
        )
        pattern_rows.setdefault("+".join(available), []).append(int(row))
    by_pattern = {}
    for pattern, row_ids in sorted(pattern_rows.items()):
        rows = np.zeros(valid_rows.shape[0], dtype=bool)
        rows[np.asarray(row_ids, dtype=np.int64)] = True
        by_pattern[pattern] = {
            "count": int(len(row_ids)),
            "attention": _summary_matrix(attention, rows, names),
            "effective_weights": _summary_matrix(weights, rows, names),
            "attention_entropy": _summary_values(attention_entropy[rows]),
            "effective_weight_entropy": _summary_values(effective_entropy[rows]),
            "attention_max_weight": _summary_values(attention_max[rows]),
            "effective_max_weight": _summary_values(effective_max[rows]),
        }

    normalized_norms = [
        _norm_rows(item) for item in details["normalized_inputs"]
    ]
    projected_raw_norms = [
        _norm_rows(item) for item in details["projected_raw"]
    ]
    projected_norms = [_norm_rows(item) for item in details["projected"]]
    weighted_norms = [_norm_rows(item) for item in details["weighted"]]
    sum_weighted = np.sum(np.stack(weighted_norms, axis=1), axis=1)
    shares = np.stack(
        [
            norm / np.maximum(sum_weighted, 1e-12)
            for norm in weighted_norms
        ],
        axis=1,
    )
    pre_fuse_norm = _norm_rows(details["pre_fused"])
    post_fuse_norm = _norm_rows(details["fused"])
    cancellation_ratio = np.where(
        sum_weighted > 1e-12,
        pre_fuse_norm / np.maximum(sum_weighted, 1e-12),
        0.0,
    )

    def vector_norm_summary(rows: np.ndarray) -> dict:
        return {
            "normalized_input_norm": {
                name: _summary_values(normalized_norms[index][rows])
                for index, name in enumerate(names)
            },
            "projected_raw_norm": {
                name: _summary_values(projected_raw_norms[index][rows])
                for index, name in enumerate(names)
            },
            "projected_norm": {
                name: _summary_values(projected_norms[index][rows])
                for index, name in enumerate(names)
            },
            "weighted_vector_norm": {
                name: _summary_values(weighted_norms[index][rows])
                for index, name in enumerate(names)
            },
            "weighted_vector_norm_share": {
                name: _summary_values(shares[rows, index])
                for index, name in enumerate(names)
            },
            "sum_weighted_vector_norm": _summary_values(sum_weighted[rows]),
            "pre_fuse_norm": _summary_values(pre_fuse_norm[rows]),
            "post_fuse_norm": _summary_values(post_fuse_norm[rows]),
            "cancellation_ratio": _summary_values(cancellation_ratio[rows]),
        }

    vector_diag = {
        key: vector_norm_summary(rows) for key, rows in strata.items()
    }
    if hasattr(fusion, "global_logits"):
        logits_values = (
            fusion.global_logits.detach().cpu().numpy().astype(np.float64)
        )
        global_logits_summary = {
            name: float(logits_values[index])
            for index, name in enumerate(names)
        }
        scorer_weight_norms = {
            name: float(abs(logits_values[index]))
            for index, name in enumerate(names)
        }
        global_attention = True
        attention_scope = "global_views"
    else:
        global_logits_summary = None
        scorer_weight_norms = {
            name: float(scorer.weight.detach().norm().item())
            for name, scorer in zip(names, fusion.scorers)
        }
        global_attention = False
        attention_scope = "per_item"
    return {
        "valid": attention_summary["valid"],
        "relation_support": attention_summary["relation_support"],
        "relation_non_support": attention_summary["relation_non_support"],
        "effective_valid": effective_summary["valid"],
        "effective_relation_support": effective_summary["relation_support"],
        "effective_relation_non_support": effective_summary[
            "relation_non_support"
        ],
        "by_available_views": by_pattern,
        "attention_entropy": entropy_summaries(attention_entropy),
        "effective_weight_entropy": entropy_summaries(effective_entropy),
        "attention_max_weight": entropy_summaries(attention_max),
        "effective_max_weight": entropy_summaries(effective_max),
        "vector_norm_diagnostics": vector_diag,
        "valid_rows": int(valid_rows.sum()),
        "relation_support_valid_rows": int((valid_rows & support_rows).sum()),
        "relation_non_support_valid_rows": int(
            (valid_rows & ~support_rows).sum()
        ),
        "projection_normalize": bool(
            getattr(fusion, "projection_normalize", False)
        ),
        "residual_alpha": getattr(fusion, "residual_alpha", None),
        "projection_weight_norms": {
            name: float(projection.weight.detach().norm().item())
            for name, projection in zip(names, fusion.projections)
        },
        "scorer_weight_norms": scorer_weight_norms,
        "global_attention": global_attention,
        "attention_scope": attention_scope,
        "global_logits": global_logits_summary,
        "support_gated_attention": getattr(
            fusion, "support_rows", None
        ) is not None,
    }


@torch.no_grad()
def view_masking_diagnostics(
    fusion,
    views_t,
    valid_t,
    *,
    relation_item_ids,
    similarity,
    view_names=None,
) -> dict:
    names = tuple(M.MOTIF_NAMES) if view_names is None else tuple(view_names)
    if len(names) != len(fusion.projections):
        raise ValueError("Stage5: view_masking view_names length mismatch")
    sim = np.asarray(similarity, dtype=np.float32)
    rel_ids = np.asarray(relation_item_ids, dtype=np.int64)
    full = _fusion_decomposition(fusion, views_t, valid_t)
    full_fused = full["fused"]
    full_masks = full["masks"].detach().cpu().numpy().astype(bool)
    full_has_any = full["has_any"].detach().cpu().numpy().astype(bool)
    result = {}
    for index, name in enumerate(names):
        masked_valid = [item.to(dtype=torch.bool).clone() for item in valid_t]
        masked_valid[index] = torch.zeros_like(masked_valid[index])
        masked = _fusion_decomposition(fusion, views_t, masked_valid)
        masked_fused = masked["fused"]
        masked_has_any = masked["has_any"].detach().cpu().numpy().astype(bool)
        affected = full_masks[:, index] & full_has_any
        comparable = affected & masked_has_any
        if comparable.any():
            delta = full_fused[comparable] - masked_fused[comparable]
            l2 = torch.linalg.vector_norm(delta, dim=-1)
            dot = (full_fused[comparable] * masked_fused[comparable]).sum(dim=-1)
            cosine = dot / (
                torch.linalg.vector_norm(full_fused[comparable], dim=-1)
                * torch.linalg.vector_norm(masked_fused[comparable], dim=-1)
            ).clamp_min(1e-12)
            mean_l2 = float(l2.double().mean().item())
            mean_cos = float(cosine.double().clamp(-1.0, 1.0).mean().item())
        else:
            mean_l2 = None
            mean_cos = None
        rel_common = (
            full_has_any[rel_ids] & masked_has_any[rel_ids]
            if rel_ids.size
            else np.zeros(0, dtype=bool)
        )
        relation_loss_full = None
        relation_loss_masked = None
        if int(np.sum(rel_common)) >= 2:
            sub_ids_np = rel_ids[rel_common]
            sub_sim = sim[np.ix_(rel_common, rel_common)]
            sub_ids = torch.as_tensor(
                sub_ids_np, dtype=torch.long, device=full_fused.device
            )
            sub_sim_t = torch.as_tensor(
                sub_sim, dtype=torch.float32, device=full_fused.device
            )
            sub_mean, sub_variance = continuous_similarity_statistics(sub_sim)
            relation_loss_full = float(
                continuous_similarity_correlation_loss(
                    full_fused[sub_ids], sub_sim_t, sub_mean, sub_variance
                ).item()
            )
            relation_loss_masked = float(
                continuous_similarity_correlation_loss(
                    masked_fused[sub_ids], sub_sim_t, sub_mean, sub_variance
                ).item()
            )
        result[name] = {
            "affected_items": int(affected.sum()),
            "compared_valid_items": int(comparable.sum()),
            "remaining_valid_items": int(masked_has_any.sum()),
            "mean_l2_shift": mean_l2,
            "mean_cosine_with_full": mean_cos,
            "relation_common_items": int(np.sum(rel_common)),
            "relation_loss_full": relation_loss_full,
            "relation_loss_masked": relation_loss_masked,
            "delta_relation_loss": (
                None
                if relation_loss_full is None or relation_loss_masked is None
                else float(relation_loss_masked - relation_loss_full)
            ),
        }
    return result


def relation_pair_distance_diagnostics(
    coords: np.ndarray,
    relation_item_ids: np.ndarray,
    pools: dict,
    *,
    seed: int = RELATION_RNG_SEED,
    per_class: int = RELATION_PAIR_SAMPLES,
) -> dict:
    from tools.research.rq2_multigranularity_geometry import sample_relation_pairs

    relation_ids = np.asarray(relation_item_ids, dtype=np.int64)
    ref = torch.from_numpy(
        np.asarray(coords, dtype=np.float32)[relation_ids]
    )
    sampled = sample_relation_pairs(
        pools, np.random.default_rng(int(seed)), per_class=int(per_class)
    )
    all_distances: dict[str, list[torch.Tensor]] = {
        "fine": [], "coarse": [], "inter": []
    }
    levels = {}
    for level in sorted(sampled):
        class_distances = {}
        for name in ("fine", "coarse", "inter"):
            left_index, right_index = sampled[level][name]
            left = torch.from_numpy(np.asarray(left_index, dtype=np.int64))
            right = torch.from_numpy(np.asarray(right_index, dtype=np.int64))
            distance = torch.linalg.vector_norm(
                ref[left] - ref[right], ord=2, dim=-1
            ).to(torch.float64)
            class_distances[name] = distance
            all_distances[name].append(distance)
        count = min(int(value.numel()) for value in class_distances.values())
        fine, coarse, inter = (
            class_distances[name][:count] for name in ("fine", "coarse", "inter")
        )
        levels[str(level)] = {
            "distances": {
                name: {
                    "mean": float(class_distances[name].mean()),
                    "std": float(class_distances[name].std(unbiased=False)),
                    "n": int(class_distances[name].numel()),
                }
                for name in ("fine", "coarse", "inter")
            },
            "ordering_probabilities": {
                "fine_lt_coarse": float((fine < coarse).to(torch.float64).mean()),
                "coarse_lt_inter": float((coarse < inter).to(torch.float64).mean()),
                "fine_lt_inter": float((fine < inter).to(torch.float64).mean()),
            },
        }
    overall_distances = {}
    for name in ("fine", "coarse", "inter"):
        values = torch.cat(all_distances[name]) if all_distances[name] else torch.zeros(0)
        overall_distances[name] = {
            "mean": float(values.mean()) if values.numel() else None,
            "std": float(values.std(unbiased=False)) if values.numel() else None,
            "n": int(values.numel()),
        }
    overall_ordering = {
        key: float(np.mean([
            levels[level]["ordering_probabilities"][key] for level in levels
        ])) if levels else None
        for key in ("fine_lt_coarse", "coarse_lt_inter", "fine_lt_inter")
    }
    return {
        "sample_seed": int(seed),
        "sample_per_class_per_level": int(per_class),
        "levels": levels,
        "overall_distances": overall_distances,
        "overall_ordering_probabilities": overall_ordering,
    }


def train_relation_fusion(
    views,
    valid,
    relation_item_ids: np.ndarray,
    pools: dict | None,
    *,
    epochs: int,
    batch_size: int,
    event_count: int,
    lr: float,
    weight_decay: float,
    seed: int,
    relation_seed: int,
    device: str | torch.device = "cpu",
    log_every: int = 0,
    anchor_labels: np.ndarray | None = None,
) -> dict:
    from tools.research.rq2_multigranularity_geometry import (
        build_same_anchor_relation_pools,
        relation_order_loss,
        same_anchor_relation_order_loss,
        sample_relation_pairs,
        sample_same_anchor_relation_pairs,
    )

    seed = int(seed)
    device_obj = torch.device(device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device_obj.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    views_t = [
        torch.as_tensor(np.asarray(view, dtype=np.float32), device=device_obj)
        for view in views
    ]
    valid_t = [
        torch.as_tensor(np.asarray(mask, dtype=bool), device=device_obj)
        for mask in valid
    ]
    relation_ids = np.asarray(relation_item_ids, dtype=np.int64)
    item_count = int(views_t[0].shape[0])
    if relation_ids.ndim != 1 or relation_ids.size == 0:
        raise ValueError("Stage5: relation_item_ids must be a non-empty 1-D array")
    if relation_ids.min() < 0 or relation_ids.max() >= item_count:
        raise ValueError("Stage5: relation item id outside item range")
    relation_ids_t = torch.as_tensor(relation_ids, dtype=torch.long, device=device_obj)
    same_anchor_pools = None
    if anchor_labels is not None:
        anchor_labels = np.asarray(anchor_labels, dtype=np.int32)
        if anchor_labels.ndim != 2 or anchor_labels.shape[1] != relation_ids.size:
            raise ValueError(
                "Stage5: anchor_labels must be [n_levels, len(relation_item_ids)]"
            )
        same_anchor_pools = build_same_anchor_relation_pools(
            anchor_labels,
            pool_size=int(RELATION_POOL_SIZE),
            seed=int(relation_seed),
        )
    elif pools is None:
        raise ValueError("Stage5: relation pools required without anchor_labels")
    fusion = M.ViewFusion().to(device_obj)
    optimizer = torch.optim.AdamW(
        fusion.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    relation_rng = np.random.default_rng(int(relation_seed))
    schedule = relation_update_schedule(event_count, batch_size, epochs)
    first_loss = None
    last_loss = None
    for epoch in range(1, int(epochs) + 1):
        fusion.train()
        epoch_losses = []
        for _step in range(schedule["updates_per_epoch"]):
            optimizer.zero_grad(set_to_none=True)
            fused_all, _ = fusion(views_t, valid_t)
            if same_anchor_pools is not None:
                sampled = sample_same_anchor_relation_pairs(
                    same_anchor_pools,
                    relation_rng,
                    per_class=RELATION_PAIR_SAMPLES,
                )
                loss = same_anchor_relation_order_loss(
                    fused_all[relation_ids_t],
                    sampled,
                    space=RELATION_GEOMETRY,
                )
            else:
                sampled = sample_relation_pairs(
                    pools, relation_rng, per_class=RELATION_PAIR_SAMPLES
                )
                loss = relation_order_loss(
                    fused_all[relation_ids_t],
                    sampled,
                    space=RELATION_GEOMETRY,
                )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(
                    f"Stage5: non-finite relation loss at epoch {epoch}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                fusion.parameters(), RELATION_GRAD_CLIP_NORM
            )
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))
        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        if first_loss is None:
            first_loss = mean_loss
        last_loss = mean_loss
        if log_every and (
            epoch == 1 or epoch % int(log_every) == 0 or epoch == int(epochs)
        ):
            print(
                f"[relation-fusion] epoch={epoch} loss={mean_loss:.6f}",
                flush=True,
            )
    fusion.eval()
    with torch.no_grad():
        fused_all, item_valid = fusion(views_t, valid_t)
        coords = fused_all.detach().cpu().numpy().astype(np.float32)
        valid_mask = item_valid.detach().cpu().numpy().astype(bool)
        coords[~valid_mask] = 0.0
    attention = attention_diagnostics(
        fusion, views_t, valid_t, support_item_ids=relation_ids
    )
    if same_anchor_pools is not None:
        pair_distances = same_anchor_pair_distance_diagnostics(
            coords, relation_ids, same_anchor_pools
        )
        sampling_mode = "same_anchor"
        anchor_stats = {
            "shared_anchor": True,
            "pool_size": int(RELATION_POOL_SIZE),
            "eligible_anchors_by_level": {
                str(level): int(np.unique(pool["anchor"]).size)
                for level, pool in sorted(same_anchor_pools.items())
            },
        }
    else:
        pair_distances = relation_pair_distance_diagnostics(
            coords, relation_ids, pools
        )
        sampling_mode = "independent"
        anchor_stats = None
    fusion_stats = {
        "events": int(event_count),
        "dropped_events": 0,
        "catalog": None,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "view_normalize": bool(M.VIEW_NORMALIZE),
        "fuse_normalize": bool(M.FUSE_NORMALIZE),
        "updates_per_epoch": int(schedule["updates_per_epoch"]),
        "total_updates": int(schedule["total_updates"]),
        "initial_loss": float(first_loss),
        "final_loss": float(last_loss),
        "ranking_loss": False,
        "relation_supervision": True,
        "relation_loss_only": True,
        "relation_loss_weight": float(RELATION_LOSS_WEIGHT),
        "relation_pair_samples_per_class_per_level": int(RELATION_PAIR_SAMPLES),
        "relation_rng_seed": int(relation_seed),
        "grad_clip_norm": float(RELATION_GRAD_CLIP_NORM),
        "candidate_weight_used": False,
        "candidate_weight_decay": 0.0,
        "relation_sampling_mode": sampling_mode,
        "relation_anchor_sampling": anchor_stats,
    }
    return {
        "coords": coords,
        "valid": valid_mask,
        "fusion_stats": fusion_stats,
        "attention": attention,
        "pair_distances": pair_distances,
    }


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )




def _load_train_events(repo: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_path = (
        Path(repo) / "results/stage0_build_parquet_2018/train.parquet"
    )
    if not train_path.is_file():
        raise FileNotFoundError(f"Stage5: training parquet missing: {train_path}")
    frame = pd.read_parquet(train_path)
    last = frame.groupby("user", sort=False).tail(1)
    catalog_set = {int(x) for x in frame["target"].unique()}
    anchors: list[int] = []
    targets: list[int] = []
    for history, target in zip(last["history"], last["target"]):
        sequence = [int(item) for item in history]
        if not sequence:
            raise ValueError("Stage5: last training row has an empty history")
        catalog_set.update(sequence)
        anchors.append(sequence[-1])
        targets.append(int(target))
    return (
        np.asarray(anchors, dtype=np.int64),
        np.asarray(targets, dtype=np.int64),
        np.asarray(sorted(catalog_set), dtype=np.int64),
    )


def _view_adapter(
    views: dict, valids: dict, view_names: tuple[str, ...] | None = None
) -> tuple[list, list]:
    ordered_views: list[np.ndarray] = []
    ordered_masks: list[np.ndarray] = []
    names = tuple(M.MOTIF_NAMES) if view_names is None else tuple(view_names)
    for name in names:
        if name not in views or name not in valids:
            raise RuntimeError(f"Stage5: canonical views lack motif {name}")
        view = np.asarray(views[name], dtype=np.float32)
        mask = np.asarray(valids[name], dtype=bool)
        if view.ndim != 2 or view.shape[1] != VIEW_DIM:
            raise RuntimeError(
                f"Stage5: view {name} must have shape (N, {VIEW_DIM}), got {view.shape}"
            )
        if mask.shape != (view.shape[0],):
            raise RuntimeError(
                f"Stage5: valid mask for {name} has shape {mask.shape}"
            )
        ordered_views.append(view)
        ordered_masks.append(mask)
    return ordered_views, ordered_masks


def direct_uniform_fusion(
    views,
    valid,
    *,
    view_names: tuple[str, ...] | None = None,
) -> dict:
    """Direct normalized masked average with no learnable parameters/training.

    Formula (issue 1207):
      u_i^(m) = x_i^(m) / max(||x_i^(m)||_2, 1e-12)
      a_i = sum_{m in M_i} u_i^(m) / |M_i|
      z_i = a_i / max(||a_i||_2, 1e-12)
    """
    if len(views) != 3 or len(valid) != 3:
        raise ValueError("Stage5: direct_uniform_fusion requires three views")
    names = tuple(M.MOTIF_NAMES if view_names is None else view_names)
    if len(names) != 3:
        raise ValueError("Stage5: direct_uniform_fusion requires three view names")
    arrays = [np.asarray(view, dtype=np.float32) for view in views]
    masks = [np.asarray(mask, dtype=bool) for mask in valid]
    shape = arrays[0].shape
    if len(shape) != 2 or shape[1] != VIEW_DIM:
        raise ValueError(
            f"Stage5: direct uniform view must be (N, {VIEW_DIM}), got {shape}"
        )
    for array, mask in zip(arrays, masks):
        if array.shape != shape:
            raise ValueError("Stage5: direct uniform view shape mismatch")
        if mask.shape != (shape[0],):
            raise ValueError("Stage5: direct uniform mask shape mismatch")
        if not np.isfinite(array).all():
            raise ValueError("Stage5: direct uniform view has non-finite values")

    with torch.no_grad():
        views_t = [
            torch.as_tensor(array, dtype=torch.float32, device="cpu")
            for array in arrays
        ]
        masks_t = [
            torch.as_tensor(mask, dtype=torch.bool, device="cpu")
            for mask in masks
        ]
        normalized = []
        input_norms = []
        for view, mask in zip(views_t, masks_t):
            norm = view.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            input_norms.append(view.norm(dim=-1, keepdim=True).squeeze(-1))
            normalized.append(
                torch.where(
                    mask.unsqueeze(-1),
                    view / norm,
                    torch.zeros_like(view),
                )
            )
        mask_stack = torch.stack(masks_t, dim=1)
        has_any = mask_stack.any(dim=1)
        mask_float = mask_stack.to(dtype=torch.float32)
        count = mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)
        weights = (mask_float / count) * has_any.unsqueeze(-1).to(torch.float32)
        pre_fused = torch.stack(
            [
                weights[:, index:index + 1] * hidden
                for index, hidden in enumerate(normalized)
            ],
            dim=1,
        ).sum(dim=1)
        pre_norm = pre_fused.norm(dim=-1, keepdim=True)
        final_denom = pre_norm.clamp_min(1e-12)
        fused = torch.where(
            has_any.unsqueeze(-1),
            pre_fused / final_denom,
            torch.zeros_like(pre_fused),
        )
        coords = fused.detach().cpu().numpy().astype(np.float32)
        valid_out = has_any.detach().cpu().numpy().astype(bool)
        pre_norms = pre_norm.detach().cpu().numpy().reshape(-1).astype(np.float64)
        weights_np = weights.detach().cpu().numpy().astype(np.float64)
        input_norms_np = np.stack(
            [item.detach().cpu().numpy() for item in input_norms], axis=1
        ).astype(np.float64)
        masks_np = np.stack(masks, axis=1)

    coords[~valid_out] = 0.0
    if not np.isfinite(coords).all():
        raise RuntimeError("Stage5: direct uniform produced non-finite coords")
    finite_input = bool(
        np.isfinite(arrays[0]).all()
        and np.isfinite(arrays[1]).all()
        and np.isfinite(arrays[2]).all()
    )
    zero_norm_input_rows = int(np.sum((input_norms_np <= 1e-12) & masks_np))
    near_zero_valid = (pre_norms <= 1e-12) & valid_out
    near_zero_fused_valid_rows = int(near_zero_valid.sum())
    nonzero_input = (input_norms_np > 1e-12) & masks_np
    any_nonzero_input = nonzero_input.any(axis=1)
    cancellation_valid_rows = int(
        (near_zero_valid & any_nonzero_input).sum()
    )
    pattern_counts: dict[str, int] = {}
    for row in range(shape[0]):
        available = [
            names[index]
            for index in range(3)
            if bool(masks_np[row, index])
        ]
        key = "+".join(available) if available else "none"
        pattern_counts[key] = pattern_counts.get(key, 0) + 1

    def _summary(values: np.ndarray) -> dict:
        if values.size == 0:
            return {"mean": None, "std": None, "min": None, "max": None}
        return {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    valid_weight_summary = {
        names[index]: _summary(weights_np[valid_out, index])
        for index in range(3)
    }
    view_masking = {
        "valid_rows": int(valid_out.sum()),
        "invalid_rows": int((~valid_out).sum()),
        "available_pattern_counts": dict(sorted(pattern_counts.items())),
        "view_valid_counts": {
            names[index]: int(masks_np[:, index].sum())
            for index in range(3)
        },
    }
    attention = {
        "attention_mode": "direct_uniform",
        "uniform_attention": True,
        "projection_count": 0,
        "projection_weight_norms": {},
        "scorer_weight_norms": {},
        "learnable_parameter_count": 0,
        "valid_rows": int(valid_out.sum()),
        "valid": valid_weight_summary,
        "view_masking": view_masking,
        "cancellation_valid_rows": cancellation_valid_rows,
        "near_zero_fused_valid_rows": near_zero_fused_valid_rows,
        "zero_norm_input_rows": zero_norm_input_rows,
    }
    fusion_stats = {
        "attention_mode": "direct_uniform",
        "direct_uniform": True,
        "uniform_attention": True,
        "projection_count": 0,
        "learnable_parameter_count": 0,
        "training_steps": 0,
        "optimizer_steps": 0,
        "optimizer_used": False,
        "relation_supervision": False,
        "relation_supervision_used": False,
        "structural_training": False,
        "ranking_loss": False,
        "relation_loss_only": False,
        "relation_loss_weight": 0.0,
        "epochs": 0,
        "batch_size": 0,
        "lr": 0.0,
        "weight_decay": 0.0,
        "updates_per_epoch": 0,
        "total_updates": 0,
        "initial_loss": None,
        "final_loss": None,
        "view_normalize": True,
        "fuse_normalize": True,
        "normalization_epsilon": 1e-12,
        "view_names": list(names),
        "view_masking": view_masking,
        "available_pattern_counts": dict(sorted(pattern_counts.items())),
        "zero_norm_input_rows": zero_norm_input_rows,
        "near_zero_fused_valid_rows": near_zero_fused_valid_rows,
        "cancellation_valid_rows": cancellation_valid_rows,
        "finite_input": finite_input,
        "finite_output": bool(np.isfinite(coords).all()),
        "attention_scorers_frozen": False,
        "projection_normalize": False,
        "residual_alpha": None,
        "continuous_supervision": {
            "enabled": False,
            "used_for_target": False,
            "source_split": None,
        },
    }
    relation_supervision = {
        "enabled": False,
        "geometry": CONTINUOUS_GEOMETRY,
        "ranking_loss": False,
        "relation_loss_only": False,
        "structural_training": False,
        "target_uses_relation_labels": False,
        "relation_supervision_used": False,
        "use_for_target": False,
        "view_names": list(names),
        "uniform_attention": True,
        "direct_uniform": True,
        "projection_count": 0,
        "learnable_parameter_count": 0,
        "training_steps": 0,
        "view_masking": view_masking,
        "cancellation_diagnostics": {
            "zero_norm_input_rows": zero_norm_input_rows,
            "near_zero_fused_valid_rows": near_zero_fused_valid_rows,
            "cancellation_valid_rows": cancellation_valid_rows,
        },
    }
    return {
        "coords": coords,
        "valid": valid_out,
        "attention": attention,
        "fusion_stats": fusion_stats,
        "relation_supervision": relation_supervision,
        "view_masking": view_masking,
    }


def generate_target_from_repo(
    repo: Path,
    cache_path: Path,
    metadata_path: Path,
    target_path: Path,
    stats_path: Path,
    *,
    spec: str = "A",
    epochs: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
) -> dict:
    """Build one canonical target artifact from an exact-hash view cache."""
    spec = str(spec or "A")
    if spec not in SUPPORTED_SPECS:
        raise ValueError(
            f"Stage5: unsupported target spec {spec!r}; supported={sorted(SUPPORTED_SPECS)}"
        )
    canonical_spec = SUPPORTED_SPECS[spec]
    repo = Path(repo)
    cache_path = Path(cache_path)
    metadata_path = Path(metadata_path)
    target_path = Path(target_path)
    stats_path = Path(stats_path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise RuntimeError(f"Stage5: metadata must be a JSON object: {metadata_path}")
    expected_view_dim = metadata.get("view_dim")
    if expected_view_dim is not None and int(expected_view_dim) != VIEW_DIM:
        raise RuntimeError(
            f"Stage5: metadata view_dim={expected_view_dim} disagrees with {VIEW_DIM}"
        )
    direct_uniform_value = canonical_spec == "G_direct_uniform"
    train_path = repo / "results/stage0_build_parquet_2018/train.parquet"
    expected_train_sha = metadata.get("train_sha256")
    if (
        not direct_uniform_value
        and expected_train_sha
        and sha256_file(train_path) != str(expected_train_sha)
    ):
        raise RuntimeError(
            "Stage5: train.parquet sha256 disagrees with canonical metadata"
        )

    arrays, contract = verify_views_contract(cache_path, metadata_path)
    views = {
        "P4": np.asarray(arrays["view_p4"], dtype=np.float32),
        "K1,3": np.asarray(arrays["view_k13"], dtype=np.float32),
        "C4": np.asarray(arrays["view_c4"], dtype=np.float32),
        "full_graph": np.asarray(arrays["view_full"], dtype=np.float32),
    }
    valids = {
        "P4": np.asarray(arrays["valid_p4"], dtype=bool),
        "K1,3": np.asarray(arrays["valid_k13"], dtype=bool),
        "C4": np.asarray(arrays["valid_c4"], dtype=bool),
        "full_graph": np.asarray(arrays["valid_full"], dtype=bool),
    }
    if canonical_spec in CONTINUOUS_SPEC_VIEWS:
        spec_view_config = continuous_spec_view_config(canonical_spec)
    else:
        spec_view_config = {
            "view_names": tuple(M.MOTIF_NAMES),
            "uniform_attention": False,
        }
    view_names = tuple(spec_view_config["view_names"])
    view_list, mask_list = _view_adapter(views, valids, view_names=view_names)
    item_count = int(view_list[0].shape[0])
    if direct_uniform_value:
        if "catalog_ids" not in arrays:
            raise RuntimeError("Stage5: canonical cache lacks catalog_ids")
        catalog_ids = np.asarray(arrays["catalog_ids"], dtype=np.int64)
        anchor_ids = np.zeros(0, dtype=np.int64)
        target_ids = np.zeros(0, dtype=np.int64)
        event_count_value = int(metadata.get("train_events", 0))
    else:
        anchor_ids, target_ids, catalog_ids = _load_train_events(repo)
        if int(anchor_ids.min(initial=0)) < 0:
            raise RuntimeError("Stage5: negative anchor id")
        if (
            anchor_ids.size
            and max(int(anchor_ids.max()), int(target_ids.max())) >= item_count
        ):
            raise RuntimeError(
                "Stage5: event item id outside canonical view item range"
            )
        event_count_value = int(len(anchor_ids))
    expected_catalog = metadata.get("catalog_size")
    if expected_catalog is not None and int(expected_catalog) != int(len(catalog_ids)):
        raise RuntimeError(
            "Stage5: catalog_size disagrees with canonical metadata: "
            f"{len(catalog_ids)} != {expected_catalog}"
        )

    if direct_uniform_value:
        epochs_value = 0
        batch_value = 0
        lr_value = 0.0
        weight_decay_value = 0.0
        device_value = "cpu"
    else:
        epochs_value = int(M.FUSION_EPOCHS if epochs is None else epochs)
        batch_value = int(M.FUSION_BATCH_SIZE if batch_size is None else batch_size)
        lr_value = float(M.FUSION_LR if lr is None else lr)
        weight_decay_value = float(
            M.FUSION_WEIGHT_DECAY if weight_decay is None else weight_decay
        )
        device_value = str(
            device
            if device is not None
            else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        if epochs_value <= 0 or batch_value <= 0:
            raise ValueError("Stage5: epochs and batch_size must be positive")

    torch.use_deterministic_algorithms(True, warn_only=True)
    attention_value = None
    relation_supervision_value = {
        "enabled": False,
        "geometry": "euclidean",
        "ranking_loss": True,
        "relation_loss_only": False,
    }
    candidate_weight = None
    candidate_weight_decay_value = float(M.CANDIDATE_WEIGHT_DECAY)
    if direct_uniform_value:
        direct_result = direct_uniform_fusion(
            view_list, mask_list, view_names=view_names
        )
        coords = direct_result["coords"]
        valid = direct_result["valid"]
        fusion_stats = dict(direct_result["fusion_stats"])
        fusion_stats.update({
            "events": int(event_count_value),
            "dropped_events": 0,
            "catalog": int(len(catalog_ids)),
            "candidate_weight_used": False,
            "candidate_weight_decay": 0.0,
        })
        attention_value = direct_result["attention"]
        relation_supervision_value = direct_result["relation_supervision"]
        candidate_weight_decay_value = 0.0
    elif canonical_spec in CONTINUOUS_SPEC_VIEWS:
        continuous_data = load_continuous_relation_supervision(repo)
        relation_ids = np.asarray(
            continuous_data["item_ids"], dtype=np.int64
        )
        if relation_ids.ndim != 1 or relation_ids.size < 2:
            raise RuntimeError(
                "Stage5: continuous supervision item_ids must be non-empty"
            )
        if int(relation_ids.min()) < 0 or int(relation_ids.max()) >= item_count:
            raise RuntimeError(
                "Stage5: continuous supervision item id outside view item range"
            )
        union_valid = np.logical_or.reduce(
            [np.asarray(mask, dtype=bool) for mask in mask_list]
        )
        if not bool(union_valid[relation_ids].all()):
            raise RuntimeError(
                "Stage5: continuous relation support item invalid for structural input"
            )
        uniform_init_value = bool(spec_view_config.get("uniform_init", False))
        freeze_projections_value = bool(
            spec_view_config.get("freeze_projections", False)
        )
        local_neighbor_k_value = spec_view_config.get("local_neighbor_k")
        local_neighbor_temperature_value = float(
            spec_view_config.get("local_neighbor_temperature", 1.0)
        )
        combine_global_correlation_value = bool(
            spec_view_config.get("combine_global_correlation", False)
        )
        global_attention_value = bool(
            spec_view_config.get("global_attention", False)
        )
        attention_kl_weight_value = float(
            spec_view_config.get("attention_kl_weight", 0.0)
        )
        center_logits_per_view_value = bool(
            spec_view_config.get("center_logits_per_view", False)
        )
        support_gated_attention_value = bool(
            spec_view_config.get("support_gated_attention", False)
        )
        kl_anchor_support_only_value = bool(
            spec_view_config.get("kl_anchor_support_only", False)
        )
        kl_anchor_non_support_only_value = bool(
            spec_view_config.get("kl_anchor_non_support_only", False)
        )
        uniform_reference_coords = None
        uniform_reference_valid = None
        uniform_reference_path = None
        uniform_reference_sha256 = None
        if uniform_init_value:
            uniform_reference_file = repo / UNIFORM_REFERENCE_REL
            if not uniform_reference_file.is_file():
                raise FileNotFoundError(
                    f"Stage5: frozen G_uniform reference target missing: "
                    f"{uniform_reference_file}"
                )
            uniform_reference_path = str(UNIFORM_REFERENCE_REL)
            uniform_reference_sha256 = sha256_file(uniform_reference_file)
            uniform_reference_manifest = uniform_reference_file.with_name("manifest.json")
            if uniform_reference_manifest.is_file():
                ref_manifest = json.loads(
                    uniform_reference_manifest.read_text(encoding="utf-8")
                )
                expected_ref_sha = (ref_manifest.get("target") or {}).get("sha256")
                if expected_ref_sha and expected_ref_sha != uniform_reference_sha256:
                    raise RuntimeError(
                        "Stage5: frozen G_uniform target sha256 disagrees with its manifest"
                    )
            with np.load(uniform_reference_file, allow_pickle=False) as ref:
                uniform_reference_coords = np.asarray(ref["coords"], dtype=np.float32)
                uniform_reference_valid = np.asarray(ref["valid"], dtype=bool)
        relation_result = train_continuous_relation_fusion(
            view_list,
            mask_list,
            relation_ids,
            continuous_data["similarity"],
            view_names=view_names,
            uniform_attention=bool(spec_view_config["uniform_attention"]),
            projection_normalize=bool(
                spec_view_config.get("projection_normalize", False)
            ),
            residual_alpha=spec_view_config.get("residual_alpha"),
            uniform_init=uniform_init_value,
            freeze_projections=freeze_projections_value,
            uniform_reference_coords=uniform_reference_coords,
            uniform_reference_valid=uniform_reference_valid,
            uniform_reference_path=uniform_reference_path,
            uniform_reference_sha256=uniform_reference_sha256,
            local_neighbor_k=local_neighbor_k_value,
            local_neighbor_temperature=local_neighbor_temperature_value,
            combine_global_correlation=combine_global_correlation_value,
            global_attention=global_attention_value,
            attention_kl_weight=attention_kl_weight_value,
            center_logits_per_view=center_logits_per_view_value,
            support_gated_attention=support_gated_attention_value,
            kl_anchor_support_only=kl_anchor_support_only_value,
            kl_anchor_non_support_only=kl_anchor_non_support_only_value,
            epochs=epochs_value,
            batch_size=batch_value,
            event_count=int(event_count_value),
            lr=lr_value,
            weight_decay=weight_decay_value,
            seed=int(M.SEED),
            relation_seed=int(RELATION_RNG_SEED),
            device=device_value,
            log_every=0,
        )
        coords = relation_result["coords"]
        valid = relation_result["valid"]
        fusion_stats = dict(relation_result["fusion_stats"])
        fusion_stats.update({
            "events": int(event_count_value),
            "dropped_events": 0,
            "catalog": int(len(catalog_ids)),
            "candidate_weight_used": False,
            "candidate_weight_decay": 0.0,
        })
        attention_value = relation_result["attention"]
        covered = int(relation_ids.size)
        covered_valid = int(valid[relation_ids].sum())
        relation_supervision_value = {
            "enabled": True,
            "geometry": CONTINUOUS_GEOMETRY,
            "ranking_loss": False,
            "relation_loss_only": True,
            "sampling_mode": "continuous_full_similarity_correlation",
            "definition": continuous_data["metadata"].get("definition"),
            "relation_loss_weight": 1.0,
            "grad_clip_norm": float(RELATION_GRAD_CLIP_NORM),
            "support_min": int(RELATION_SUPPORT_MIN),
            "rng_seed": None,
            "source_split": continuous_data["metadata"].get("source_split"),
            "source_sha256": continuous_data["metadata"].get("source_sha256"),
            "similarity_path": str(CONTINUOUS_SUPERVISION_REL),
            "similarity_file_sha256": continuous_data["file_sha256"],
            "similarity_array_sha256": continuous_data["similarity_sha256"],
            "metadata_path": str(CONTINUOUS_METADATA_REL),
            "metadata_sha256": continuous_data["metadata_sha256"],
            "manifest_path": str(CONTINUOUS_MANIFEST_REL),
            "manifest_sha256": continuous_data["manifest_sha256"],
            "covered_items": covered,
            "total_items": int(item_count),
            "item_coverage": float(covered / max(item_count, 1)),
            "covered_valid_items": covered_valid,
            "total_valid_items": int(valid.sum()),
            "valid_coverage": float(covered_valid / max(int(valid.sum()), 1)),
            "uses_all_pairs": True,
            "continuous_supervision": relation_result["continuous_supervision"],
            "structural_input": {
                "view_names": list(view_names),
                "uniform_attention": bool(spec_view_config["uniform_attention"]),
                "projection_normalize": bool(
                    spec_view_config.get("projection_normalize", False)
                ),
                "residual_alpha": spec_view_config.get("residual_alpha"),
                "uniform_init": uniform_init_value,
                "freeze_projections": freeze_projections_value,
                "local_neighbor_k": local_neighbor_k_value,
                "local_neighbor_temperature": (
                    None
                    if local_neighbor_k_value is None
                    else local_neighbor_temperature_value
                ),
                "combine_global_correlation": combine_global_correlation_value,
                "global_attention": global_attention_value,
                "attention_kl_weight": attention_kl_weight_value,
                "center_logits_per_view": center_logits_per_view_value,
                "support_gated_attention": support_gated_attention_value,
                "kl_anchor_support_only": kl_anchor_support_only_value,
                "kl_anchor_non_support_only": kl_anchor_non_support_only_value,
                "uniform_reference_target_path": uniform_reference_path,
                "uniform_reference_target_sha256": uniform_reference_sha256,
                "attention_scorers_frozen": bool(
                    spec_view_config["uniform_attention"]
                ),
            },
            "view_masking": relation_result.get("view_masking"),
        }
        candidate_weight_decay_value = 0.0
    elif canonical_spec in ("E", "F"):
        relation_data = load_relation_supervision_pools(repo)
        relation_ids = np.asarray(relation_data["item_ids"], dtype=np.int64)
        if relation_ids.ndim != 1 or relation_ids.size == 0:
            raise RuntimeError("Stage5: relation pool item_ids must be non-empty")
        if int(relation_ids.min()) < 0 or int(relation_ids.max()) >= item_count:
            raise RuntimeError("Stage5: relation pool item id outside view item range")
        relation_result = train_relation_fusion(
            view_list,
            mask_list,
            relation_ids,
            relation_data["pools"],
            epochs=epochs_value,
            batch_size=batch_value,
            event_count=int(event_count_value),
            lr=lr_value,
            weight_decay=weight_decay_value,
            seed=int(M.SEED),
            relation_seed=int(RELATION_RNG_SEED),
            device=device_value,
            log_every=0,
            anchor_labels=(
                relation_data["labels"] if canonical_spec == "F" else None
            ),
        )
        coords = relation_result["coords"]
        valid = relation_result["valid"]
        fusion_stats = dict(relation_result["fusion_stats"])
        fusion_stats.update({
            "events": int(event_count_value),
            "dropped_events": 0,
            "catalog": int(len(catalog_ids)),
            "candidate_weight_used": False,
            "candidate_weight_decay": 0.0,
        })
        attention_value = relation_result["attention"]
        covered = int(relation_ids.size)
        covered_valid = int(valid[relation_ids].sum())
        relation_supervision_value = {
            "enabled": True,
            "geometry": RELATION_GEOMETRY,
            "ranking_loss": False,
            "relation_loss_only": True,
            "sampling_mode": (
                "same_anchor" if canonical_spec == "F" else "independent"
            ),
            "anchor_sampling": fusion_stats.get("relation_anchor_sampling"),
            "relation_loss_weight": float(RELATION_LOSS_WEIGHT),
            "grad_clip_norm": float(RELATION_GRAD_CLIP_NORM),
            "support_min": int(RELATION_SUPPORT_MIN),
            "thresholds": [float(x) for x in RELATION_THRESHOLDS],
            "pool_size": int(RELATION_POOL_SIZE),
            "pair_samples_per_class_per_level": int(RELATION_PAIR_SAMPLES),
            "rng_seed": int(RELATION_RNG_SEED),
            "source_split": relation_data["metadata"].get("source_split"),
            "source_sha256": relation_data["metadata"].get("source_sha256"),
            "pools_path": str(RELATION_POOLS_REL),
            "pools_sha256": relation_data["pools_sha256"],
            "metadata_path": str(RELATION_METADATA_REL),
            "metadata_sha256": relation_data["metadata_sha256"],
            "manifest_path": str(RELATION_MANIFEST_REL),
            "manifest_sha256": relation_data["manifest_sha256"],
            "levels": relation_data["metadata"].get("levels"),
            "covered_items": covered,
            "total_items": int(item_count),
            "item_coverage": float(covered / max(item_count, 1)),
            "covered_valid_items": covered_valid,
            "total_valid_items": int(valid.sum()),
            "valid_coverage": float(covered_valid / max(int(valid.sum()), 1)),
            "pair_distance_diagnostics": relation_result["pair_distances"],
        }
        candidate_weight_decay_value = 0.0
    else:
        torch.manual_seed(int(M.SEED))
        np.random.seed(int(M.SEED))
        if device_value.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(M.SEED))
        fusion, candidates, fusion_stats = M.train_view_fusion(
            view_list,
            mask_list,
            anchor_ids=anchor_ids,
            target_ids=target_ids,
            catalog_ids=catalog_ids,
            epochs=epochs_value,
            batch_size=batch_value,
            lr=lr_value,
            weight_decay=weight_decay_value,
            seed=int(M.SEED),
            device=device_value,
            log_every=0,
        )
        with torch.no_grad():
            views_t = [
                torch.as_tensor(view, dtype=torch.float32, device=device_value)
                for view in view_list
            ]
            masks_t = [
                torch.as_tensor(mask, dtype=torch.bool, device=device_value)
                for mask in mask_list
            ]
            fused, item_valid = fusion(views_t, masks_t)
            coords = fused.detach().cpu().numpy().astype(np.float32)
            valid = item_valid.detach().cpu().numpy().astype(bool)
        coords[~valid] = 0.0
        candidate_weight = candidates.weight.detach().cpu().numpy().astype(np.float32)
        if not np.isfinite(coords).all() or not np.isfinite(candidate_weight).all():
            raise RuntimeError("Stage5: non-finite target coordinates/candidates")
    if not valid.any():
        raise RuntimeError("Stage5: target has no valid item")
    valid_norms = np.linalg.norm(coords[valid], axis=1)
    if not np.isfinite(valid_norms).all():
        raise RuntimeError("Stage5: invalid fused target norm")
    if not direct_uniform_value and (valid_norms <= 1e-12).any():
        raise RuntimeError("Stage5: invalid fused target norm")

    item_ids = np.arange(item_count, dtype=np.int64)
    header = {
        "graph_sha256": M.GRAPH_SHA256,
        "train_sha256": M.TRAIN_SHA256,
        "items_sha256": M.ITEMS_SHA256,
        "embedding_sha256": M.EMBEDDING_SHA256,
        "seed": int(M.SEED),
        "coord_dim": int(M.COORD_DIM),
        "second_order": float(M.SECOND_ORDER),
        "fusion_epochs": int(epochs_value),
        "fusion_batch_size": int(batch_value),
        "event_count": int(event_count_value),
        "catalog_size": int(len(catalog_ids)),
    }
    digest = M.compute_target_digest(
        coords, valid.astype(np.uint8), item_ids, header
    )
    arrays_out = {
        "coords": coords.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids,
        "content_digest": np.array(digest),
        **(
            {"candidate_weight": candidate_weight.astype(np.float32)}
            if candidate_weight is not None else {}
        ),
        "graph_sha256": np.array(M.GRAPH_SHA256),
        "train_sha256": np.array(M.TRAIN_SHA256),
        "items_sha256": np.array(M.ITEMS_SHA256),
        "embedding_sha256": np.array(M.EMBEDDING_SHA256),
        "seed": np.array(int(M.SEED), dtype=np.int64),
        "coord_dim": np.array(int(M.COORD_DIM), dtype=np.int64),
        "second_order": np.array(float(M.SECOND_ORDER), dtype=np.float64),
        "fusion_epochs": np.array(int(epochs_value), dtype=np.int64),
        "fusion_batch_size": np.array(int(batch_value), dtype=np.int64),
        "event_count": np.array(int(event_count_value), dtype=np.int64),
        "catalog_size": np.array(int(len(catalog_ids)), dtype=np.int64),
        "curvature": np.array(1.0, dtype=np.float64),
        "temperature": np.array(1.0, dtype=np.float64),
        "geometry": np.array(_geometry_for_spec(canonical_spec)),
        "relation_supervision": np.array(
            bool(_has_relation_supervision(canonical_spec))
        ),
    }
    save_npz_deterministic(target_path, arrays_out)
    valid_coords = coords[valid]
    norms = np.linalg.norm(valid_coords, axis=1)
    covariance = np.cov(valid_coords, rowvar=False, bias=True)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0.0)
    eigenvalue_sum = max(float(eigenvalues.sum()), 1e-30)
    effective_rank = float(
        (eigenvalues.sum() ** 2)
        / max(float((eigenvalues ** 2).sum()), 1e-30)
    )
    coordinates = {
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "mean_pairwise_cos": float(
            np.linalg.norm(valid_coords.mean(axis=0)) ** 2
            / max(float(np.mean(norms ** 2)), 1e-30)
        ),
        "effective_rank": effective_rank,
        "top1_variance_fraction": float(eigenvalues[0] / eigenvalue_sum),
    }
    stats = {
        "schema": "genrec.stage5.target_stats/1",
        "spec": spec,
        "canonical_spec": canonical_spec,
        "target_path": str(target_path),
        "content_digest": digest,
        "header": header,
        "fusion": fusion_stats,
        "coordinates": coordinates,
        "coverage": float(valid.mean()),
        "device": device_value,
        "lr": lr_value,
        "weight_decay": weight_decay_value,
        "candidate_weight_decay": candidate_weight_decay_value,
        "candidate_weight_used": candidate_weight is not None,
        "geometry": _geometry_for_spec(canonical_spec),
        "attention": attention_value,
        "relation_supervision": relation_supervision_value,
        "canonical_views_contract": {
            "schema": contract["schema"],
            "cache_path": contract.get("cache_path"),
            "cache_file_sha256": contract.get("cache_file_sha256"),
            "view_sha256": {
                CACHE_KEY_BY_VIEW[name]: contract["arrays"][
                    CACHE_KEY_BY_VIEW[name]
                ]["sha256"]
                for name in view_names
            },
        },
    }
    _write_json(stats_path, stats)
    return {
        "schema": "genrec.stage5.target_build/1",
        "spec": spec,
        "canonical_spec": canonical_spec,
        "target_path": str(target_path),
        "stats_path": str(stats_path),
        "target_sha256": sha256_file(target_path),
        "content_digest": digest,
        "header": header,
        "arrays": {
            key: array_fingerprint(value) for key, value in arrays_out.items()
        },
        "canonical_views": contract,
        "fusion": fusion_stats,
        "coordinates": coordinates,
        "coverage": float(valid.mean()),
        "device": device_value,
        "candidate_weight_used": candidate_weight is not None,
        "candidate_weight_decay": candidate_weight_decay_value,
        "geometry": _geometry_for_spec(canonical_spec),
        "attention": attention_value,
        "relation_supervision": relation_supervision_value,
        "deterministic_env": dict(DETERMINISTIC_ENV),
    }


def verify_target_payload(payload: dict) -> dict:
    target_path = Path(payload["target_path"])
    stats_path = Path(payload["stats_path"])
    manifest_path = Path(payload["manifest_path"])
    if not target_path.is_file():
        raise FileNotFoundError(f"Stage5: target missing: {target_path}")
    if not stats_path.is_file():
        raise FileNotFoundError(f"Stage5: stats missing: {stats_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage5: manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != "genrec.stage5.target_manifest/1":
        raise RuntimeError("Stage5: invalid target manifest schema")
    cache_path = payload.get("cache_path")
    metadata_path = payload.get("metadata_path")
    if cache_path and metadata_path:
        _arrays, current_contract = verify_views_contract(
            Path(cache_path), Path(metadata_path)
        )
        if current_contract != manifest.get("canonical_views"):
            raise RuntimeError(
                "Stage5: manifest canonical_views contract disagrees with current cache"
            )
    target_sha = sha256_file(target_path)
    if target_sha != manifest["target"]["sha256"]:
        raise RuntimeError(
            "Stage5: target file sha256 mismatch: "
            f"expected={manifest['target']['sha256']} actual={target_sha}"
        )
    stats_sha = sha256_file(stats_path)
    if stats_sha != manifest["stats"]["sha256"]:
        raise RuntimeError(
            "Stage5: stats file sha256 mismatch: "
            f"expected={manifest['stats']['sha256']} actual={stats_sha}"
        )
    expected_arrays = manifest["target"]["arrays"]
    with np.load(target_path, allow_pickle=False) as loaded:
        actual_keys = set(loaded.files)
        if actual_keys != set(expected_arrays):
            raise RuntimeError(
                "Stage5: target array set mismatch: "
                f"expected={sorted(expected_arrays)} actual={sorted(actual_keys)}"
            )
        actual_arrays = {
            key: array_fingerprint(loaded[key]) for key in sorted(actual_keys)
        }
        if actual_arrays != expected_arrays:
            raise RuntimeError("Stage5: target array fingerprints mismatch")
        coords = np.asarray(loaded["coords"], dtype=np.float32)
        valid = np.asarray(loaded["valid"], dtype=np.uint8)
        item_ids = np.asarray(loaded["item_ids"], dtype=np.int64)
        embedded_digest = str(np.asarray(loaded["content_digest"]).item())
    header = manifest["target"].get("header")
    if not isinstance(header, dict):
        raise RuntimeError("Stage5: manifest target header missing")
    recomputed_digest = M.compute_target_digest(coords, valid, item_ids, header)
    if recomputed_digest != embedded_digest:
        raise RuntimeError(
            "Stage5: target content_digest mismatch: "
            f"embedded={embedded_digest} recomputed={recomputed_digest}"
        )
    if recomputed_digest != manifest["target"].get("content_digest"):
        raise RuntimeError("Stage5: manifest content_digest mismatch")
    return {
        "schema": "genrec.stage5.target_verify/1",
        "verified": True,
        "target_path": str(target_path),
        "manifest_path": str(manifest_path),
        "target_sha256": target_sha,
        "stats_sha256": stats_sha,
        "content_digest": recomputed_digest,
        "arrays": actual_arrays,
    }


def compare_targets_payload(payload: dict) -> dict:
    left_path = Path(payload["left"])
    right_path = Path(payload["right"])
    for label, path in (("left", left_path), ("right", right_path)):
        if not path.is_file():
            raise FileNotFoundError(f"Stage5: {label} target missing: {path}")
    required = ("coords", "valid", "item_ids")
    keys: dict[str, dict] = {}
    with np.load(left_path, allow_pickle=False) as left, np.load(
        right_path, allow_pickle=False
    ) as right:
        for key in required:
            if key not in left.files or key not in right.files:
                raise RuntimeError(f"Stage5: target lacks required array {key}")
            left_array = np.asarray(left[key])
            right_array = np.asarray(right[key])
            same_dtype = left_array.dtype == right_array.dtype
            same_shape = left_array.shape == right_array.shape
            byte_equal = bool(
                same_dtype
                and same_shape
                and np.ascontiguousarray(left_array).tobytes()
                == np.ascontiguousarray(right_array).tobytes()
            )
            entry = {
                "exact_equal": byte_equal,
                "same_dtype": bool(same_dtype),
                "same_shape": bool(same_shape),
                "left_shape": list(left_array.shape),
                "right_shape": list(right_array.shape),
                "left_dtype": left_array.dtype.str,
                "right_dtype": right_array.dtype.str,
            }
            if key == "coords" and same_shape and same_dtype:
                delta = np.abs(
                    left_array.astype(np.float64) - right_array.astype(np.float64)
                )
                entry["different_elements"] = int((left_array != right_array).sum())
                entry["max_abs_diff"] = float(delta.max(initial=0.0))
            keys[key] = entry
        left_digest = (
            str(np.asarray(left["content_digest"]).item())
            if "content_digest" in left.files
            else None
        )
        right_digest = (
            str(np.asarray(right["content_digest"]).item())
            if "content_digest" in right.files
            else None
        )
    bitwise_equal = all(item["exact_equal"] for item in keys.values())
    return {
        "schema": "genrec.stage5.target_compare/1",
        "left": str(left_path),
        "right": str(right_path),
        "left_sha256": sha256_file(left_path),
        "right_sha256": sha256_file(right_path),
        "left_content_digest": left_digest,
        "right_content_digest": right_digest,
        "content_digest_equal": bool(
            left_digest is not None and left_digest == right_digest
        ),
        "bitwise_equal": bool(bitwise_equal),
        "keys": keys,
    }


def canonical_views_payload(payload: dict) -> dict:
    cache_path = Path(payload["cache_path"])
    metadata_path = Path(payload["metadata_path"])
    _arrays, contract = verify_views_contract(cache_path, metadata_path)
    return {
        **contract,
        "schema": "genrec.stage5.canonical_views/1",
        "verified": True,
        "cache_path": str(cache_path),
        "metadata_path": str(metadata_path),
    }


def build_payload(payload: dict) -> dict:
    return generate_target_from_repo(
        Path(payload["repo"]),
        Path(payload["cache_path"]),
        Path(payload["metadata_path"]),
        Path(payload["target_path"]),
        Path(payload["stats_path"]),
        spec=str(payload.get("spec") or "A"),
    )


def main() -> None:
    try:
        request = json.loads(sys.stdin.read())
        command = request.get("command")
        payload = request.get("payload") or {}
        if command == "build":
            result = build_payload(payload)
        elif command == "verify":
            result = verify_target_payload(payload)
        elif command == "compare":
            result = compare_targets_payload(payload)
        elif command == "canonical_views":
            result = canonical_views_payload(payload)
        else:
            raise ValueError(f"unknown Stage5 worker command: {command!r}")
        sys.stdout.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
        sys.stdout.flush()
    except Exception as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
        raise


if __name__ == "__main__":
    main()
