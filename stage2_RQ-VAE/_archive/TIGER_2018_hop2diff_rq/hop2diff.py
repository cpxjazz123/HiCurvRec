"""Issue #369: coarse-code two-hop diffusion matching.

The frozen training transitions are aggregated into an undirected transition graph
(per-user longest history plus its target, self-loops removed). A finite graph
diffusion ``P + 0.5 * P^2`` with ``P = D^{-1} A`` defines a per-anchor neighbourhood;
the anchor is removed, the largest 32 entries are kept with ``item_id`` tie-break and
renormalised into a target distribution.

The supervision matches the first-level coarse-code soft assignment to that
distribution: ``q = softmax(-d / 0.2)`` over the existing first-layer codebook, and
``KL(p || p_hat)`` with ``p_hat`` the renormalised ``q_i . q_j`` over the same support.
Only the distribution is supervised; the public hard assignment, Sinkhorn rule,
residual reconstruction, code length and export stay unchanged.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

PAD = -1
TOP_K = 32
SECOND_ORDER_WEIGHT = 0.5
TEMPERATURE = 0.2
DENOM_EPS = 1e-12
TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
ITEMS_SHA256 = "bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5"
GRAPH_SHA256 = "84282ee1eb1ffe697ea936521344737516a2f3e8d385610150d2013a6027513e"
TARGETS_DIGEST = "396e658bd3062f8bbde87e5c97f76199d264c668cce9ffab7877114265377b41"
TARGETS_REL = ("results", "research", "issue369", "hop2diff_targets.npz")


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def transition_edges(sequences, n_items: int) -> np.ndarray:
    """Undirected adjacent-transition counts, sorted ``(min_id, max_id, count)``."""
    counts: dict[tuple[int, int], int] = {}
    for sequence in sequences:
        values = [int(value) for value in sequence]
        for left, right in zip(values[:-1], values[1:]):
            if not (0 <= left < n_items and 0 <= right < n_items):
                raise ValueError("transition item id outside the item table")
            if left == right:
                continue
            key = (min(left, right), max(left, right))
            counts[key] = counts.get(key, 0) + 1
    return np.asarray(
        [[left, right, counts[(left, right)]] for left, right in sorted(counts)],
        dtype="<i8",
    )


def graph_digest(edges: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(edges, dtype="<i8").tobytes()).hexdigest()


def targets_digest(anchor_ids: np.ndarray, support_ids: np.ndarray,
                   target_probs: np.ndarray, item_ids: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in (anchor_ids, support_ids, target_probs, item_ids):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def diffusion_targets(edges: np.ndarray, n_items: int, top_k: int = TOP_K,
                      second: float = SECOND_ORDER_WEIGHT):
    """Build per-anchor support and target probabilities from the frozen edge table."""
    links: list[dict[int, float]] = [dict() for _ in range(n_items)]
    for left, right, weight in edges.tolist():
        links[left][right] = float(weight)
        links[right][left] = float(weight)
    degree = np.asarray([sum(row.values()) for row in links], dtype=np.float64)
    anchors = [item for item in range(n_items) if degree[item] > 0]
    support_ids = np.full((len(anchors), top_k), PAD, dtype="<i8")
    target_probs = np.zeros((len(anchors), top_k), dtype="<f4")
    for row, anchor in enumerate(anchors):
        p_row = {item: weight / degree[anchor] for item, weight in links[anchor].items()}
        score: dict[int, float] = dict(p_row)
        for middle, p_weight in p_row.items():
            for item, raw in links[middle].items():
                score[item] = score.get(item, 0.0) + second * p_weight * raw / degree[middle]
        score.pop(anchor, None)
        ranked = [(item, weight) for item, weight in score.items() if weight > 0.0]
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        ranked = ranked[:top_k]
        total = sum(weight for _, weight in ranked)
        if not ranked or total <= 0.0:
            continue
        support_ids[row, : len(ranked)] = [item for item, _ in ranked]
        target_probs[row, : len(ranked)] = [weight / total for _, weight in ranked]
    return np.asarray(anchors, dtype="<i8"), support_ids, target_probs


def build_targets(sequences, n_items: int):
    edges = transition_edges(sequences, n_items)
    anchor_ids, support_ids, target_probs = diffusion_targets(edges, n_items)
    item_ids = np.arange(n_items, dtype="<i8")
    return {
        "edges": edges,
        "anchor_ids": anchor_ids,
        "support_ids": support_ids,
        "target_probs": target_probs,
        "item_ids": item_ids,
        "graph_sha256": graph_digest(edges),
        "content_digest": targets_digest(anchor_ids, support_ids, target_probs, item_ids),
    }


class TwoHopTargets:
    """Load and verify the hash-bound target table; never fall back silently."""

    def __init__(self, root: Path | str | None = None, expected_digest: str | None = TARGETS_DIGEST,
                 path: Path | str | None = None):
        root = Path(root) if root is not None else repo_root()
        self.path = Path(path) if path is not None else root.joinpath(*TARGETS_REL)
        if not self.path.is_file():
            raise FileNotFoundError("missing two-hop target table: " + str(self.path))
        with np.load(self.path, allow_pickle=False) as data:
            required = {"anchor_ids", "support_ids", "target_probs", "item_ids",
                        "train_sha256", "items_sha256", "graph_sha256", "content_digest"}
            missing = required.difference(data.files)
            if missing:
                raise ValueError("target table lacks " + ", ".join(sorted(missing)))
            anchor_ids = np.asarray(data["anchor_ids"], dtype="<i8")
            support_ids = np.asarray(data["support_ids"], dtype="<i8")
            target_probs = np.asarray(data["target_probs"], dtype="<f4")
            item_ids = np.asarray(data["item_ids"], dtype="<i8")
            train_sha = str(data["train_sha256"].item())
            items_sha = str(data["items_sha256"].item())
            graph_sha = str(data["graph_sha256"].item())
            embedded = str(data["content_digest"].item())
        if train_sha != TRAIN_SHA256:
            raise ValueError("target table was built from a different training parquet")
        if items_sha != ITEMS_SHA256:
            raise ValueError("target table was built from a different item table")
        if graph_sha != GRAPH_SHA256:
            raise ValueError("target table was built from a different transition graph")
        if not np.array_equal(np.sort(item_ids), np.arange(len(item_ids), dtype="<i8")):
            raise ValueError("item mapping is not the frozen contiguous index")
        if support_ids.shape != target_probs.shape or support_ids.ndim != 2:
            raise ValueError("support/probability shapes disagree")
        if np.any(support_ids < PAD) or np.any(support_ids >= len(item_ids)):
            raise ValueError("support item outside the frozen item index")
        sums = target_probs.sum(axis=1)
        if not np.allclose(sums, 1.0, atol=1e-6):
            raise ValueError("a target row is not a distribution")
        digest = targets_digest(anchor_ids, support_ids, target_probs, item_ids)
        if embedded != digest:
            raise ValueError("target table content digest is not self-consistent")
        if expected_digest is not None and digest != expected_digest:
            raise ValueError("target table does not match the frozen digest")
        self.anchor_ids = torch.from_numpy(anchor_ids.astype(np.int64))
        self.support_ids = torch.from_numpy(support_ids.astype(np.int64))
        self.target_probs = torch.from_numpy(target_probs.astype(np.float32))
        self.index = torch.full((len(item_ids),), -1, dtype=torch.long)
        self.index[self.anchor_ids] = torch.arange(len(self.anchor_ids), dtype=torch.long)

    def batch(self, anchor_ids: torch.Tensor):
        anchors = anchor_ids.detach().to("cpu", dtype=torch.long)
        rows = self.index[anchors]
        valid_anchor = rows >= 0
        gather = rows.clamp_min(0)
        support = self.support_ids[gather]
        probs = self.target_probs[gather]
        mask = (support >= 0) & valid_anchor[:, None]
        return support, probs, mask, valid_anchor


def coarse_soft_assignment(codebook: torch.Tensor, latent: torch.Tensor,
                           temperature: float = TEMPERATURE) -> torch.Tensor:
    """``softmax(-d / 0.2)`` over the existing first-layer codebook."""
    distances = (
        latent.pow(2).sum(1, keepdim=True)
        - 2.0 * latent @ codebook.t()
        + codebook.pow(2).sum(1, keepdim=True).t()
    )
    return torch.softmax(-distances / float(temperature), dim=1)


def diffusion_kl(q_anchor: torch.Tensor, q_support: torch.Tensor,
                 target_probs: torch.Tensor, mask: torch.Tensor,
                 eps: float = DENOM_EPS):
    """KL(target || model) over each anchor's support; masked padding contributes zero."""
    dots = (q_support * q_anchor.unsqueeze(1)).sum(dim=-1).masked_fill(~mask, 0.0)
    denom = dots.sum(dim=1, keepdim=True)
    p_hat = dots / denom.clamp_min(eps)
    tiny = torch.finfo(target_probs.dtype).tiny
    log_target = torch.log(target_probs.clamp_min(tiny))
    log_model = torch.log(p_hat.clamp_min(tiny))
    terms = torch.where(mask & (target_probs > 0),
                        target_probs * (log_target - log_model),
                        torch.zeros_like(target_probs))
    row_loss = terms.sum(dim=1)
    valid = mask.any(dim=1) & (denom.squeeze(1) > eps)
    loss = row_loss[valid].mean() if bool(valid.any()) else q_anchor.sum() * 0.0
    with torch.no_grad():
        confidence = q_anchor.max(dim=1).values.mean()
        entropy = -(q_anchor.clamp_min(tiny) * q_anchor.clamp_min(tiny).log()).sum(dim=1)
        stats = {
            "twohop_kl": float(loss.detach()),
            "l1_soft_conf": float(confidence),
            "l1_soft_perplexity": float(entropy.exp().mean()),
            "l1_argmax_unique": int(q_anchor.argmax(dim=1).unique().numel()),
            "twohop_valid_rows": int(valid.sum()),
        }
    return loss, stats


class TwoHopDiffusion:
    """Trainer-side wiring: verify targets once, encode anchor + support, return the KL."""

    def __init__(self, root: Path | str, embeddings: torch.Tensor, device: torch.device):
        self.targets = TwoHopTargets(root)
        self.embeddings = embeddings.to(device)
        self.device = device

    def loss(self, raw_module, anchor_ids: torch.Tensor, weight: float = 1.0):
        if float(weight) <= 0.0:
            return self.embeddings.sum() * 0.0, {
                "twohop_kl": 0.0, "l1_soft_conf": 0.0, "l1_soft_perplexity": 0.0,
                "l1_argmax_unique": 0, "twohop_valid_rows": 0,
            }
        support, probs, mask, valid_anchor = self.targets.batch(anchor_ids)
        if not bool(valid_anchor.any()):
            anchor_zero = next(raw_module.parameters()).sum() * 0.0
            return anchor_zero, {
                "twohop_kl": 0.0, "l1_soft_conf": 0.0, "l1_soft_perplexity": 0.0,
                "l1_argmax_unique": 0, "twohop_valid_rows": 0,
            }
        # Issue #370: filter anchors, support, targets and mask with the same valid
        # index so a mixed batch of isolated and non-isolated anchors keeps its rows.
        valid_anchor = valid_anchor.to(self.device)
        anchors = anchor_ids.to(self.device)[valid_anchor]
        support = support.to(self.device)[valid_anchor]
        probs = probs.to(self.device)[valid_anchor]
        mask = mask.to(self.device)[valid_anchor]
        batch, width = support.shape
        anchor_embedding = self.embeddings[anchors]
        support_embedding = self.embeddings[support.clamp_min(0).reshape(-1)]
        latent_anchor = raw_module.encoder(anchor_embedding)
        latent_support = raw_module.encoder(support_embedding)
        codebook = raw_module.rq.vq_layers[0].get_code_embs()
        q_anchor = coarse_soft_assignment(codebook, latent_anchor)
        q_support = coarse_soft_assignment(codebook, latent_support).view(batch, width, -1)
        return diffusion_kl(q_anchor, q_support, probs, mask)
