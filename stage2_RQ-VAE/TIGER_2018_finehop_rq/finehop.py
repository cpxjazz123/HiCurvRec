"""Issue #376: prefix-conditioned item-graph diffusion into RQ-VAE fine codes.

The frozen transition graph (same construction as #369) is expanded to a **full sparse**
diffusion support ``P + 0.5 P²``. At every auxiliary loss, the current public hard
quantizer defines the ancestor prefix; the full support is filtered to items sharing
that prefix **before** the top-32 truncation. The L2/L3 soft code distributions
``q = softmax(-d/0.2)`` are aligned to the filtered graph distribution with
``KL(p_graph || p_hat)``. The public hard assignment, Sinkhorn cost, SID length and
export are untouched.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

PAD = -1
TOP_K = 32
TEMPERATURE = 0.2
DENOM_EPS = 1e-12
SECOND_ORDER = 0.5
TRAIN_SHA256 = "813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790"
ITEMS_SHA256 = "bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5"
GRAPH_SHA256 = "84282ee1eb1ffe697ea936521344737516a2f3e8d385610150d2013a6027513e"
SUPPORT_DIGEST = "046dc1c881bba5bbe2bd80d26e90f6dc34150894240f74d35bf3c5976c1ff979"  # set by the builder; loader rejects a mismatch
SUPPORT_REL = ("results", "research", "issue376", "full_support.npz")


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("repository root not found above " + str(here))


def transition_edges(sequences, n_items: int) -> np.ndarray:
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
    return np.asarray([[left, right, counts[(left, right)]] for left, right in sorted(counts)],
                      dtype="<i8")


def graph_digest(edges: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(edges, dtype="<i8").tobytes()).hexdigest()


def full_support(edges: np.ndarray, n_items: int):
    """CSR of the complete positive ``P + 0.5 P²`` support (anchor removed)."""
    links: list[dict[int, float]] = [dict() for _ in range(n_items)]
    for left, right, weight in edges.tolist():
        links[left][right] = float(weight)
        links[right][left] = float(weight)
    degree = np.asarray([sum(row.values()) for row in links], dtype=np.float64)
    indptr = np.zeros(n_items + 1, dtype=np.int64)
    indices: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for anchor in range(n_items):
        if degree[anchor] <= 0:
            indptr[anchor + 1] = indptr[anchor]
            continue
        p_row = {item: weight / degree[anchor] for item, weight in links[anchor].items()}
        score: dict[int, float] = dict(p_row)
        for middle, p_weight in p_row.items():
            for item, raw in links[middle].items():
                score[item] = score.get(item, 0.0) + SECOND_ORDER * p_weight * raw / degree[middle]
        score.pop(anchor, None)
        items = sorted(item for item, weight in score.items() if weight > 0.0)
        ids = np.asarray(items, dtype="<i4")
        values = np.asarray([score[item] for item in items], dtype="<f4")
        indices.append(ids)
        weights.append(values)
        indptr[anchor + 1] = indptr[anchor] + len(ids)
    return indptr, (np.concatenate(indices) if indices else np.zeros(0, dtype="<i4")), (
        np.concatenate(weights) if weights else np.zeros(0, dtype="<f4"))


def support_digest(indptr, indices, weights, item_ids) -> str:
    digest = hashlib.sha256()
    for array in (indptr, indices, weights.astype("<f4"), item_ids.astype("<i8")):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


class FullSupport:
    def __init__(self, root: Path | str | None = None, expected_digest: str | None = SUPPORT_DIGEST,
                 path: Path | str | None = None):
        root = Path(root) if root is not None else repo_root()
        self.path = Path(path) if path is not None else root.joinpath(*SUPPORT_REL)
        if not self.path.is_file():
            raise FileNotFoundError("missing full diffusion support: " + str(self.path))
        with np.load(self.path, allow_pickle=False) as data:
            required = {"indptr", "indices", "weights", "item_ids", "train_sha256",
                        "items_sha256", "graph_sha256", "content_digest"}
            missing = required.difference(data.files)
            if missing:
                raise ValueError("support table lacks " + ", ".join(sorted(missing)))
            indptr = np.asarray(data["indptr"], dtype="<i8")
            indices = np.asarray(data["indices"], dtype="<i4")
            weights = np.asarray(data["weights"], dtype="<f4")
            item_ids = np.asarray(data["item_ids"], dtype="<i8")
            train_sha = str(data["train_sha256"].item())
            items_sha = str(data["items_sha256"].item())
            graph_sha = str(data["graph_sha256"].item())
            embedded = str(data["content_digest"].item())
        if train_sha != TRAIN_SHA256 or items_sha != ITEMS_SHA256 or graph_sha != GRAPH_SHA256:
            raise ValueError("full support was built from different frozen inputs")
        if not np.array_equal(np.sort(item_ids), np.arange(len(item_ids), dtype="<i8")):
            raise ValueError("item mapping is not the frozen contiguous index")
        if indptr.shape[0] != len(item_ids) + 1 or indptr[-1] != len(indices) or len(indices) != len(weights):
            raise ValueError("full support CSR shape mismatch")
        if np.any(indices < 0) or np.any(indices >= len(item_ids)) or np.any(weights <= 0):
            raise ValueError("full support contains an invalid entry")
        digest = support_digest(indptr, indices, weights, item_ids)
        if embedded != digest:
            raise ValueError("full support content digest is not self-consistent")
        if expected_digest is not None and digest != expected_digest:
            raise ValueError("full support does not match the frozen digest")
        self.indptr = indptr
        self.indices = indices
        self.weights = weights
        self.item_ids = item_ids
        self.digest = digest


def coarse_soft_assignment(codebook: torch.Tensor, latent: torch.Tensor,
                           temperature: float = TEMPERATURE) -> torch.Tensor:
    distances = (latent.pow(2).sum(1, keepdim=True) - 2.0 * latent @ codebook.t()
                 + codebook.pow(2).sum(1, keepdim=True).t())
    return torch.softmax(-distances / float(temperature), dim=1)


def diffusion_kl(q_anchor: torch.Tensor, q_support: torch.Tensor, target_probs: torch.Tensor,
                 mask: torch.Tensor, eps: float = DENOM_EPS):
    dots = (q_support * q_anchor.unsqueeze(1)).sum(dim=-1).masked_fill(~mask, 0.0)
    denom = dots.sum(dim=1, keepdim=True)
    p_hat = dots / denom.clamp_min(eps)
    tiny = torch.finfo(target_probs.dtype).tiny
    terms = torch.where(mask & (target_probs > 0),
                        target_probs * (torch.log(target_probs.clamp_min(tiny))
                                        - torch.log(p_hat.clamp_min(tiny))),
                        torch.zeros_like(target_probs))
    row_loss = terms.sum(dim=1)
    valid = mask.any(dim=1) & (denom.squeeze(1) > eps)
    loss = row_loss[valid].mean() if bool(valid.any()) else q_anchor.sum() * 0.0
    return loss, valid


class PrefixDiffusion:
    def __init__(self, root: Path | str, embeddings: torch.Tensor, device: torch.device,
                 support_path: Path | str | None = None,
                 support_digest: str | None = SUPPORT_DIGEST):
        self.support = FullSupport(root, expected_digest=support_digest, path=support_path)
        self.embeddings = embeddings.to(device)
        self.device = device

    def _filtered_support(self, anchors: np.ndarray, h1: np.ndarray, h2: np.ndarray, level: int):
        rows = len(anchors)
        ids_out = np.full((rows, TOP_K), PAD, dtype=np.int64)
        probs_out = np.zeros((rows, TOP_K), dtype=np.float32)
        mask_out = np.zeros((rows, TOP_K), dtype=bool)
        ptr = self.support.indptr
        idx = self.support.indices
        wgt = self.support.weights
        for row, anchor in enumerate(anchors):
            start, end = int(ptr[anchor]), int(ptr[anchor + 1])
            ids = idx[start:end]
            weights = wgt[start:end]
            same = h1[ids] == h1[anchor]
            if level == 3:
                same &= h2[ids] == h2[anchor]
            ids = ids[same]
            weights = weights[same]
            keep = ids != anchor
            ids = ids[keep]
            weights = weights[keep]
            if len(ids) < 2:
                continue
            order = np.lexsort((ids, -weights))[:TOP_K]
            chosen = ids[order]
            chosen_w = weights[order].astype(np.float64)
            total = chosen_w.sum()
            if total <= 0.0:
                continue
            width = len(chosen)
            ids_out[row, :width] = chosen
            probs_out[row, :width] = chosen_w / total
            mask_out[row, :width] = True
        return (torch.from_numpy(ids_out), torch.from_numpy(probs_out),
                torch.from_numpy(mask_out))

    def loss(self, raw_module, anchor_ids: torch.Tensor, weight: float = 1.0):
        zero_stats = {"finehop_loss": 0.0, "l2_valid": 0, "l3_valid": 0,
                      "l2_kl": 0.0, "l3_kl": 0.0}
        if float(weight) <= 0.0:
            return self.embeddings.sum() * 0.0, zero_stats
        z_all = raw_module.encoder(self.embeddings)
        with torch.no_grad():
            # Issue #377: use the public hard-assignment path, not a private argmin.
            # The frozen RQLayer enables Sinkhorn only on the last level; L1/L2 are
            # argmin under ``infer_use_sk=False``. The forward is read-only and the
            # DDP unused-code reduce is skipped, so no quantizer state is updated.
            layers = list(raw_module.rq.vq_layers)
            old_skip = [getattr(layer, "_skip_ddp_reduce", False) for layer in layers]
            for layer in layers:
                layer._skip_ddp_reduce = True
            try:
                _, _, _, tokens = raw_module.rq(z_all.detach(), infer_use_sk=False)
            finally:
                for layer, previous in zip(layers, old_skip):
                    layer._skip_ddp_reduce = previous
            h1 = tokens[:, 0]
            h2 = tokens[:, 1]
            layer1, layer2 = layers[0], layers[1]
            q1 = layer1.embed_code(h1)
            q2 = layer2.embed_code(h2)
        residual2 = z_all - q1.detach()
        residual3 = z_all - q1 - q2
        anchors = anchor_ids.detach().to("cpu", dtype=torch.long).numpy()
        h1_cpu = h1.cpu().numpy()
        h2_cpu = h2.cpu().numpy()
        losses = []
        stats = {"finehop_loss": 0.0, "l2_valid": 0, "l3_valid": 0,
                 "l2_kl": 0.0, "l3_kl": 0.0}
        for level, residual, vq_layer in ((2, residual2, layer2), (3, residual3, raw_module.rq.vq_layers[2])):
            sup, probs, mask = self._filtered_support(anchors, h1_cpu, h2_cpu, level)
            sup = sup.to(self.device)
            probs = probs.to(self.device)
            mask = mask.to(self.device)
            q = coarse_soft_assignment(vq_layer.get_code_embs(), residual)
            qa = q[anchor_ids.to(self.device)]
            qs = q[sup.clamp_min(0)]
            loss, valid = diffusion_kl(qa, qs, probs, mask)
            count = int(valid.sum())
            value = float(loss.detach())
            stats[f"l{level}_valid"] = count
            stats[f"l{level}_kl"] = value
            if count > 0:
                losses.append(loss)
        if not losses:
            return next(raw_module.parameters()).sum() * 0.0, stats
        total = torch.stack(losses).mean()
        stats["finehop_loss"] = float(total.detach())
        return total, stats
