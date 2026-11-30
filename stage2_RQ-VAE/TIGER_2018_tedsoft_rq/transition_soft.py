"""Issue #344: directed soft next-item transition distillation on the quantized representation.

The frozen beh_rq binary contrast is replaced by a soft cross-entropy against the smoothed directed
adjacent-event counts.  The student side is the existing differentiable proxy of the quantized
representation (``_residuals_with_trace``, whose STE flows into the codebook embeddings); the logits
come from independent source/target projections (the asymmetry makes the same pair score differently
in the two directions).  The head is training-only; inference and SID export are untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHA = 0.01
TEMPERATURE = 0.07
HEAD_DIM = 32
TOP_K_DENOM = 512
DATA_FILE = ("results", "research", "issue344", "transitions_344.npz")


class SoftTransitionHead(nn.Module):
    """Independent source/target projections: logits(a, y) = (W_s r_a) . (W_t r_y) / tau."""

    def __init__(self, dim: int = HEAD_DIM):
        super().__init__()
        self.src = nn.Linear(int(dim), HEAD_DIM, bias=False)
        self.tgt = nn.Linear(int(dim), HEAD_DIM, bias=False)
        nn.init.xavier_normal_(self.src.weight)
        nn.init.xavier_normal_(self.tgt.weight)

    def forward(self, source: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        return (self.src(source) @ self.tgt(candidates).transpose(-1, -2)) / TEMPERATURE


class SoftTransition:
    """The frozen counts/candidates and the soft-target loss."""

    def __init__(self, repo_root: Path, device: torch.device, top_k: int = TOP_K_DENOM,
                 alpha: float = ALPHA):
        path = Path(repo_root).joinpath(*DATA_FILE)
        if not path.is_file():
            raise FileNotFoundError("missing the frozen #344 transitions: %s" % path)
        data = np.load(path)
        self.anchors = data["anchors"].astype(np.int64)
        self.succ = data["succ_flat"].astype(np.int64)
        self.cnt = data["cnt_flat"].astype(np.int64)
        self.offsets = data["offsets"].astype(np.int64)
        self.denom = torch.from_numpy(data["denom"].astype(np.int64)[:top_k]).to(device)
        self.heldout = data["heldout"].astype(np.int64)
        self.alpha = float(alpha)
        self.device = device
        self.position = {int(a): i for i, a in enumerate(self.anchors)}
        self.last = {"retained_mass": 1.0, "coverage": 1.0, "smoothing_share": 0.0,
                     "candidates": 0, "loss": 0.0, "zero_mass": 0}

    def candidate_items(self, target_ids: torch.Tensor) -> torch.Tensor:
        return torch.unique(torch.cat([target_ids.reshape(-1).to(self.device), self.denom]))

    def target_distribution(self, source_ids: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """q [B, |C|]: (count + alpha) / Z over the candidate set, per anchor."""
        b = int(source_ids.shape[0])
        c = int(candidates.shape[0])
        q = np.full((b, c), self.alpha, dtype=np.float32)
        pos = {int(y): j for j, y in enumerate(candidates.detach().cpu().tolist())}
        retained = np.zeros(b, dtype=np.float64)
        total = np.zeros(b, dtype=np.float64)
        covered = 0
        zero_mass = 0
        for i, a in enumerate(source_ids.detach().cpu().tolist()):
            row = self.position.get(int(a))
            if row is None:
                total[i] = 0.0
                continue
            y = self.succ[self.offsets[row]:self.offsets[row + 1]]
            cnt = self.cnt[self.offsets[row]:self.offsets[row + 1]]
            total[i] = float(cnt.sum())
            hit = 0
            for yy, cc in zip(y.tolist(), cnt.tolist()):
                j = pos.get(int(yy))
                if j is not None:
                    q[i, j] += float(cc)
                    retained[i] += float(cc)
                    hit += 1
            if hit == len(y):
                covered += 1
            if total[i] > 0 and retained[i] == 0:
                zero_mass += 1
        q = q / q.sum(axis=1, keepdims=True)
        self.last = {"retained_mass": float((retained.sum() / total.sum()) if total.sum() > 0 else 1.0),
                     "coverage": float(covered / max(1, b)),
                     "smoothing_share": float((self.alpha * c) / max(1e-12, (retained.sum() + self.alpha * c * b))),
                     "candidates": int(c), "zero_mass": int(zero_mass), "loss": 0.0}
        return torch.from_numpy(q).to(self.device)

    def loss(self, raw_module, all_embeddings: torch.Tensor, source_ids: torch.Tensor,
             target_ids: torch.Tensor, head: SoftTransitionHead) -> torch.Tensor:
        candidates = self.candidate_items(target_ids)
        q = self.target_distribution(source_ids, candidates)
        from train_rqvae import _residuals_with_trace  # the baseline's quantized proxy
        src = _residuals_with_trace(raw_module, all_embeddings[source_ids.reshape(-1).cpu()].to(self.device))
        cand = _residuals_with_trace(raw_module, all_embeddings[candidates.cpu()].to(self.device))
        losses = []
        for level in range(src.shape[0]):
            logits = head(src[level], cand[level])
            losses.append(-(q * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean())
        loss = torch.stack(losses).mean()
        self.last["loss"] = float(loss.detach())
        return loss
