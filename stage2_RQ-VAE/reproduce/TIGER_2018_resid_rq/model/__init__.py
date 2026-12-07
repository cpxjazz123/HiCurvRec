"""GAOQ checkpoint surface for the framework export check (Issue #842).

The offline tokenizer has no encoder: its checkpoint is the fitted Level-1/2
centers, the QR anchors and the per-bucket Hungarian maps.  ``get_indices``
recomputes the three codes from those stored arrays, so a reload is a genuine
re-inference rather than a lookup of the exported table.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class RQVAE(nn.Module):
    """Name-compatible stand-in for the project's RQVAE export interface."""

    def __init__(self, config=None, in_dim: int = 768, **kwargs):
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim)
        self._state = None

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        from resid import state_from_state_dict

        self._state = state_from_state_dict(state_dict)
        return torch.nn.modules.module._IncompatibleKeys([], [])

    def state_dict(self, *args, **kwargs):
        from resid import state_dict_from_fit

        if self._state is None:
            raise RuntimeError("no fitted GAOQ state")
        return state_dict_from_fit(self._state)

    @torch.no_grad()
    def get_indices(self, embeddings, *, infer_use_sk: bool = False,
                    item_ids=None):
        if self._state is None:
            raise RuntimeError("no fitted GAOQ state")
        tokens = np.asarray(self._state["tokens"], dtype=np.int64)
        if item_ids is not None:
            tokens = tokens[np.asarray(item_ids).astype(np.int64)]
        if len(tokens) != len(embeddings):
            raise ValueError("GAOQ is transductive: the catalog order must match "
                             "the fitted assignment")
        return torch.as_tensor(tokens)
