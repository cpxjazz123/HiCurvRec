"""Shared non-R2 checkpoint/JSON helpers for historical evaluation scripts."""
from __future__ import annotations

import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, 'duplicate JSON key: ' + key)
            value[key] = item
        return value
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique)


def _books(payload, *, width=32):
    import torch
    state = payload['state_dict']
    expected = {f'rq.vq_layers.{level}.embed.weight' for level in range(3)}
    actual = {key for key in state if key.startswith('rq.vq_layers.') and key.endswith('.embed.weight')}
    require(actual == expected, 'checkpoint requires exactly three codebooks')
    books = []
    for level in range(3):
        value = state[f'rq.vq_layers.{level}.embed.weight']
        require(isinstance(value, torch.Tensor) and value.dtype == torch.float32
                and tuple(value.shape) == (256, width) and bool(torch.isfinite(value).all()),
                'invalid actual checkpoint codebook')
        books.append(value.detach().cpu().numpy())
    return books
