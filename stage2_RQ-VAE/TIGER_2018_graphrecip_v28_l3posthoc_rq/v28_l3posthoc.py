"""Issue #1066: post-hoc, L3-only target-centroid calibration.

No training or model-state change: L1/L2 tokens and the v26 L1 path are kept
exactly.  After the base model has produced tokens, each L2 bucket is calibrated
by mapping an item's L3 code to the code whose frozen-target centroid is closest
to the item's graph-neighbour context.  The switch is gated by a deterministic
margin and by target/graph validity.  strength=0 returns the v26 tokens bitwise.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

import v26_l1assign as V26

SCHEMA = "genrec.issue1066.v28_l3posthoc/1"
RULE_ID = "posthoc.v28.l3_target_centroid_calibration"
DEFAULT_STRENGTH = 0.1
_SIGNAL_CACHE = None
_LAST_IDENTITY = None


def _signal():
    global _SIGNAL_CACHE
    if _SIGNAL_CACHE is None:
        graph, weights, coords, valid = V26.default_signal()
        context, ctx_valid = V26.neighbor_context(weights, coords, valid)
        _SIGNAL_CACHE = (graph, weights, coords, valid, context, ctx_valid)
    return _SIGNAL_CACHE


@dataclass(frozen=True)
class Identity:
    schema: str
    rule_id: str
    strength: float
    items: int
    switched: int
    buckets: int
    candidate_codes: int
    context_rows: int
    token_fingerprint: str


def _fingerprint(tokens: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(tokens, dtype=np.int64).tobytes()).hexdigest()[:24]


def calibrate_tokens(tokens, strength: float = DEFAULT_STRENGTH) -> tuple[np.ndarray, dict]:
    """Return (calibrated tokens, identity); L1/L2 are never changed."""
    global _LAST_IDENTITY
    arr = np.asarray(tokens, dtype=np.int64).copy()
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("tokens must be [items, >=3]")
    _graph, _weights, coords, valid, context, ctx_valid = _signal()
    n = arr.shape[0]
    if n != coords.shape[0]:
        raise ValueError("tokens do not cover the frozen item universe")
    if strength < 0:
        raise ValueError("strength must be non-negative")
    switched = 0
    buckets = 0
    candidate_total = 0
    if strength > 0.0:
        # Group by the fixed L1/L2 prefix; L3 is the only mutable column.
        keys = [tuple(row[:2]) for row in arr]
        groups: dict[tuple[int, int], list[int]] = {}
        for index, key in enumerate(keys):
            groups.setdefault(key, []).append(index)
        for key, indices in groups.items():
            buckets += 1
            # target-space centroid per current L3 code in this bucket
            code_items: dict[int, list[int]] = {}
            for index in indices:
                code_items.setdefault(int(arr[index, 2]), []).append(index)
            centroids = {}
            for code, members in code_items.items():
                rows = [m for m in members if bool(valid[m])]
                if rows:
                    centroids[code] = np.asarray(coords[rows], dtype=np.float64).mean(axis=0)
            candidates = sorted(centroids)
            candidate_total += len(candidates)
            if len(candidates) < 2:
                continue
            centroid_matrix = np.stack([centroids[c] for c in candidates])
            for index in indices:
                if not bool(ctx_valid[index]):
                    continue
                distances = np.linalg.norm(centroid_matrix - context[index], axis=1)
                current = int(arr[index, 2])
                if current not in centroids:
                    continue
                current_distance = float(np.linalg.norm(centroids[current] - context[index]))
                best_pos = int(np.argmin(distances))
                best_code = int(candidates[best_pos])
                if best_code == current:
                    continue
                # Deterministic margin: require a material improvement.
                margin = float(strength) * max(current_distance, 1e-12)
                if float(distances[best_pos]) + margin < current_distance:
                    arr[index, 2] = best_code
                    switched += 1
    ident = Identity(
        schema=SCHEMA, rule_id=RULE_ID, strength=float(strength), items=int(n),
        switched=int(switched), buckets=int(buckets), candidate_codes=int(candidate_total),
        context_rows=int((ctx_valid & valid).sum()), token_fingerprint=_fingerprint(arr),
    )
    _LAST_IDENTITY = ident.__dict__
    return arr, ident.__dict__


def last_identity() -> dict | None:
    return _LAST_IDENTITY


def _patch_model_class():
    base = V26.RQVAE
    if base is None:
        return None
    if getattr(base, "__name__", "") == "V28RQVAE":
        return base

    class V28RQVAE(base):
        @torch.no_grad()
        def get_indices(self, embeddings, *, infer_use_sk: bool = False):
            V26.set_batch_ids(torch.arange(embeddings.shape[0], dtype=torch.long,
                                           device=embeddings.device))
            tokens = super().get_indices(embeddings, infer_use_sk=infer_use_sk)
            if int(tokens.shape[0]) == int(_signal()[2].shape[0]):
                calibrated, _ = calibrate_tokens(tokens.cpu().numpy(), DEFAULT_STRENGTH)
                tokens = torch.from_numpy(calibrated).to(device=tokens.device)
            return tokens

    import model as package
    import model.model as implementation
    implementation.RQVAE = V28RQVAE
    package.RQVAE = V28RQVAE
    globals()["RQVAE"] = V28RQVAE
    return V28RQVAE


RQVAE = _patch_model_class() or None
