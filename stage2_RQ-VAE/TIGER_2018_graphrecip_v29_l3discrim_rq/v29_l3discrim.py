"""Issue #1068: discriminative-preserving post-hoc L3 calibration.

v28 remapped every L3 token whose target centroid was closer, without looking at
the trigram space; collision rose from 0.0459 to 0.0667 and Stage3 full hits fell
to 1,775.  v29 keeps the same v28 proposal set but accepts a switch only while
the global trigram collision stays inside the v26 budget and no trigram becomes
more frequent than the base SID's maximum.  L1/L2 are never changed; strength=0
returns the v26 tokens bitwise.
"""
from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import torch

import v26_l1assign as V26
import v28_l3posthoc as V28

SCHEMA = "genrec.issue1068.v29_l3discrim/1"
RULE_ID = "posthoc.v29.discriminative_l3_target_centroid_calibration"
DEFAULT_STRENGTH = 0.1
# v26/Phase-1 collision is 0.04585768998185846; never exceed it.
COLLISION_BUDGET = 0.04585768998185846
_LAST_IDENTITY = None


def _fingerprint(tokens: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(tokens, dtype=np.int64).tobytes()).hexdigest()[:24]


def _trigram(arr: np.ndarray, index: int) -> tuple[int, int, int]:
    return int(arr[index, 0]), int(arr[index, 1]), int(arr[index, 2])


def propose_switches(tokens, strength: float = DEFAULT_STRENGTH) -> list[dict]:
    """The exact v28 candidate set, carrying its deterministic improvement."""
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("tokens must be [items, >=3]")
    if strength < 0:
        raise ValueError("strength must be non-negative")
    _graph, _weights, coords, valid, context, ctx_valid = V28._signal()
    if arr.shape[0] != coords.shape[0]:
        raise ValueError("tokens do not cover the frozen item universe")
    proposals: list[dict] = []
    if strength <= 0.0:
        return proposals
    groups: dict[tuple[int, int], list[int]] = {}
    for index, row in enumerate(arr):
        groups.setdefault((int(row[0]), int(row[1])), []).append(index)
    for indices in groups.values():
        code_items: dict[int, list[int]] = {}
        for index in indices:
            code_items.setdefault(int(arr[index, 2]), []).append(index)
        centroids = {}
        for code, members in code_items.items():
            rows = [m for m in members if bool(valid[m])]
            if rows:
                centroids[code] = np.asarray(coords[rows], dtype=np.float64).mean(axis=0)
        candidates = sorted(centroids)
        if len(candidates) < 2:
            continue
        centroid_matrix = np.stack([centroids[c] for c in candidates])
        for index in indices:
            if not bool(ctx_valid[index]):
                continue
            current = int(arr[index, 2])
            if current not in centroids:
                continue
            distances = np.linalg.norm(centroid_matrix - context[index], axis=1)
            current_distance = float(np.linalg.norm(centroids[current] - context[index]))
            best_pos = int(np.argmin(distances))
            best_code = int(candidates[best_pos])
            if best_code == current:
                continue
            margin = float(strength) * max(current_distance, 1e-12)
            improvement = current_distance - float(distances[best_pos]) - margin
            if improvement > 0.0:
                proposals.append({
                    "index": int(index), "old": int(current), "new": int(best_code),
                    "improvement": float(improvement),
                    "old_trigram": _trigram(arr, index),
                    "new_trigram": (int(arr[index, 0]), int(arr[index, 1]), int(best_code)),
                })
    return proposals


def calibrate_tokens(tokens, strength: float = DEFAULT_STRENGTH,
                     collision_budget: float = COLLISION_BUDGET,
                     enforce_cap: bool = True) -> tuple[np.ndarray, dict]:
    """Accept v28 proposals only inside the collision and trigram-count budget."""
    global _LAST_IDENTITY
    arr = np.asarray(tokens, dtype=np.int64).copy()
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("tokens must be [items, >=3]")
    n = arr.shape[0]
    proposals = propose_switches(arr, strength)
    counts = Counter(_trigram(arr, i) for i in range(n))
    unique = len(counts)
    baseline_collision = 1.0 - unique / n
    baseline_max = max(counts.values()) if counts else 0
    accepted = rejected_budget = rejected_cap = 0
    if strength > 0.0 and collision_budget >= 0.0:
        for proposal in sorted(proposals, key=lambda p: (-p["improvement"], p["index"])):
            old_t = proposal["old_trigram"]
            new_t = proposal["new_trigram"]
            if old_t == new_t:
                continue
            old_count = counts[old_t]
            new_count = counts[new_t]
            delta_unique = (1 if new_count == 0 else 0) - (1 if old_count == 1 else 0)
            projected_collision = 1.0 - (unique + delta_unique) / n
            if projected_collision > collision_budget + 1e-12:
                rejected_budget += 1
                continue
            if enforce_cap and new_count + 1 > baseline_max:
                rejected_cap += 1
                continue
            arr[proposal["index"], 2] = proposal["new"]
            counts[old_t] -= 1
            if counts[old_t] == 0:
                del counts[old_t]
            counts[new_t] += 1
            unique += delta_unique
            accepted += 1
    final_counts = Counter(_trigram(arr, i) for i in range(n))
    final_unique = len(final_counts)
    ident = {
        "schema": SCHEMA, "rule_id": RULE_ID, "strength": float(strength),
        "items": int(n), "proposed": int(len(proposals)), "accepted": int(accepted),
        "rejected_budget": int(rejected_budget), "rejected_cap": int(rejected_cap),
        "baseline_collision": float(baseline_collision),
        "final_collision": float(1.0 - final_unique / n),
        "collision_budget": float(collision_budget),
        "baseline_max_trigram": int(baseline_max),
        "final_max_trigram": int(max(final_counts.values()) if final_counts else 0),
        "final_unique_trigrams": int(final_unique),
        "token_fingerprint": _fingerprint(arr),
    }
    _LAST_IDENTITY = ident
    return arr, ident


def last_identity() -> dict | None:
    return _LAST_IDENTITY


def _patch_model_class():
    base = V28.RQVAE
    if base is None:
        return None
    if getattr(base, "__name__", "") == "V29RQVAE":
        return base

    class V29RQVAE(base):
        @torch.no_grad()
        def get_indices(self, embeddings, *, infer_use_sk: bool = False):
            V26.set_batch_ids(torch.arange(embeddings.shape[0], dtype=torch.long,
                                           device=embeddings.device))
            # Bypass v28's unconstrained calibration; v29 applies the budgeted one.
            tokens = V26.RQVAE.get_indices(self, embeddings, infer_use_sk=infer_use_sk)
            if int(tokens.shape[0]) == int(V28._signal()[2].shape[0]):
                calibrated, _ = calibrate_tokens(tokens.cpu().numpy(), DEFAULT_STRENGTH)
                tokens = torch.from_numpy(calibrated).to(device=tokens.device)
            return tokens

    import model as package
    import model.model as implementation
    implementation.RQVAE = V29RQVAE
    package.RQVAE = V29RQVAE
    globals()["RQVAE"] = V29RQVAE
    return V29RQVAE


RQVAE = _patch_model_class() or None
