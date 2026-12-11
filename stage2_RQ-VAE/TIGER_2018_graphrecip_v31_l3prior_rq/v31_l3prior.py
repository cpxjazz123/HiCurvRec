"""Issue #1072: Phase-1 trigram-prior-preserving L3 calibration.

v28/v29/v30 all failed to beat v26 on full recall.  v31 keeps the v28 candidate
set (target-centroid-nearest L3 code inside each L2 bucket) but accepts a switch
only when the new trigram is at least as frequent in the frozen Phase-1 SID as
the old trigram, and only inside the v26 collision budget.  L1/L2 never change;
strength=0 returns the v26 tokens bitwise.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import v26_l1assign as V26

SCHEMA = "genrec.issue1072.v31_l3prior/1"
RULE_ID = "posthoc.v31.phase1_trigram_prior_l3_calibration"
DEFAULT_STRENGTH = 0.1
COLLISION_BUDGET = 0.04585768998185846  # v26
PRIOR_REL = Path("results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json")
_SIGNAL_CACHE = None
_PRIOR_CACHE = None
_LAST_IDENTITY = None


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / PRIOR_REL).is_file():
            return candidate
    raise FileNotFoundError("no repository root holds the Phase-1 SID prior")


def _signal():
    global _SIGNAL_CACHE
    if _SIGNAL_CACHE is None:
        graph, weights, coords, valid = V26.default_signal()
        context, ctx_valid = V26.neighbor_context(weights, coords, valid)
        _SIGNAL_CACHE = (graph, weights, coords, valid, context, ctx_valid)
    return _SIGNAL_CACHE


def load_prior() -> tuple[Counter, str]:
    global _PRIOR_CACHE
    if _PRIOR_CACHE is None:
        path = _repo_root() / PRIOR_REL
        payload = json.loads(path.read_text())
        keys = sorted(payload, key=int)
        counts = Counter(tuple(int(v) for v in payload[k][:3]) for k in keys)
        _PRIOR_CACHE = (counts, hashlib.sha256(path.read_bytes()).hexdigest())
    return _PRIOR_CACHE


def prior_stats(tokens, prior: Counter) -> dict:
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("tokens must be [items, >=3]")
    counts = [int(prior[tuple(int(v) for v in row[:3])]) for row in arr]
    return {
        "items": int(len(arr)),
        "prior_nonzero": int(sum(1 for value in counts if value > 0)),
        "prior_zero": int(sum(1 for value in counts if value == 0)),
        "prior_mean": float(np.mean(counts)) if counts else 0.0,
        "prior_max": int(max(counts)) if counts else 0,
    }


def _fingerprint(tokens: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(tokens, dtype=np.int64).tobytes()).hexdigest()[:24]


def propose_switches(tokens, strength: float = DEFAULT_STRENGTH) -> list[dict]:
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("tokens must be [items, >=3]")
    if strength < 0:
        raise ValueError("strength must be non-negative")
    _graph, _weights, coords, valid, context, ctx_valid = _signal()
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
        matrix = np.stack([centroids[c] for c in candidates])
        for index in indices:
            if not bool(ctx_valid[index]):
                continue
            current = int(arr[index, 2])
            if current not in centroids:
                continue
            distances = np.linalg.norm(matrix - context[index], axis=1)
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
                    "old_trigram": (int(arr[index, 0]), int(arr[index, 1]), int(current)),
                    "new_trigram": (int(arr[index, 0]), int(arr[index, 1]), int(best_code)),
                })
    return proposals


def calibrate_tokens(tokens, strength: float = DEFAULT_STRENGTH,
                     collision_budget: float = COLLISION_BUDGET) -> tuple[np.ndarray, dict]:
    global _LAST_IDENTITY
    arr = np.asarray(tokens, dtype=np.int64).copy()
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("tokens must be [items, >=3]")
    n = arr.shape[0]
    proposals = propose_switches(arr, strength)
    prior, prior_digest = load_prior()
    counts = Counter(tuple(int(v) for v in row[:3]) for row in arr)
    unique = len(counts)
    baseline_collision = 1.0 - unique / n
    prior_before = prior_stats(arr, prior)
    accepted = rejected_prior = rejected_budget = 0
    if strength > 0.0 and collision_budget >= 0.0:
        for proposal in sorted(proposals, key=lambda p: (-p["improvement"], p["index"])):
            old_t = proposal["old_trigram"]
            new_t = proposal["new_trigram"]
            if old_t == new_t:
                continue
            if int(prior[new_t]) < int(prior[old_t]):
                rejected_prior += 1
                continue
            old_count = counts[old_t]
            new_count = counts[new_t]
            delta_unique = (1 if new_count == 0 else 0) - (1 if old_count == 1 else 0)
            projected = 1.0 - (unique + delta_unique) / n
            if projected > collision_budget + 1e-12:
                rejected_budget += 1
                continue
            arr[proposal["index"], 2] = proposal["new"]
            counts[old_t] -= 1
            if counts[old_t] == 0:
                del counts[old_t]
            counts[new_t] += 1
            unique += delta_unique
            accepted += 1
    final_counts = Counter(tuple(int(v) for v in row[:3]) for row in arr)
    ident = {
        "schema": SCHEMA, "rule_id": RULE_ID, "strength": float(strength),
        "items": int(n), "proposed": int(len(proposals)), "accepted": int(accepted),
        "rejected_prior": int(rejected_prior), "rejected_budget": int(rejected_budget),
        "baseline_collision": float(baseline_collision),
        "final_collision": float(1.0 - len(final_counts) / n),
        "collision_budget": float(collision_budget),
        "prior_digest": prior_digest, "prior_path": str(PRIOR_REL),
        "prior_before": prior_before,
        "prior_after": prior_stats(arr, prior),
        "token_fingerprint": _fingerprint(arr),
    }
    _LAST_IDENTITY = ident
    return arr, ident


def last_identity() -> dict | None:
    return _LAST_IDENTITY


def _patch_model_class():
    base = V26.RQVAE
    if base is None:
        return None
    if getattr(base, "__name__", "") == "V31RQVAE":
        return base

    class V31RQVAE(base):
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
    implementation.RQVAE = V31RQVAE
    package.RQVAE = V31RQVAE
    globals()["RQVAE"] = V31RQVAE
    return V31RQVAE


RQVAE = _patch_model_class() or None
