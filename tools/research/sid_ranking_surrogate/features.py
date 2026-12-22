"""Feature builders for the SID ranking surrogate (Issue #1211).

Three independent information sources are implemented:

A. structural/discrete-code statistics (permutation invariant per layer),
B. behaviour alignment using frozen training interactions only,
C. held-out-train sequence predictability using SID-only contexts.

The fourth SID column is a disambiguation suffix, never a quantisation layer;
it is summarised separately and never counted as a codebook layer.  No T5
attention, logits, predictions or evaluation splits are read here.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

CODEBOOK_SIZES = (256, 256, 256)
PREFIX_BASE = 256
FEATURE_SCHEMA = "genrec.sid_ranking_surrogate.features/1"
BEHAVIOR_SCHEMA = "genrec.sid_ranking_surrogate.behavior_context/1"


class InvalidSIDError(ValueError):
    """Raised when a SID table cannot be used safely."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _no_duplicate_object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InvalidSIDError("duplicate JSON key in SID table: %r" % (key,))
        result[key] = value
    return result


@dataclass(frozen=True)
class SIDTable:
    item_ids: np.ndarray               # shape (N,), int64, sorted 0..N-1
    codes: np.ndarray                  # shape (N, 3), int32 quantisation layers
    disambig: Optional[np.ndarray]     # shape (N,), int64 fourth suffix column
    sid_length: int
    path: str
    sha256: str


def load_sid_table(
    path: Path,
    n_items: int,
    codebook_sizes: Sequence[int] = CODEBOOK_SIZES,
    allow_disambiguation: bool = True,
) -> SIDTable:
    """Load, validate and canonicalise an exported item SID table.

    Fail-closed on malformed tables: missing/extra item ids, ragged rows,
    non-integer codes, out-of-range quantisation codes or duplicate JSON keys.
    """
    path = Path(path)
    if not path.is_file():
        raise InvalidSIDError("SID table does not exist: %s" % path)
    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_object_pairs,
        )
    except InvalidSIDError:
        raise
    except Exception as exc:
        raise InvalidSIDError("unreadable SID JSON %s: %s" % (path, exc)) from exc
    if not isinstance(raw, dict):
        raise InvalidSIDError("SID table must be a JSON object keyed by item id")
    if len(raw) != n_items:
        raise InvalidSIDError(
            "SID table has %d items, expected %d" % (len(raw), n_items)
        )
    expected = set(range(n_items))
    parsed = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.isdigit():
            raise InvalidSIDError("SID item key is not a non-negative integer: %r" % (key,))
        item_id = int(key)
        if item_id in parsed:
            raise InvalidSIDError("duplicate SID item id: %d" % item_id)
        parsed[item_id] = value
    if set(parsed) != expected:
        missing = sorted(expected - set(parsed))[:5]
        extra = sorted(set(parsed) - expected)[:5]
        raise InvalidSIDError(
            "SID item ids do not match catalog: missing=%s extra=%s" % (missing, extra)
        )
    codes = np.empty((n_items, 3), dtype=np.int32)
    disambig = np.empty(n_items, dtype=np.int64) if allow_disambiguation else None
    sid_length = None
    for item_id in range(n_items):
        value = parsed[item_id]
        if not isinstance(value, (list, tuple)):
            raise InvalidSIDError("SID row %d is not a list" % item_id)
        if len(value) not in (3, 4):
            raise InvalidSIDError(
                "SID row %d must have 3 quantisation codes plus optional "
                "disambiguation suffix; got length %d" % (item_id, len(value))
            )
        if sid_length is None:
            sid_length = len(value)
        elif len(value) != sid_length:
            raise InvalidSIDError("ragged SID table at item %d" % item_id)
        if len(value) == 4 and not allow_disambiguation:
            raise InvalidSIDError("unexpected fourth disambiguation column")
        for layer, code in enumerate(value[:3]):
            if isinstance(code, bool) or not isinstance(code, int):
                raise InvalidSIDError(
                    "non-integer code at item %d layer %d: %r" % (item_id, layer + 1, code)
                )
            if code < 0 or code >= int(codebook_sizes[layer]):
                raise InvalidSIDError(
                    "illegal quantisation code at item %d layer %d: %d (capacity %d)"
                    % (item_id, layer + 1, code, int(codebook_sizes[layer]))
                )
            codes[item_id, layer] = code
        if len(value) == 4:
            suffix = value[3]
            if isinstance(suffix, bool) or not isinstance(suffix, int) or suffix < 0:
                raise InvalidSIDError(
                    "illegal disambiguation suffix at item %d: %r" % (item_id, suffix)
                )
            if disambig is not None:
                disambig[item_id] = suffix
    if sid_length == 3:
        disambig = None
    return SIDTable(
        item_ids=np.arange(n_items, dtype=np.int64),
        codes=codes,
        disambig=disambig,
        sid_length=int(sid_length),
        path=str(path),
        sha256=sha256_file(path),
    )


def _gini(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    if counts.size == 0 or counts.sum() <= 0:
        return 0.0
    values = np.sort(counts)
    n = values.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * (index * values).sum()) / (n * values.sum()) - (n + 1.0) / n)


def _prefix_key(codes: np.ndarray, length: int) -> np.ndarray:
    key = np.zeros(codes.shape[0], dtype=np.int64)
    for column in range(length):
        key = key * PREFIX_BASE + codes[:, column].astype(np.int64)
    return key


def _branch_stats(prefix: np.ndarray, child: np.ndarray) -> Tuple[float, float]:
    pair = prefix.astype(np.int64) * PREFIX_BASE + child.astype(np.int64)
    unique_pair = np.unique(pair)
    prefix_of_pair = unique_pair // PREFIX_BASE
    _, branch_counts = np.unique(prefix_of_pair, return_counts=True)
    if branch_counts.size == 0:
        return 0.0, 0.0
    return float(branch_counts.mean()), float(branch_counts.max())


def structural_features(
    table: SIDTable,
    codebook_sizes: Sequence[int] = CODEBOOK_SIZES,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    """Build permutation-invariant structural features and a #1209 gate verdict."""
    codes = table.codes
    n_items = int(codes.shape[0])
    features: Dict[str, float] = {}
    layer_usable = []
    for layer in range(3):
        column = codes[:, layer]
        capacity = int(codebook_sizes[layer])
        counts = np.bincount(column.astype(np.int64), minlength=capacity)
        used = int((counts > 0).sum())
        utilization = used / float(capacity)
        layer_usable.append(utilization)
        probabilities = counts[counts > 0].astype(np.float64) / n_items
        entropy = float(-(probabilities * np.log2(probabilities)).sum())
        key = "l%d" % (layer + 1)
        features[key + "_utilization"] = utilization
        features[key + "_entropy_bits"] = entropy
        features[key + "_normalized_entropy"] = entropy / math.log2(capacity)
        features[key + "_effective_codes"] = float(2.0 ** entropy)
        features[key + "_gini"] = _gini(counts)
        features[key + "_max_bucket_frac"] = float(counts.max()) / n_items
        top10 = np.sort(counts)[-10:].sum()
        features[key + "_top10_bucket_share"] = float(top10) / n_items
    for length in (1, 2):
        prefix = _prefix_key(codes, length)
        child = codes[:, length].astype(np.int64)
        mean_branch, max_branch = _branch_stats(prefix, child)
        features["prefix_branch_l%d_mean" % length] = mean_branch
        features["prefix_branch_l%d_max" % length] = max_branch
    for length in (1, 2, 3):
        prefix = _prefix_key(codes, length)
        distinct = int(np.unique(prefix).size)
        features["collision_l%d" % length] = 1.0 - distinct / float(n_items)
    features["gate_overall_collapse"] = features["collision_l3"]
    features["gate_layer_utilization_min"] = float(min(layer_usable))

    # Fourth column: collision disambiguation suffix, NOT a quantisation layer.
    if table.disambig is None:
        features["disambig_present"] = 0.0
        for name in (
            "disambig_distinct",
            "disambig_entropy_bits",
            "disambig_max_bucket_frac",
            "disambig_item_fraction_in_collision_groups",
            "disambig_mean_group_size",
            "disambig_max_group_size",
            "disambig_unique_within_collision_group_frac",
            "full_sid_collision",
        ):
            features[name] = None  # type: ignore[assignment]
    else:
        disambig = table.disambig.astype(np.int64)
        prefix3 = _prefix_key(codes, 3)
        prefix_unique, prefix_counts = np.unique(prefix3, return_counts=True)
        group_sizes = prefix_counts
        collision_group_mask = group_sizes > 1
        collision_items = int(group_sizes[collision_group_mask].sum())
        features["disambig_present"] = 1.0
        features["disambig_distinct"] = float(np.unique(disambig).size)
        dcounts = np.bincount(disambig)
        dprobs = dcounts[dcounts > 0].astype(np.float64) / n_items
        features["disambig_entropy_bits"] = float(-(dprobs * np.log2(dprobs)).sum())
        features["disambig_max_bucket_frac"] = float(dcounts.max()) / n_items
        features["disambig_item_fraction_in_collision_groups"] = (
            collision_items / float(n_items)
        )
        features["disambig_mean_group_size"] = (
            float(group_sizes[collision_group_mask].mean())
            if collision_group_mask.any() else 0.0
        )
        features["disambig_max_group_size"] = float(group_sizes.max())
        # Full tuple collision: three quantisation layers + disambiguation suffix.
        stride = int(disambig.max()) + 1
        combined = prefix3.astype(np.int64) * stride + disambig
        unique_full = np.unique(combined)
        features["full_sid_collision"] = 1.0 - unique_full.size / float(n_items)
        # Fraction of items in colliding three-code groups whose suffix is
        # unique inside that group (identity where 3 codes collide).
        unique_prefix_global, distinct_suffix_per_prefix = np.unique(
            unique_full // stride, return_counts=True
        )
        if collision_items > 0:
            colliding_prefixes = prefix_unique[prefix_counts > 1]
            positions = np.searchsorted(unique_prefix_global, colliding_prefixes)
            unique_total = int(distinct_suffix_per_prefix[positions].sum())
            features["disambig_unique_within_collision_group_frac"] = (
                unique_total / float(collision_items)
            )
        else:
            features["disambig_unique_within_collision_group_frac"] = 1.0

    reasons = []
    if not (features["gate_overall_collapse"] < 0.4):
        reasons.append("collision>=0.40")
    for layer in range(3):
        if not (layer_usable[layer] >= 0.5):
            reasons.append("layer%d_utilization<0.50" % (layer + 1))
    gate = {
        "schema": "genrec.stage4.sid_gate/1",
        "gate_version": "issue1209.v1",
        "gate_pass": not reasons,
        "gate_fail_reasons": reasons,
        "overall_collapse": features["gate_overall_collapse"],
        "layer_utilization": {
            "l%d" % (layer + 1): layer_usable[layer] for layer in range(3)
        },
        "layer_utilization_min": min(layer_usable),
        "collision_limit": 0.4,
        "layer_utilization_limit": 0.5,
        "quant_error": None,
        "effective_rank": None,
        "diagnostic_missing_reason": (
            "quant_error/effective_rank require checkpoint+torch diagnostics; "
            "not computed by the CPU surrogate"
        ),
    }
    return features, gate


def partition_hashes(table: SIDTable) -> Dict[str, str]:
    """Hashes of full and cumulative layer partitions (for near-duplicate audit)."""
    hashes = {}
    for length in (1, 2, 3):
        key = _prefix_key(table.codes, length)
        hashes["prefix_l%d" % length] = hashlib.sha256(
            key.astype("<i8").tobytes()
        ).hexdigest()
    if table.disambig is None:
        full = table.codes.astype("<i4").tobytes()
    else:
        full = (
            table.codes.astype("<i4").tobytes()
            + table.disambig.astype("<i8").tobytes()
        )
    hashes["full_sid"] = hashlib.sha256(full).hexdigest()
    return hashes


@dataclass
class BehaviorContext:
    n_items: int
    seed: int
    holdout_user_fraction: float
    n_users: int
    n_fit_users: int
    n_holdout_users: int
    pair_budget: int
    fit_transition_budget: int
    holdout_transition_budget: int
    support_pairs: np.ndarray                 # (P,2) int64
    control_pairs: np.ndarray                 # (P,2) int64
    pair_behavior_sim: np.ndarray             # (2P,) float64
    pair_stratum: np.ndarray                  # (2P,) int32
    pair_stratum_groups: List[np.ndarray] = field(default_factory=list)
    fit_prev_items: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    fit_next_items: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    holdout_prev_items: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    holdout_next_items: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    metadata: Dict[str, object] = field(default_factory=dict)

    def summary(self) -> Dict[str, object]:
        return {
            "schema": BEHAVIOR_SCHEMA,
            "n_items": self.n_items,
            "seed": self.seed,
            "holdout_user_fraction": self.holdout_user_fraction,
            "n_users": self.n_users,
            "n_fit_users": self.n_fit_users,
            "n_holdout_users": self.n_holdout_users,
            "pair_budget": self.pair_budget,
            "n_support_pairs": int(len(self.support_pairs)),
            "n_control_pairs": int(len(self.control_pairs)),
            "fit_transition_budget": self.fit_transition_budget,
            "holdout_transition_budget": self.holdout_transition_budget,
            "n_fit_transitions": int(len(self.fit_prev_items)),
            "n_holdout_transitions": int(len(self.holdout_prev_items)),
            "context": self.metadata,
        }


def _pair_code(i: int, j: int, n_items: int) -> int:
    a, b = (i, j) if i <= j else (j, i)
    return int(a) * n_items + int(b)


def build_behavior_context(
    sequences: Sequence[Sequence[int]],
    n_items: int,
    seed: int = 42,
    holdout_user_fraction: float = 0.2,
    pair_budget: int = 3000,
    fit_transition_budget: int = 40000,
    holdout_transition_budget: int = 8000,
) -> BehaviorContext:
    """Build frozen train-split behaviour context shared by every candidate."""
    if not sequences:
        raise ValueError("no training sequences available")
    for sequence in sequences:
        values = np.asarray(list(sequence), dtype=np.int64)
        if values.size and (values.min() < 0 or values.max() >= n_items):
            raise ValueError("training sequence item id out of catalog range")
    rng = np.random.default_rng(seed)
    n_users = len(sequences)
    n_holdout = max(1, int(round(holdout_user_fraction * n_users)))
    perm = rng.permutation(n_users)
    holdout_set = set(int(i) for i in perm[:n_holdout])
    fit_indices = [i for i in range(n_users) if i not in holdout_set]
    holdout_indices = [i for i in range(n_users) if i in holdout_set]

    rng_fit = np.random.default_rng(seed + 101)
    rng_hold = np.random.default_rng(seed + 202)
    # Build full transitions first for accurate outgoing/co-occurrence counts,
    # then sample the fixed sequence-predictability budget.
    fit_prev_all_list, fit_next_all_list = [], []
    for index in fit_indices:
        seq = np.asarray(list(sequences[index]), dtype=np.int64)
        if seq.size == 0:
            continue
        if seq.min() < 0 or seq.max() >= n_items:
            raise ValueError("training sequence item id out of catalog range")
        if seq.size >= 2:
            fit_prev_all_list.append(seq[:-1])
            fit_next_all_list.append(seq[1:])
    if fit_prev_all_list:
        fit_prev_all = np.concatenate(fit_prev_all_list).astype(np.int64)
        fit_next_all = np.concatenate(fit_next_all_list).astype(np.int64)
    else:
        fit_prev_all = np.array([], dtype=np.int64)
        fit_next_all = np.array([], dtype=np.int64)
    hold_prev_all_list, hold_next_all_list = [], []
    for index in holdout_indices:
        seq = np.asarray(list(sequences[index]), dtype=np.int64)
        if seq.size >= 2:
            hold_prev_all_list.append(seq[:-1])
            hold_next_all_list.append(seq[1:])
    if hold_prev_all_list:
        hold_prev_all = np.concatenate(hold_prev_all_list).astype(np.int64)
        hold_next_all = np.concatenate(hold_next_all_list).astype(np.int64)
    else:
        hold_prev_all = np.array([], dtype=np.int64)
        hold_next_all = np.array([], dtype=np.int64)

    def sample_transitions(prev, nxt, budget, rng_local):
        if prev.size <= budget:
            return prev, nxt
        pick = rng_local.choice(prev.size, size=budget, replace=False)
        pick.sort()
        return prev[pick], nxt[pick]
    # (full transitions above are needed for outgoing/co-occurrence counts;
    # the sampled budgets below are the fixed sequence-predictability unit)

    fit_prev, fit_next = sample_transitions(
        fit_prev_all, fit_next_all, fit_transition_budget, rng_fit
    )
    hold_prev, hold_next = sample_transitions(
        hold_prev_all, hold_next_all, holdout_transition_budget, rng_hold
    )

    # Item popularity frequency and decile buckets from fit users only.
    fit_freq = np.zeros(n_items, dtype=np.int64)
    for index in fit_indices:
        seq = np.asarray(list(sequences[index]), dtype=np.int64)
        if seq.size:
            fit_freq += np.bincount(seq, minlength=n_items)
    edges = np.quantile(fit_freq, np.linspace(0.0, 1.0, 11))
    buckets = np.searchsorted(edges[1:-1], fit_freq, side="right").astype(np.int32)
    items_by_bucket = [np.flatnonzero(buckets == b) for b in range(10)]
    for b in range(10):
        if items_by_bucket[b].size == 0:
            items_by_bucket[b] = np.arange(n_items, dtype=np.int64)

    # Outgoing next-purchase distributions on fit transitions.
    out_counts: List[Dict[int, int]] = [dict() for _ in range(n_items)]
    for a, b in zip(fit_prev_all.tolist(), fit_next_all.tolist()):
        row = out_counts[a]
        row[b] = row.get(b, 0) + 1
    out_norms = np.zeros(n_items, dtype=np.float64)
    for i, row in enumerate(out_counts):
        out_norms[i] = math.sqrt(sum(float(v) * float(v) for v in row.values()))

    # Support pairs: most frequent adjacent co-occurrence pairs on fit users.
    pair_codes = fit_prev_all.astype(np.int64) * n_items + fit_next_all.astype(np.int64)
    lo = np.minimum(fit_prev_all, fit_next_all).astype(np.int64)
    hi = np.maximum(fit_prev_all, fit_next_all).astype(np.int64)
    valid_pairs = lo != hi
    key = lo * n_items + hi
    unique_key, counts = np.unique(key[valid_pairs], return_counts=True)
    order = np.lexsort((unique_key, -counts))
    selected = order[: min(pair_budget, order.size)]
    support_codes = unique_key[selected]
    support_pairs = np.stack(
        [support_codes // n_items, support_codes % n_items], axis=1
    ).astype(np.int64)
    support_set = set(int(v) for v in support_codes)

    # Popularity-bucket matched control pairs without observed adjacency.
    rng_control = np.random.default_rng(seed + 303)
    used = set(support_set)
    controls: List[Tuple[int, int]] = []
    for i, j in support_pairs:
        bi, bj = int(buckets[i]), int(buckets[j])
        for _ in range(100):
            a = int(items_by_bucket[bi][rng_control.integers(items_by_bucket[bi].size)])
            b = int(items_by_bucket[bj][rng_control.integers(items_by_bucket[bj].size)])
            if a == b:
                continue
            code = _pair_code(a, b, n_items)
            if code in used:
                continue
            used.add(code)
            controls.append((a, b))
            break
        else:
            # Deterministic fallback: draw from the global catalog.
            for _ in range(1000):
                a = int(rng_control.integers(n_items))
                b = int(rng_control.integers(n_items))
                if a == b:
                    continue
                code = _pair_code(a, b, n_items)
                if code in used:
                    continue
                used.add(code)
                controls.append((a, b))
                break
    control_pairs = (
        np.asarray(controls, dtype=np.int64)
        if controls else np.zeros((0, 2), dtype=np.int64)
    )

    combined_pairs = (
        np.concatenate([support_pairs, control_pairs], axis=0)
        if len(control_pairs) else support_pairs.copy()
    )
    sims = np.zeros(len(combined_pairs), dtype=np.float64)
    for index, (i, j) in enumerate(combined_pairs.tolist()):
        if i == j or out_norms[i] == 0.0 or out_norms[j] == 0.0:
            sims[index] = 0.0
            continue
        row_i = out_counts[i]
        row_j = out_counts[j]
        if len(row_i) > len(row_j):
            row_i, row_j = row_j, row_i
        dot = 0.0
        for item, count in row_i.items():
            other = row_j.get(item)
            if other:
                dot += float(count) * float(other)
        sims[index] = dot / (out_norms[int(combined_pairs[index, 0])]
                             * out_norms[int(combined_pairs[index, 1])])
    stratum = (
        buckets[combined_pairs[:, 0]].astype(np.int32) * 10
        + buckets[combined_pairs[:, 1]].astype(np.int32)
        if len(combined_pairs) else np.zeros(0, dtype=np.int32)
    )
    stratum_groups = [
        np.flatnonzero(stratum == value) for value in np.unique(stratum)
    ]
    stratum_groups = [g for g in stratum_groups if g.size > 0]
    return BehaviorContext(
        n_items=n_items,
        seed=seed,
        holdout_user_fraction=holdout_user_fraction,
        n_users=n_users,
        n_fit_users=len(fit_indices),
        n_holdout_users=len(holdout_indices),
        pair_budget=pair_budget,
        fit_transition_budget=fit_transition_budget,
        holdout_transition_budget=holdout_transition_budget,
        support_pairs=support_pairs,
        control_pairs=control_pairs,
        pair_behavior_sim=sims,
        pair_stratum=stratum,
        pair_stratum_groups=stratum_groups,
        fit_prev_items=fit_prev,
        fit_next_items=fit_next,
        holdout_prev_items=hold_prev,
        holdout_next_items=hold_next,
        metadata={
            "split_method": "deterministic user shuffle (seed)",
            "behavior_source": "train.parquet canonical user sequences only",
            "next_purchase_cosine": "cosine of fit-split outgoing transition distributions",
            "pair_matching": "popularity decile matched controls",
        },
    )


def load_train_sequences(train_parquet: Path) -> List[List[int]]:
    """Canonical train-only user sequences from the sliding prefix table."""
    import pandas as pd

    frame = pd.read_parquet(train_parquet, columns=["user", "history", "target"])
    frame["_len"] = frame["history"].map(len)
    index = frame.groupby("user")["_len"].idxmax()
    longest = frame.loc[index].sort_values("user")
    sequences: List[List[int]] = []
    for history, target in zip(longest["history"].tolist(), longest["target"].tolist()):
        seq = [int(v) for v in history]
        target_int = int(target)
        if target_int not in seq:
            seq.append(target_int)
        sequences.append(seq)
    return sequences


def _rank_correlation(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 3:
        return None
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    try:
        from scipy.stats import spearmanr

        value = spearmanr(x, y).statistic
    except Exception:
        return None
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def behavior_features(codes: np.ndarray, context: BehaviorContext) -> Dict[str, float]:
    """Behaviour-alignment features from frozen training interactions."""
    if context.support_pairs.size == 0 or context.control_pairs.size == 0:
        return {}
    support_shared = _shared_prefix_flags(codes, context.support_pairs)
    control_shared = _shared_prefix_flags(codes, context.control_pairs)
    support_len = support_shared.sum(axis=1).astype(np.float64)
    control_len = control_shared.sum(axis=1).astype(np.float64)
    features: Dict[str, float] = {}
    features["beh_support_mean_prefix"] = float(support_len.mean())
    features["beh_control_mean_prefix"] = float(control_len.mean())
    features["beh_prefix_lift_abs"] = float(support_len.mean() - control_len.mean())
    features["beh_prefix_lift_ratio"] = float(
        (support_len.mean() + 1e-6) / (control_len.mean() + 1e-6)
    )
    for layer in range(3):
        features["beh_prefix_lift_l%d" % (layer + 1)] = float(
            support_shared[:, layer].mean() - control_shared[:, layer].mean()
        )
    all_shared = np.concatenate([support_shared, control_shared], axis=0)
    all_len = all_shared.sum(axis=1).astype(np.float64)
    correlation = _rank_correlation(all_len, context.pair_behavior_sim)
    features["beh_spearman_prefix_vs_nextdist"] = (
        float(correlation) if correlation is not None else None  # type: ignore[assignment]
    )
    within_values, within_weights = [], []
    for group in context.pair_stratum_groups:
        if group.size < 20:
            continue
        name = _rank_correlation(all_len[group], context.pair_behavior_sim[group])
        if name is not None:
            within_values.append(name * group.size)
            within_weights.append(group.size)
    features["beh_spearman_prefix_vs_nextdist_within_pop"] = (
        float(sum(within_values) / sum(within_weights))
        if within_weights else None  # type: ignore[assignment]
    )
    return features


def _shared_prefix_flags(codes: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    left = codes[pairs[:, 0], :3]
    right = codes[pairs[:, 1], :3]
    equal = (left == right).astype(np.int8)
    return np.cumprod(equal, axis=1).astype(bool)


# ---------------------------------------------------------------------------
# Sequence predictability (SID-only context, fit/holdout users inside train)
# ---------------------------------------------------------------------------


def _fit_context_counts(
    context_keys: np.ndarray,
    target_codes: np.ndarray,
    capacity: int = 256,
    min_count: int = 2,
) -> Dict[str, np.ndarray]:
    unique_context, inverse_context, context_counts = np.unique(
        context_keys, return_inverse=True, return_counts=True
    )
    pair_key = context_keys.astype(np.int64) * capacity + target_codes.astype(np.int64)
    unique_pair, pair_counts = np.unique(pair_key, return_counts=True)
    pair_context = unique_pair // capacity
    pair_code = unique_pair % capacity
    starts = np.flatnonzero(
        np.r_[True, pair_context[1:] != pair_context[:-1]]
    )
    ends = np.r_[starts[1:], len(pair_context)]
    max_counts = np.maximum.reduceat(pair_counts, starts)
    group_for_pair = np.repeat(np.arange(starts.size), ends - starts)
    max_mask = pair_counts == max_counts[group_for_pair]
    tie_counts = np.add.reduceat(max_mask.astype(np.int64), starts)
    matched = np.flatnonzero(max_mask)
    matched_group = group_for_pair[matched]
    first_mask = np.r_[True, matched_group[1:] != matched_group[:-1]]
    first_index = matched[first_mask]
    first_group = matched_group[first_mask]
    # Ties have no permutation-invariant winner: predict a sentinel mismatch.
    argmax_code = np.where(tie_counts[first_group] == 1, pair_code[first_index], -1)
    if argmax_code.size != unique_context.size:
        # Every context has at least one target; this guards against corruption.
        argmax_code = np.resize(argmax_code, unique_context.size)
    return {
        "unique_context": unique_context,
        "context_counts": context_counts,
        "unique_pair": unique_pair,
        "pair_counts": pair_counts,
        "argmax_code": argmax_code.astype(np.int64),
        "min_count": np.asarray([min_count], dtype=np.int64),
    }


def _lookup_context(
    fitted: Dict[str, np.ndarray],
    holdout_context: np.ndarray,
    holdout_target: np.ndarray,
    capacity: int = 256,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_context = fitted["unique_context"]
    context_counts = fitted["context_counts"]
    unique_pair = fitted["unique_pair"]
    pair_counts = fitted["pair_counts"]
    argmax_code = fitted["argmax_code"]
    min_count = int(fitted["min_count"][0])
    index = np.searchsorted(unique_context, holdout_context)
    valid = index < unique_context.size
    safe_index = np.minimum(index, max(unique_context.size - 1, 0))
    if unique_context.size:
        valid &= unique_context[safe_index] == holdout_context
    total = np.where(valid, context_counts[safe_index], 0).astype(np.int64)
    found = valid & (total >= min_count)
    pair_key = holdout_context.astype(np.int64) * capacity + holdout_target.astype(np.int64)
    pair_index = np.searchsorted(unique_pair, pair_key)
    pair_valid = pair_index < unique_pair.size
    safe_pair = np.minimum(pair_index, max(unique_pair.size - 1, 0))
    if unique_pair.size:
        pair_valid &= unique_pair[safe_pair] == pair_key
    matched = np.where(pair_valid, pair_counts[safe_pair], 0).astype(np.float64)
    probability = (matched + alpha) / (
        np.maximum(total.astype(np.float64), 1.0) + alpha * capacity
    )
    predicted = np.where(
        valid, argmax_code[safe_index], -1
    ).astype(np.int64)
    return found, probability, predicted


def sequence_features(
    codes: np.ndarray,
    context: BehaviorContext,
    alpha: float = 1.0,
    min_count: int = 2,
) -> Dict[str, float]:
    """SID-only sequence predictability on fixed train-internal fit/holdout."""
    if context.fit_prev_items.size == 0 or context.holdout_prev_items.size == 0:
        return {}
    fit_prev_codes = codes[context.fit_prev_items]
    fit_next_codes = codes[context.fit_next_items]
    hold_prev_codes = codes[context.holdout_prev_items]
    hold_next_codes = codes[context.holdout_next_items]
    features: Dict[str, float] = {}
    full_nll_sum = 0.0
    full_marginal_nll_sum = 0.0
    full_prediction_match = np.ones(hold_prev_codes.shape[0], dtype=bool)
    for layer in range(3):
        fit_target = fit_next_codes[:, layer].astype(np.int64)
        hold_target = hold_next_codes[:, layer].astype(np.int64)
        marginal_counts = np.bincount(fit_target, minlength=256).astype(np.float64)
        marginal_probability = (marginal_counts + alpha) / (
            fit_target.size + alpha * 256.0
        )
        marginal_max = marginal_counts.max()
        marginal_ties = int((marginal_counts == marginal_max).sum())
        marginal_argmax = int(np.argmax(marginal_counts)) if marginal_ties == 1 else -1
        baseline_p = marginal_probability[hold_target]
        p_out = baseline_p.copy()
        pred_out = np.full(hold_target.size, marginal_argmax, dtype=np.int64)
        known = np.zeros(hold_target.size, dtype=bool)
        for context_length in range(layer + 1, 0, -1):
            fit_ctx = _prefix_key(fit_prev_codes[:, :3], context_length)
            hold_ctx = _prefix_key(hold_prev_codes[:, :3], context_length)
            fitted = _fit_context_counts(
                fit_ctx, fit_target, capacity=256, min_count=min_count
            )
            found, probability, predicted = _lookup_context(
                fitted, hold_ctx, hold_target, capacity=256, alpha=alpha
            )
            fill = (~known) & found
            p_out[fill] = probability[fill]
            pred_out[fill] = predicted[fill]
            known |= fill
        nll = float(-np.mean(np.log2(np.maximum(p_out, 1e-300))))
        baseline_nll = float(-np.mean(np.log2(np.maximum(baseline_p, 1e-300))))
        accuracy = float(np.mean(pred_out == hold_target))
        key = "seq_l%d" % (layer + 1)
        features[key + "_nll_bits"] = nll
        features[key + "_nll_gain_bits"] = baseline_nll - nll
        features[key + "_accuracy"] = accuracy
        features[key + "_backoff_rate"] = float(1.0 - known.mean())
        full_nll_sum += nll
        full_marginal_nll_sum += baseline_nll
        full_prediction_match &= pred_out == hold_target
    features["seq_full_id_nll_bits"] = full_nll_sum
    features["seq_full_id_nll_gain_bits"] = full_marginal_nll_sum - full_nll_sum
    features["seq_full_id_accuracy"] = float(full_prediction_match.mean())
    return features


def extract_feature_groups(
    table: SIDTable,
    behavior: BehaviorContext,
    codebook_sizes: Sequence[int] = CODEBOOK_SIZES,
) -> Tuple[Dict[str, Dict[str, Optional[float]]], Dict[str, object]]:
    structural, gate = structural_features(table, codebook_sizes=codebook_sizes)
    behavior_f = behavior_features(table.codes, behavior)
    sequence_f = sequence_features(table.codes, behavior)
    return (
        {
            "structural": structural,
            "behavior": behavior_f,
            "sequence": sequence_f,
        },
        gate,
    )


def flatten_feature_groups(groups: Dict[str, Dict[str, Optional[float]]]):
    flat: Dict[str, Optional[float]] = {}
    mapping: Dict[str, List[str]] = {}
    for group in ("structural", "behavior", "sequence"):
        mapping[group] = sorted(groups[group].keys())
        for name in mapping[group]:
            flat[name] = groups[group][name]
    return flat, mapping


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    return value


def write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
