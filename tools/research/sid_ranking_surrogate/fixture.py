"""Deterministic synthetic fixture for executable prototype verification.

IMPORTANT: labels produced here are synthetic fixture labels used only to verify
that training/evaluation/replay code executes.  They are never research T5
validation labels and cannot be accepted by the real label ledger validator.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

FIXTURE_NOTE = (
    "synthetic_pipeline_fixture_not_real_T5_labels; used only to verify the "
    "executable surrogate optimization/evaluation path"
)
DEFAULT_GROUPS = {
    "structural": [
        "l1_utilization",
        "l3_utilization",
        "collision_l3",
        "gate_overall_collapse",
    ],
    "behavior": [
        "beh_prefix_lift_abs",
        "beh_prefix_lift_ratio",
        "beh_spearman_prefix_vs_nextdist",
    ],
    "sequence": [
        "seq_full_id_accuracy",
        "seq_l3_nll_bits",
        "seq_full_id_nll_gain_bits",
    ],
}


def _sign_for(name: str) -> float:
    negative_terms = ("collision", "nll_bits", "backoff_rate", "regret")
    return -1.0 if any(term in name for term in negative_terms) else 1.0


def make_fixture(
    feature_groups: Optional[Dict[str, Sequence[str]]] = None,
    n_families: int = 10,
    per_family: int = 4,
    seed: int = 42,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    if feature_groups:
        groups = {
            name: [str(f) for f in names]
            for name, names in feature_groups.items()
            if name in ("structural", "behavior", "sequence") and names
        }
        if not groups:
            groups = {k: list(v) for k, v in DEFAULT_GROUPS.items()}
    else:
        groups = {k: list(v) for k, v in DEFAULT_GROUPS.items()}
    feature_names: List[str] = []
    feature_group_of: List[str] = []
    for group in ("structural", "behavior", "sequence"):
        for name in groups.get(group, []):
            if name not in feature_names:
                feature_names.append(name)
                feature_group_of.append(group)
    n = n_families * per_family
    X = np.zeros((n, len(feature_names)), dtype=np.float64)
    labels = np.zeros(n, dtype=np.float64)
    families: List[str] = []
    sids: List[str] = []
    group_loadings = {"structural": 0.75, "behavior": 0.65, "sequence": 0.55}
    for family_index in range(n_families):
        family_name = "fixture_family_%02d" % family_index
        family_quality = rng.normal(0.0, 1.0)
        for member in range(per_family):
            index = family_index * per_family + member
            sids.append("fixture_%03d" % index)
            families.append(family_name)
            # A per-candidate latent quality plus a conflicting group shift.
            quality = 0.75 * family_quality + rng.normal(0.0, 0.8)
            group_signal = {
                "structural": rng.normal(0.0, 0.6),
                "behavior": rng.normal(0.0, 0.9),
                "sequence": rng.normal(0.0, 1.0),
            }
            for column, (name, group) in enumerate(zip(feature_names, feature_group_of)):
                loading = group_loadings[group]
                value = loading * quality + 0.75 * group_signal[group]
                value += rng.normal(0.0, 0.35)
                X[index, column] = _sign_for(name) * value
            y_latent = 0.6 * quality + 0.4 * group_signal["sequence"] + 0.2 * group_signal["structural"]
            labels[index] = 0.065 + 0.012 * np.tanh(y_latent) + rng.normal(0.0, 0.0004)
    # Deterministic missing-value edge case to exercise fold-local imputation.
    if X.shape[0] >= 3 and X.shape[1] >= 2:
        X[1, 1] = np.nan
    return {
        "schema": "genrec.sid_ranking_surrogate.fixture/1",
        "evidence_scope": FIXTURE_NOTE,
        "sids": sids,
        "groups": families,
        "labels": labels,
        "X": X,
        "feature_names": feature_names,
        "feature_groups": {
            group: [name for name, g in zip(feature_names, feature_group_of) if g == group]
            for group in ("structural", "behavior", "sequence")
            if any(g == group for g in feature_group_of)
        },
        "seed": seed,
    }
