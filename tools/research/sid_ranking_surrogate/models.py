"""Lightweight CPU ranking surrogates and leakage-safe grouped evaluation."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

TIE_TOL = 1e-12
NEAR_TOL = 0.001
NEAR_PAIR_WEIGHT = 0.5
HARD_BOOST = 2.0
HARD_FRACTION = 0.25
PAIR_CAP_PER_GROUP_PAIR = 2000
MODEL_SCHEMA = "genrec.sid_ranking_surrogate.model/1"
LABEL_SCHEMA = "genrec.sid_ranking_surrogate.labels/1"
EVAL_SCHEMA = "genrec.sid_ranking_surrogate.evaluation/1"


class LabelLeakageError(ValueError):
    """Raised when a label source violates the Issue #1211 label policy."""


class FeaturePipeline:
    """Median imputation + standardisation fitted strictly inside train folds."""

    def __init__(self):
        self.medians: Optional[np.ndarray] = None
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "FeaturePipeline":
        array = np.asarray(X, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError("feature matrix must be 2-D")
        medians = np.zeros(array.shape[1], dtype=np.float64)
        for column in range(array.shape[1]):
            finite = array[:, column][np.isfinite(array[:, column])]
            medians[column] = float(np.median(finite)) if finite.size else 0.0
        filled = self._fill(array, medians)
        means = filled.mean(axis=0)
        stds = filled.std(axis=0)
        stds = np.where(stds > 1e-12, stds, 1.0)
        self.medians = medians
        self.means = means
        self.stds = stds
        return self

    @staticmethod
    def _fill(array: np.ndarray, medians: np.ndarray) -> np.ndarray:
        clean = array.copy()
        bad = ~np.isfinite(clean)
        if bad.any():
            indices = np.where(bad)
            clean[indices] = medians[indices[1]]
        return clean

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.medians is None or self.means is None or self.stds is None:
            raise RuntimeError("FeaturePipeline is not fitted")
        array = np.asarray(X, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError("feature matrix must be 2-D")
        if array.shape[1] != self.medians.size:
            raise ValueError(
                "feature matrix has %d columns, pipeline expects %d"
                % (array.shape[1], self.medians.size)
            )
        filled = self._fill(array, self.medians)
        return (filled - self.means) / self.stds

    def to_dict(self) -> Dict[str, object]:
        return {
            "medians": self.medians.tolist(),
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "FeaturePipeline":
        pipeline = cls()
        pipeline.medians = np.asarray(payload["medians"], dtype=np.float64)
        pipeline.means = np.asarray(payload["means"], dtype=np.float64)
        pipeline.stds = np.asarray(payload["stds"], dtype=np.float64)
        return pipeline


def build_pairs(
    y: np.ndarray,
    groups: Optional[Sequence[str]] = None,
    tie_tol: float = TIE_TOL,
    near_tol: float = NEAR_TOL,
    near_weight: float = NEAR_PAIR_WEIGHT,
    max_per_group_pair: Optional[int] = PAIR_CAP_PER_GROUP_PAIR,
    max_pairs: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Construct deterministic candidate pairs and pairwise supervision arrays.

    Exact/near ties: |R_i-R_j| <= tie_tol excluded (not a hard label); near
    non-tie pairs (<= near_tol) get a predeclared lower weight.  Pairs are
    capped per unordered family-pair category so a single large family cannot
    dominate the pair sample.
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    i_all, j_all = np.triu_indices(n, 1)
    delta = y[i_all] - y[j_all]
    keep = np.abs(delta) > tie_tol
    i_all, j_all, delta = i_all[keep], j_all[keep], delta[keep]
    if groups is None:
        group_array = np.asarray(["__all__"] * n, dtype=object)
    else:
        group_array = np.asarray([str(g) for g in groups], dtype=object)
        if group_array.size != n:
            raise ValueError("groups length must equal labels length")
    rng = np.random.default_rng(seed)
    if max_per_group_pair is not None and i_all.size:
        left = group_array[i_all]
        right = group_array[j_all]
        category = np.where(
            left <= right,
            np.char.add(np.char.add(left.astype(str), "|"), right.astype(str)),
            np.char.add(np.char.add(right.astype(str), "|"), left.astype(str)),
        )
        keep_indices = []
        for cat in np.unique(category):
            indices = np.flatnonzero(category == cat)
            if indices.size > max_per_group_pair:
                chosen = rng.choice(indices, size=max_per_group_pair, replace=False)
                chosen.sort()
                indices = chosen
            keep_indices.append(indices)
        selected = (
            np.concatenate(keep_indices)
            if keep_indices else np.array([], dtype=np.int64)
        )
    else:
        selected = np.arange(i_all.size, dtype=np.int64)
    if max_pairs is not None and selected.size > max_pairs:
        selected = rng.choice(selected, size=max_pairs, replace=False)
    selected.sort()
    i = i_all[selected]
    j = j_all[selected]
    delta = delta[selected]
    sign = np.sign(delta).astype(np.float64)
    weight = np.where(np.abs(delta) <= near_tol, near_weight, 1.0).astype(np.float64)
    return {
        "i": i,
        "j": j,
        "delta": delta,
        "sign": sign,
        "weight": weight,
        "near": np.abs(delta) <= near_tol,
        "n_total_pairs": int(n * (n - 1) // 2),
        "n_tie_excluded": int(n * (n - 1) // 2 - np.count_nonzero(keep)),
        "n_pairs": int(i.size),
    }


def select_hard_pair_mask(
    oof_scores: np.ndarray,
    y: np.ndarray,
    pairs: Dict[str, object],
    hard_fraction: float = HARD_FRACTION,
) -> np.ndarray:
    """Flag pairs misordered or low-margin by training-fold OOF scores."""
    scores = np.asarray(oof_scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    i = np.asarray(pairs["i"], dtype=np.int64)
    j = np.asarray(pairs["j"], dtype=np.int64)
    true_sign = np.sign(y[i] - y[j])
    pred_delta = scores[i] - scores[j]
    wrong = (np.sign(pred_delta) != true_sign) | (np.abs(pred_delta) <= TIE_TOL)
    margin = np.abs(pred_delta)
    if margin.size == 0:
        return wrong
    threshold = float(np.quantile(margin, max(0.0, min(1.0, hard_fraction))))
    return wrong | (margin <= threshold)


class RidgeRegressor:
    model_type = "ridge_regression"

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.pipeline = FeaturePipeline()
        self.weights: Optional[np.ndarray] = None
        self.intercept: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressor":
        Xs = self.pipeline.fit(X).transform(X)
        y = np.asarray(y, dtype=np.float64)
        mean_y = float(y.mean())
        centered = y - mean_y
        gram = Xs.T @ Xs + self.alpha * np.eye(Xs.shape[1])
        rhs = Xs.T @ centered
        try:
            self.weights = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            self.weights = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        self.intercept = mean_y
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("RidgeRegressor is not fitted")
        Xs = self.pipeline.transform(X)
        return Xs @ self.weights + self.intercept

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": MODEL_SCHEMA,
            "model_type": self.model_type,
            "alpha": self.alpha,
            "weights": self.weights.tolist() if self.weights is not None else None,
            "intercept": self.intercept,
            "pipeline": self.pipeline.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "RidgeRegressor":
        model = cls(alpha=float(payload.get("alpha", 1.0)))
        model.weights = np.asarray(payload["weights"], dtype=np.float64)
        model.intercept = float(payload["intercept"])
        model.pipeline = FeaturePipeline.from_dict(payload["pipeline"])
        return model


class PairwiseLinearSurrogate:
    model_type = "pairwise_logistic_linear"

    def __init__(
        self,
        l2: float = 1e-3,
        tie_tol: float = TIE_TOL,
        near_tol: float = NEAR_TOL,
        near_weight: float = NEAR_PAIR_WEIGHT,
        max_per_group_pair: Optional[int] = PAIR_CAP_PER_GROUP_PAIR,
        max_pairs: Optional[int] = None,
        seed: int = 42,
        max_iter: int = 500,
        hard_boost: float = HARD_BOOST,
        hard_fraction: float = HARD_FRACTION,
    ):
        self.l2 = float(l2)
        self.tie_tol = float(tie_tol)
        self.near_tol = float(near_tol)
        self.near_weight = float(near_weight)
        self.max_per_group_pair = max_per_group_pair
        self.max_pairs = max_pairs
        self.seed = int(seed)
        self.max_iter = int(max_iter)
        self.hard_boost = float(hard_boost)
        self.hard_fraction = float(hard_fraction)
        self.pipeline = FeaturePipeline()
        self.weights: Optional[np.ndarray] = None
        self.pair_diagnostics: Dict[str, object] = {}

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[Sequence[str]] = None,
        oof_scores: Optional[np.ndarray] = None,
        use_hard: bool = False,
    ) -> "PairwiseLinearSurrogate":
        Xs = self.pipeline.fit(X).transform(X)
        y = np.asarray(y, dtype=np.float64)
        pairs = build_pairs(
            y,
            groups=groups,
            tie_tol=self.tie_tol,
            near_tol=self.near_tol,
            near_weight=self.near_weight,
            max_per_group_pair=self.max_per_group_pair,
            max_pairs=self.max_pairs,
            seed=self.seed,
        )
        i = np.asarray(pairs["i"], dtype=np.int64)
        j = np.asarray(pairs["j"], dtype=np.int64)
        if i.size == 0:
            raise ValueError("no non-tied training pairs available")
        sign = np.asarray(pairs["sign"], dtype=np.float64)
        weight = np.asarray(pairs["weight"], dtype=np.float64).copy()
        self.pair_diagnostics = {}
        if use_hard:
            if oof_scores is None:
                raise ValueError("hard-sample training requires training-fold OOF scores")
            hard = select_hard_pair_mask(
                np.asarray(oof_scores, dtype=np.float64),
                y,
                pairs,
                hard_fraction=self.hard_fraction,
            )
            weight = weight * np.where(hard, self.hard_boost, 1.0)
            self.pair_diagnostics["n_hard_pairs"] = int(hard.sum())
        self.pair_diagnostics.update(
            {
                "n_training_pairs": int(i.size),
                "n_unique_candidates": int(y.size),
                "n_tie_excluded": int(pairs["n_tie_excluded"]),
                "n_near_pairs": int(np.asarray(pairs["near"]).sum()),
                "n_pairs_total_possible": int(pairs["n_total_pairs"]),
            }
        )
        difference = (Xs[i] - Xs[j]).astype(np.float64)
        weight_sum = float(weight.sum())
        if weight_sum <= 0:
            raise ValueError("pair weights sum to zero")

        def objective(w):
            margin = difference @ w
            z = -sign * margin
            loss = np.logaddexp(0.0, z)
            value = float((weight * loss).sum() / weight_sum)
            value += 0.5 * self.l2 * float(np.dot(w, w))
            return value

        def gradient(w):
            margin = difference @ w
            z = -sign * margin
            sigmoid = np.where(
                z >= 0,
                1.0 / (1.0 + np.exp(-z)),
                np.exp(z) / (1.0 + np.exp(z)),
            )
            coeff = -weight * sign * sigmoid / weight_sum
            return difference.T @ coeff + self.l2 * w

        try:
            from scipy.optimize import minimize

            result = minimize(
                objective,
                np.zeros(Xs.shape[1], dtype=np.float64),
                jac=gradient,
                method="L-BFGS-B",
                options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-9},
            )
            self.weights = np.asarray(result.x, dtype=np.float64)
            self.pair_diagnostics["optimizer_success"] = bool(result.success)
            self.pair_diagnostics["optimizer_message"] = str(result.message)
            self.pair_diagnostics["final_pair_loss"] = float(result.fun)
        except Exception:
            w = np.zeros(Xs.shape[1], dtype=np.float64)
            for _ in range(1000):
                grad = gradient(w)
                if np.linalg.norm(grad) < 1e-8:
                    break
                w = w - 0.5 * grad / max(1.0, np.linalg.norm(grad))
            self.weights = w
            self.pair_diagnostics["optimizer_success"] = False
            self.pair_diagnostics["optimizer_message"] = "numpy fallback"
            self.pair_diagnostics["final_pair_loss"] = objective(w)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("PairwiseLinearSurrogate is not fitted")
        Xs = self.pipeline.transform(X)
        return Xs @ self.weights

    def pair_loss(
        self, X: np.ndarray, y: np.ndarray, pairs: Optional[Dict[str, object]] = None
    ) -> float:
        if self.weights is None:
            raise RuntimeError("PairwiseLinearSurrogate is not fitted")
        if pairs is None:
            pairs = build_pairs(y, max_per_group_pair=None, max_pairs=None)
        Xs = self.pipeline.transform(X)
        i = np.asarray(pairs["i"], dtype=np.int64)
        j = np.asarray(pairs["j"], dtype=np.int64)
        sign = np.asarray(pairs["sign"], dtype=np.float64)
        weight = np.asarray(pairs["weight"], dtype=np.float64)
        margins = Xs[i] @ self.weights - Xs[j] @ self.weights
        loss = np.logaddexp(0.0, -sign * margins)
        return float((weight * loss).sum() / max(weight.sum(), 1e-12))

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": MODEL_SCHEMA,
            "model_type": self.model_type,
            "config": {
                "l2": self.l2,
                "tie_tol": self.tie_tol,
                "near_tol": self.near_tol,
                "near_weight": self.near_weight,
                "max_per_group_pair": self.max_per_group_pair,
                "max_pairs": self.max_pairs,
                "seed": self.seed,
                "max_iter": self.max_iter,
                "hard_boost": self.hard_boost,
                "hard_fraction": self.hard_fraction,
            },
            "weights": self.weights.tolist() if self.weights is not None else None,
            "pipeline": self.pipeline.to_dict(),
            "pair_diagnostics": self.pair_diagnostics,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "PairwiseLinearSurrogate":
        cfg = payload.get("config") or {}
        model = cls(
            l2=float(cfg.get("l2", 1e-3)),
            tie_tol=float(cfg.get("tie_tol", TIE_TOL)),
            near_tol=float(cfg.get("near_tol", NEAR_TOL)),
            near_weight=float(cfg.get("near_weight", NEAR_PAIR_WEIGHT)),
            max_per_group_pair=cfg.get("max_per_group_pair", PAIR_CAP_PER_GROUP_PAIR),
            max_pairs=cfg.get("max_pairs"),
            seed=int(cfg.get("seed", 42)),
            max_iter=int(cfg.get("max_iter", 500)),
            hard_boost=float(cfg.get("hard_boost", HARD_BOOST)),
            hard_fraction=float(cfg.get("hard_fraction", HARD_FRACTION)),
        )
        model.weights = np.asarray(payload["weights"], dtype=np.float64)
        model.pipeline = FeaturePipeline.from_dict(payload["pipeline"])
        model.pair_diagnostics = dict(payload.get("pair_diagnostics") or {})
        return model


SINGLE_METRIC_DIRECTIONS = {
    "gate_layer_utilization_min": 1.0,
    "gate_overall_collapse": -1.0,
    "l1_utilization": 1.0,
    "l2_utilization": 1.0,
    "l3_utilization": 1.0,
    "collision_l3": -1.0,
    "beh_prefix_lift_abs": 1.0,
    "beh_spearman_prefix_vs_nextdist": 1.0,
    "seq_l3_nll_bits": -1.0,
    "seq_full_id_nll_bits": -1.0,
    "seq_full_id_nll_gain_bits": 1.0,
    "seq_full_id_accuracy": 1.0,
}


def single_metric_scores(
    feature_names: Sequence[str],
    X: np.ndarray,
    metric: str,
    direction: Optional[float] = None,
) -> np.ndarray:
    if metric not in feature_names:
        raise KeyError("unknown metric feature: %s" % metric)
    if direction is None:
        if metric not in SINGLE_METRIC_DIRECTIONS:
            raise ValueError("direction must be declared for non-predefined metric %s" % metric)
        direction = SINGLE_METRIC_DIRECTIONS[metric]
    column = list(feature_names).index(metric)
    values = np.asarray(X[:, column], dtype=np.float64)
    if not np.isfinite(values).all():
        finite = values[np.isfinite(values)]
        fill = float(np.median(finite)) if finite.size else 0.0
        values = np.where(np.isfinite(values), values, fill)
    return float(direction) * values


def grouped_folds(
    groups: Sequence[str],
    n_splits: Optional[int] = None,
    seed: int = 42,
    leave_one_out_max: int = 10,
) -> List[Dict[str, object]]:
    """Deterministic group splits; no family crosses train/evaluation folds."""
    group_array = np.asarray([str(g) for g in groups], dtype=object)
    unique = sorted(set(group_array.tolist()))
    if len(unique) < 2:
        raise ValueError("grouped evaluation requires at least 2 independent families")
    folds = []
    if n_splits is None and len(unique) <= leave_one_out_max:
        for held in unique:
            test_idx = np.flatnonzero(group_array == held)
            train_idx = np.flatnonzero(group_array != held)
            folds.append(
                {"held_out_groups": [held], "train_idx": train_idx, "test_idx": test_idx}
            )
        return folds
    if n_splits is None:
        n_splits = min(5, len(unique))
    rng = np.random.default_rng(seed)
    shuffled = list(unique)
    rng.shuffle(shuffled)
    assigned = [[] for _ in range(n_splits)]
    sizes = [0] * n_splits
    for group in shuffled:
        count = int(np.count_nonzero(group_array == group))
        target = int(np.argmin(sizes))
        assigned[target].append(group)
        sizes[target] += count
    for fold_groups in assigned:
        if not fold_groups:
            continue
        mask = np.isin(group_array, fold_groups)
        folds.append(
            {
                "held_out_groups": sorted(fold_groups),
                "train_idx": np.flatnonzero(~mask),
                "test_idx": np.flatnonzero(mask),
            }
        )
    return folds


def validate_label_ledger(
    ledger: Dict[str, object],
    feature_sids: Sequence[str],
    dataset: Optional[str] = None,
) -> Dict[str, float]:
    """Fail-closed validation of supervision provenance and label isolation."""
    if not isinstance(ledger, dict):
        raise LabelLeakageError("label ledger must be a JSON object")
    if ledger.get("schema") != LABEL_SCHEMA:
        raise LabelLeakageError("label ledger schema mismatch: %r" % (ledger.get("schema"),))
    if ledger.get("label_kind") != "validation_recall@10":
        raise LabelLeakageError(
            "only validation_recall@10 supervision is allowed; got %r"
            % (ledger.get("label_kind"),)
        )
    if ledger.get("evaluation_split") != "valid":
        raise LabelLeakageError("labels must come from the validation split")
    if dataset is not None and ledger.get("dataset") != dataset:
        raise LabelLeakageError(
            "label dataset %r does not match feature dataset %r"
            % (ledger.get("dataset"), dataset)
        )
    if ledger.get("fixture_synthetic") is True:
        raise LabelLeakageError("synthetic fixture labels cannot be used as real supervision")
    raw = ledger.get("labels")
    if not isinstance(raw, dict):
        raise LabelLeakageError("label ledger has no labels object")
    known = set(feature_sids)
    labels: Dict[str, float] = {}
    for sid, value in raw.items():
        if str(sid) not in known:
            raise LabelLeakageError("label for unknown candidate: %r" % (sid,))
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LabelLeakageError("non-numeric label for %r: %r" % (sid, value))
        number = float(value)
        if not math.isfinite(number) or number < 0.0 or number > 1.0:
            raise LabelLeakageError("label out of [0,1] for %r: %r" % (sid, value))
        labels[str(sid)] = number
    if not labels:
        raise LabelLeakageError("label ledger is empty")
    return labels


def evaluate_ranking(
    y_true: Sequence[float],
    scores: Sequence[float],
    groups: Optional[Sequence[str]] = None,
    near_tol: float = NEAR_TOL,
    n_boot: int = 0,
    seed: int = 42,
) -> Dict[str, object]:
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("y_true and scores must be equal-length 1-D arrays")
    if not np.isfinite(y).all() or not np.isfinite(s).all():
        raise ValueError("evaluation arrays must be finite")
    n = y.size
    result: Dict[str, object] = {"n": int(n)}
    if n < 2:
        result.update(
            {
                "kendall_tau_b": None,
                "spearman": None,
                "pairwise_accuracy": None,
                "near_pair_accuracy": None,
                "far_pair_accuracy": None,
                "top1_hit": None,
                "top1_regret": None,
                "top3_contains_best": None,
            }
        )
        return result
    try:
        from scipy.stats import kendalltau, spearmanr

        tau = kendalltau(y, s).statistic
        rho = spearmanr(y, s).statistic
    except Exception:
        tau = None
        rho = None
    result["kendall_tau_b"] = (
        float(tau) if tau is not None and math.isfinite(float(tau)) else None
    )
    result["spearman"] = (
        float(rho) if rho is not None and math.isfinite(float(rho)) else None
    )
    i, j = np.triu_indices(n, 1)
    dy = y[i] - y[j]
    ds = s[i] - s[j]
    valid = np.abs(dy) > TIE_TOL
    if valid.any():
        correct = np.sign(ds[valid]) == np.sign(dy[valid])
        result["pairwise_accuracy"] = float(correct.mean())
        near_mask = valid & (np.abs(dy) <= near_tol)
        far_mask = valid & (np.abs(dy) > near_tol)
        result["near_pair_accuracy"] = (
            float((np.sign(ds[near_mask]) == np.sign(dy[near_mask])).mean())
            if near_mask.any() else None
        )
        result["far_pair_accuracy"] = (
            float((np.sign(ds[far_mask]) == np.sign(dy[far_mask])).mean())
            if far_mask.any() else None
        )
    else:
        result["pairwise_accuracy"] = None
        result["near_pair_accuracy"] = None
        result["far_pair_accuracy"] = None
    best = int(np.argmax(s))
    max_y = float(y.max())
    result["top1_hit"] = bool(y[best] >= max_y - TIE_TOL)
    result["top1_regret"] = float(max_y - y[best])
    k = min(3, n)
    top_k = np.argsort(-s, kind="stable")[:k]
    result["top3_contains_best"] = bool((y[top_k] >= max_y - TIE_TOL).any())
    if n_boot > 0 and groups is not None:
        group_array = np.asarray([str(g) for g in groups], dtype=object)
        unique = sorted(set(group_array.tolist()))
        if len(unique) >= 3:
            rng = np.random.default_rng(seed)
            samples = {"kendall_tau_b": [], "pairwise_accuracy": [], "top1_regret": []}
            for _ in range(int(n_boot)):
                picked = rng.choice(unique, size=len(unique), replace=True)
                indices = np.concatenate(
                    [np.flatnonzero(group_array == g) for g in picked]
                )
                sub = evaluate_ranking(y[indices], s[indices], near_tol=near_tol, n_boot=0)
                for key in samples:
                    if sub.get(key) is not None:
                        samples[key].append(float(sub[key]))
            intervals = {}
            for key, values in samples.items():
                if len(values) >= 10:
                    intervals[key] = [
                        float(np.quantile(values, 0.025)),
                        float(np.quantile(values, 0.975)),
                    ]
                else:
                    intervals[key] = None
            result["group_bootstrap_95ci"] = intervals
            result["n_bootstrap_draws"] = int(n_boot)
            result["n_groups"] = len(unique)
        else:
            result["group_bootstrap_95ci"] = None
            result["n_groups"] = len(unique)
    return result


def inner_oof_scores(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str],
    seed: int = 42,
) -> Optional[np.ndarray]:
    """Grouped OOF predictions used only for hard-pair mining inside a training fold."""
    try:
        folds = grouped_folds(groups, seed=seed)
    except ValueError:
        return None
    oof = np.zeros(len(y), dtype=np.float64)
    for fold in folds:
        train_idx = fold["train_idx"]
        test_idx = fold["test_idx"]
        model = RidgeRegressor(alpha=1.0).fit(X[train_idx], y[train_idx])
        oof[test_idx] = model.predict(X[test_idx])
    return oof


def fit_and_predict_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: Sequence[str],
    X_test: np.ndarray,
    model_kind: str,
    strategy: str = "uniform",
    feature_names: Optional[Sequence[str]] = None,
    seed: int = 42,
):
    if model_kind == "ridge":
        model = RidgeRegressor(alpha=1.0).fit(X_train, y_train)
        return model.predict(X_test), model
    if model_kind != "pairwise":
        raise ValueError("unknown model kind: %s" % model_kind)
    if strategy not in ("uniform", "balanced", "hard"):
        raise ValueError("unknown pair strategy: %s" % strategy)
    max_per = PAIR_CAP_PER_GROUP_PAIR if strategy in ("balanced", "hard") else None
    model = PairwiseLinearSurrogate(max_per_group_pair=max_per, seed=seed)
    oof_scores = None
    if strategy == "hard":
        oof_scores = inner_oof_scores(X_train, y_train, groups_train, seed=seed)
        if oof_scores is None:
            strategy = "balanced"
    model.fit(
        X_train,
        y_train,
        groups=groups_train,
        oof_scores=oof_scores,
        use_hard=(strategy == "hard"),
    )
    return model.predict(X_test), model


def grouped_cv_evaluate(
    X: np.ndarray,
    y: Sequence[float],
    groups: Sequence[str],
    feature_names: Sequence[str],
    model_kind: str = "pairwise",
    strategy: str = "uniform",
    n_splits: Optional[int] = None,
    seed: int = 42,
    near_tol: float = NEAR_TOL,
    n_boot: int = 100,
) -> Dict[str, object]:
    """Strict grouped CV: scaler, model, hard mining and any selection stay in train."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    group_array = np.asarray([str(g) for g in groups], dtype=object)
    if X.shape[0] != y.size or group_array.size != y.size:
        raise ValueError("X, y and groups must have the same number of candidates")
    start = time.perf_counter()
    folds = grouped_folds(group_array, n_splits=n_splits, seed=seed)
    oof_scores = np.full(y.size, np.nan, dtype=np.float64)
    fold_reports = []
    for fold_index, fold in enumerate(folds):
        train_idx = np.asarray(fold["train_idx"], dtype=np.int64)
        test_idx = np.asarray(fold["test_idx"], dtype=np.int64)
        pred, model = fit_and_predict_fold(
            X[train_idx],
            y[train_idx],
            group_array[train_idx],
            X[test_idx],
            model_kind=model_kind,
            strategy=strategy,
            feature_names=feature_names,
            seed=seed + fold_index,
        )
        oof_scores[test_idx] = pred
        fold_report = {
            "held_out_groups": fold["held_out_groups"],
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "metrics": evaluate_ranking(y[test_idx], pred, near_tol=near_tol),
        }
        if hasattr(model, "pair_diagnostics"):
            fold_report["pair_diagnostics"] = model.pair_diagnostics
        fold_reports.append(fold_report)
    if not np.isfinite(oof_scores).all():
        raise RuntimeError("grouped CV did not produce finite scores for every candidate")
    oof_metrics = evaluate_ranking(
        y,
        oof_scores,
        groups=group_array,
        near_tol=near_tol,
        n_boot=n_boot,
        seed=seed,
    )
    return {
        "schema": EVAL_SCHEMA,
        "model": model_kind,
        "strategy": strategy,
        "features": list(feature_names),
        "n_candidates": int(y.size),
        "n_groups": int(len(set(group_array.tolist()))),
        "n_folds": len(folds),
        "folds": fold_reports,
        "oof_scores": oof_scores.tolist(),
        "oof_metrics": oof_metrics,
        "cpu_seconds": float(time.perf_counter() - start),
    }


def write_model(path: Path, model) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_model(path: Path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != MODEL_SCHEMA:
        raise ValueError("unsupported model schema: %r" % (payload.get("schema"),))
    model_type = payload.get("model_type")
    if model_type == PairwiseLinearSurrogate.model_type:
        return PairwiseLinearSurrogate.from_dict(payload), payload
    if model_type == RidgeRegressor.model_type:
        return RidgeRegressor.from_dict(payload), payload
    raise ValueError("unsupported model_type: %r" % (model_type,))
