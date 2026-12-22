"""Offline budget-replay simulation for Issue #1211.

This is an offline label-reveal replay on a fixed pool, not an online Agent/T5
cost experiment.  Strategies only observe labels through the oracle's revealed
set; the full label vector is used exclusively by the evaluator for regret.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import models as M

REPLAY_SCHEMA = "genrec.sid_ranking_surrogate.budget_replay/1"


class ReplayOracle:
    def __init__(self, labels: np.ndarray):
        self._labels = np.asarray(labels, dtype=np.float64).copy()
        self._revealed = {}
        self.reveal_count = 0

    def reveal(self, index: int, count: bool = True) -> float:
        index = int(index)
        if index < 0 or index >= self._labels.size:
            raise IndexError("candidate index out of range")
        if index not in self._revealed:
            self._revealed[index] = float(self._labels[index])
            if count:
                self.reveal_count += 1
        return self._revealed[index]

    def known_indices(self) -> np.ndarray:
        return np.asarray(sorted(self._revealed), dtype=np.int64)

    def known_labels(self) -> np.ndarray:
        return np.asarray(
            [self._revealed[int(i)] for i in sorted(self._revealed)], dtype=np.float64
        )

    def known_count(self) -> int:
        return len(self._revealed)


def _predict_ridge(X_known: np.ndarray, y_known: np.ndarray, X_pool: np.ndarray) -> np.ndarray:
    if y_known.size < 2 or float(np.std(y_known)) <= 1e-12:
        return np.zeros(X_pool.shape[0], dtype=np.float64)
    model = M.RidgeRegressor(alpha=1.0).fit(X_known, y_known)
    return model.predict(X_pool)


def _predict_ensemble_uncertainty(
    X_known: np.ndarray,
    y_known: np.ndarray,
    X_pool: np.ndarray,
    rng: np.random.Generator,
    n_members: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    if y_known.size < 3:
        mean = _predict_ridge(X_known, y_known, X_pool)
        return mean, np.zeros_like(mean)
    predictions = []
    n = y_known.size
    for _ in range(n_members):
        sample = rng.integers(0, n, size=n)
        predictions.append(_predict_ridge(X_known[sample], y_known[sample], X_pool))
    stack = np.stack(predictions, axis=0)
    return stack.mean(axis=0), stack.std(axis=0)


def _choose_random(remaining: np.ndarray, rng: np.random.Generator) -> int:
    if remaining.size == 0:
        raise RuntimeError("no remaining candidates")
    return int(remaining[int(rng.integers(remaining.size))])


def replay_budget(
    X: np.ndarray,
    y_true: Sequence[float],
    feature_names: Sequence[str],
    initial_indices: Sequence[int],
    budget: int,
    strategies: Optional[Sequence[str]] = None,
    seed: int = 42,
    beta: float = 1.0,
    epsilon: float = 0.1,
) -> Dict[str, object]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    n = y.size
    if X.shape[0] != n:
        raise ValueError("X and labels must have the same number of rows")
    initial = sorted(set(int(i) for i in initial_indices))
    if any(i < 0 or i >= n for i in initial):
        raise ValueError("initial index out of range")
    if budget < 0:
        raise ValueError("budget must be non-negative")
    if len(initial) + budget > n:
        raise ValueError("initial set + budget exceeds candidate pool")
    if strategies is None:
        strategies = [
            "random",
            "single_metric:l1_utilization",
            "static_surrogate",
            "adaptive_surrogate",
            "adaptive_hybrid",
        ]
    full_best = float(y.max())
    reports = {}
    for strategy in strategies:
        rng = np.random.default_rng(seed)
        oracle = ReplayOracle(y)
        for index in initial:
            oracle.reveal(index, count=False)
        curve_best = [float(y[initial].max())] if initial else [None]
        curve_regret = [float(full_best - y[initial].max())] if initial else [None]
        chosen = []
        static_scores = None
        if strategy == "static_surrogate":
            known_idx = oracle.known_indices()
            model = M.RidgeRegressor(alpha=1.0).fit(X[known_idx], oracle.known_labels())
            static_scores = model.predict(X)
        metric_scores = None
        if strategy.startswith("single_metric:"):
            metric_name = strategy.split(":", 1)[1]
            metric_scores = M.single_metric_scores(feature_names, X, metric_name)
        for _ in range(int(budget)):
            remaining = np.asarray(
                [i for i in range(n) if i not in set(oracle.known_indices().tolist())],
                dtype=np.int64,
            )
            if remaining.size == 0:
                raise RuntimeError("pool exhausted before budget")
            if strategy == "random":
                pick = _choose_random(remaining, rng)
            elif strategy.startswith("single_metric:"):
                values = metric_scores[remaining]
                pick = int(remaining[int(np.argmax(values))])
            elif strategy == "static_surrogate":
                values = static_scores[remaining]
                pick = int(remaining[int(np.argmax(values))])
            else:
                known_idx = oracle.known_indices()
                known_y = oracle.known_labels()
                if strategy == "adaptive_surrogate":
                    values = _predict_ridge(X[known_idx], known_y, X[remaining])
                    pick = int(remaining[int(np.argmax(values))])
                elif strategy == "adaptive_ucb":
                    mean, std = _predict_ensemble_uncertainty(
                        X[known_idx], known_y, X[remaining], rng
                    )
                    pick = int(remaining[int(np.argmax(mean + beta * std))])
                elif strategy == "adaptive_hybrid":
                    if rng.random() < epsilon:
                        pick = _choose_random(remaining, rng)
                    else:
                        mean, std = _predict_ensemble_uncertainty(
                            X[known_idx], known_y, X[remaining], rng
                        )
                        pick = int(remaining[int(np.argmax(mean + beta * std))])
                else:
                    raise ValueError("unknown replay strategy: %s" % strategy)
            oracle.reveal(pick, count=True)
            chosen.append(pick)
            best_known = float(oracle.known_labels().max())
            curve_best.append(best_known)
            curve_regret.append(float(full_best - best_known))
        reports[strategy] = {
            "strategy": strategy,
            "budget": int(budget),
            "initial_count": len(initial),
            "revealed_count": int(oracle.known_count()),
            "reveal_calls": int(oracle.reveal_count),
            "chosen_indices": chosen,
            "best_label_curve": curve_best,
            "regret_curve": curve_regret,
            "final_best_label": curve_best[-1],
            "final_regret": curve_regret[-1],
        }
    return {
        "schema": REPLAY_SCHEMA,
        "n_candidates": int(n),
        "initial_count": len(initial),
        "budget": int(budget),
        "fixed_pool": True,
        "label_peeking_allowed": False,
        "not_an_online_agent_or_T5_cost_experiment": True,
        "beta": float(beta),
        "epsilon": float(epsilon),
        "seed": int(seed),
        "strategies": reports,
    }
