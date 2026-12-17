#!/usr/bin/env python3
"""CPU-only diagnostic computations for the Stage4 MCP server.

The service layer (stdlib-only, system python3) invokes this worker with
genrec_env_v2 so numpy/pyarrow are available.  The worker reads immutable
training artifacts, never launches training, and never touches test labels.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_target(path: str):
    payload = np.load(path, allow_pickle=True)
    coords = np.asarray(payload["coords"], dtype=np.float64)
    valid = np.asarray(payload["valid"]).astype(bool).reshape(-1)
    item_ids = np.asarray(payload["item_ids"], dtype=np.int64).reshape(-1)
    if coords.ndim != 2 or coords.shape[0] != item_ids.shape[0] or valid.shape[0] != item_ids.shape[0]:
        raise ValueError(f"invalid target arrays in {path}")
    norms = np.linalg.norm(coords, axis=1)
    header = {}
    for key in (
        "coord_dim", "event_count", "catalog_size", "target_space", "curvature",
        "content_digest", "seed",
    ):
        if key in payload.files:
            value = payload[key]
            header[key] = str(value.item()) if value.ndim == 0 else None
    return coords, valid, item_ids, norms, header


def _unit_rows(values: np.ndarray, norms: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    good = norms > 1e-12
    out[good] = (values[good] / norms[good, None]).astype(np.float32)
    return out


def _load_validation(path: Path):
    table = pq.read_table(path, columns=["history", "target"])
    histories = table.column("history").to_pylist()
    targets = np.asarray(table.column("target").to_pylist(), dtype=np.int64)
    return histories, targets


def _popularity(train_path: Path, max_item_id: int) -> np.ndarray:
    table = pq.read_table(train_path, columns=["target"])
    targets = np.asarray(table.column("target").to_pylist(), dtype=np.int64)
    counts = np.zeros(max(int(max_item_id), 0) + 1, dtype=np.int64)
    if targets.size:
        in_range = targets[(targets >= 0) & (targets < counts.size)]
        np.add.at(counts, in_range, 1)
    return counts


def _mcnemar_p(pos: int, neg: int) -> float:
    n = int(pos) + int(neg)
    if n == 0:
        return 1.0
    if n > 1000:
        z = (abs(int(pos) - int(neg)) - 1.0) / math.sqrt(n)
        z = max(z, 0.0)
        return float(min(1.0, math.erfc(z / math.sqrt(2.0))))
    tail = sum(math.comb(n, k) for k in range(0, min(int(pos), int(neg)) + 1))
    return float(min(1.0, 2.0 * tail / (2.0 ** n)))


def _delta_summary(candidate: np.ndarray, baseline: np.ndarray, *, seed: int = 0,
                   bootstrap: int = 1000) -> dict:
    candidate = np.asarray(candidate, dtype=bool).reshape(-1)
    baseline = np.asarray(baseline, dtype=bool).reshape(-1)
    n = int(candidate.size)
    if n == 0:
        return {"n": 0, "candidate_hits": 0, "baseline_hits": 0,
                "candidate_rate": None, "baseline_rate": None,
                "delta": None, "delta_pp": None, "discordant": {"candidate_only": 0, "baseline_only": 0},
                "mcnemar_p": None, "bootstrap_ci95_pp": None}
    c_hits = int(candidate.sum())
    b_hits = int(baseline.sum())
    candidate_only = int(np.sum(candidate & ~baseline))
    baseline_only = int(np.sum(~candidate & baseline))
    zero = n - candidate_only - baseline_only
    probs = [candidate_only / n, baseline_only / n, zero / n]
    # deterministic paired bootstrap over {-1, 0, +1} hit differences
    rng = np.random.default_rng(int(seed))
    draws = rng.multinomial(n, probs, size=int(bootstrap))
    means_pp = (draws[:, 0] - draws[:, 1]) / float(n) * 100.0
    ci = [float(np.quantile(means_pp, 0.025)), float(np.quantile(means_pp, 0.975))]
    delta = (c_hits - b_hits) / float(n)
    return {
        "n": n,
        "candidate_hits": c_hits,
        "baseline_hits": b_hits,
        "candidate_rate": c_hits / float(n),
        "baseline_rate": b_hits / float(n),
        "delta": delta,
        "delta_pp": delta * 100.0,
        "discordant": {
            "candidate_only": candidate_only,
            "baseline_only": baseline_only,
        },
        "mcnemar_p": _mcnemar_p(candidate_only, baseline_only),
        "bootstrap_ci95_pp": ci,
    }


def _paired_levels(candidate_hits: np.ndarray, baseline_hits: np.ndarray,
                   names: list[str], *, seed: int = 0) -> dict:
    return {
        name: _delta_summary(candidate_hits[:, idx], baseline_hits[:, idx], seed=seed + idx)
        for idx, name in enumerate(names)
    }


def _topk_hits(anchors: np.ndarray, catalog: np.ndarray, target_cols: np.ndarray,
               ks: tuple[int, ...], chunk: int = 512,
               self_cols: np.ndarray | None = None) -> np.ndarray:
    anchors = np.asarray(anchors, dtype=np.float32)
    catalog = np.asarray(catalog, dtype=np.float32)
    target_cols = np.asarray(target_cols, dtype=np.int64)
    n, ncat = anchors.shape[0], catalog.shape[0]
    hits = np.zeros((n, len(ks)), dtype=np.uint8)
    if n == 0:
        return hits
    maxk = min(max(ks), ncat)
    for start in range(0, n, int(chunk)):
        end = min(start + int(chunk), n)
        logits = anchors[start:end] @ catalog.T
        if self_cols is not None:
            rows = np.arange(end - start)
            logits[rows, self_cols[start:end]] = -np.inf
        part = np.argpartition(-logits, kth=maxk - 1, axis=1)[:, :maxk]
        values = np.take_along_axis(logits, part, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        top = np.take_along_axis(part, order, axis=1)
        for col, k in enumerate(ks):
            if int(k) >= ncat:
                hits[start:end, col] = 1
            else:
                hits[start:end, col] = (
                    top[:, :min(int(k), maxk)] == target_cols[start:end, None]
                ).any(axis=1)
    return hits


def _quartile_labels(values: np.ndarray) -> list[str]:
    if values.size == 0:
        return []
    cuts = np.quantile(values, [0.25, 0.5, 0.75])
    buckets = np.digitize(values, cuts, right=False)
    labels = ["Q1_low", "Q2", "Q3", "Q4_high"]
    return [labels[min(int(b), 3)] for b in buckets]


def _strata_summary(candidate_hits: np.ndarray, baseline_hits: np.ndarray,
                    labels: list[str], names: list[str], *, seed: int = 0) -> dict:
    out = {}
    labels_arr = np.asarray(labels, dtype=object)
    for label in sorted(set(labels)):
        mask = labels_arr == label
        idx = np.flatnonzero(mask)
        out[label] = {
            "n": int(idx.size),
            "levels": {
                name: _delta_summary(candidate_hits[idx, j], baseline_hits[idx, j],
                                      seed=seed + j)
                for j, name in enumerate(names)
            },
        }
    return out


def validation_paired(payload: dict) -> dict:
    cand_coords, cand_valid, cand_ids, cand_norms, _ = _load_target(payload["candidate_target"])
    base_coords, base_valid, base_ids, base_norms, _ = _load_target(payload["baseline_target"])
    histories, targets = _load_validation(Path(payload["valid_path"]))
    common_ids = np.intersect1d(cand_ids, base_ids)
    if common_ids.size == 0:
        raise ValueError("no common catalog item ids between candidate and baseline targets")
    cand_map = {int(x): i for i, x in enumerate(cand_ids)}
    base_map = {int(x): i for i, x in enumerate(base_ids)}
    common_col = {int(x): i for i, x in enumerate(common_ids)}
    common_cand_rows = np.asarray([cand_map[int(x)] for x in common_ids], dtype=np.int64)
    common_base_rows = np.asarray([base_map[int(x)] for x in common_ids], dtype=np.int64)
    cand_units_all = _unit_rows(cand_coords, cand_norms)
    base_units_all = _unit_rows(base_coords, base_norms)
    cand_catalog = cand_units_all[common_cand_rows]
    base_catalog = base_units_all[common_base_rows]

    keep_rows = []
    anchor_ids = []
    target_ids = []
    history_lengths = []
    candidate_only_target_valid = 0
    baseline_only_target_valid = 0
    for row_idx, (history, target) in enumerate(zip(histories, targets)):
        if not history:
            continue
        anchor = int(history[-1])
        target = int(target)
        if anchor not in cand_map or anchor not in base_map:
            continue
        if target not in common_col:
            continue
        cand_anchor_row = cand_map[anchor]
        base_anchor_row = base_map[anchor]
        if not (cand_valid[cand_anchor_row] and base_valid[base_anchor_row]):
            continue
        if cand_norms[cand_anchor_row] <= 1e-12 or base_norms[base_anchor_row] <= 1e-12:
            continue
        keep_rows.append(row_idx)
        anchor_ids.append(anchor)
        target_ids.append(target)
        history_lengths.append(len(history))
        cand_target_row = cand_map[target]
        base_target_row = base_map[target]
        candidate_only_target_valid += int(cand_valid[cand_target_row] and not base_valid[base_target_row])
        baseline_only_target_valid += int(base_valid[base_target_row] and not cand_valid[cand_target_row])
    if not keep_rows:
        raise ValueError("no validation event has valid anchors in both candidate and baseline targets")

    anchor_rows_c = np.asarray([cand_map[int(a)] for a in anchor_ids], dtype=np.int64)
    anchor_rows_b = np.asarray([base_map[int(a)] for a in anchor_ids], dtype=np.int64)
    target_cols = np.asarray([common_col[int(t)] for t in target_ids], dtype=np.int64)
    cand_anchor_units = np.zeros((len(keep_rows), cand_coords.shape[1]), dtype=np.float32)
    base_anchor_units = np.zeros((len(keep_rows), base_coords.shape[1]), dtype=np.float32)
    cand_anchor_units[:] = cand_units_all[anchor_rows_c]
    base_anchor_units[:] = base_units_all[anchor_rows_b]

    ks = (1, 5, 10)
    anchor_cols = np.asarray([common_col[int(a)] for a in anchor_ids], dtype=np.int64)
    cand_hits = _topk_hits(cand_anchor_units, cand_catalog, target_cols, ks,
                           self_cols=anchor_cols)
    base_hits = _topk_hits(base_anchor_units, base_catalog, target_cols, ks,
                           self_cols=anchor_cols)
    names = [f"top{k}" for k in ks]
    # Popularity is computed from train targets (interaction counts) for diagnostics.
    pop = _popularity(Path(payload["train_path"]), int(common_ids.max()))
    anchor_popularity = np.asarray([int(pop[int(a)]) if int(a) < pop.size else 0 for a in anchor_ids],
                                   dtype=np.int64)
    pop_labels = _quartile_labels(anchor_popularity)
    len_labels = _quartile_labels(np.asarray(history_lengths, dtype=np.int64))
    summary = {
        "schema": "genrec.stage4.validation_paired/1",
        "method": "unit-normalized cosine top-k on exported target coordinates; common catalog items; self anchor excluded; validation split only",
        "candidate": payload.get("candidate", ""),
        "baseline": payload.get("baseline", ""),
        "n_validation_rows": int(len(histories)),
        "n_events": int(len(keep_rows)),
        "events_dropped": int(len(histories) - len(keep_rows)),
        "catalog_size": int(common_ids.size),
        "ks": list(ks),
        "candidate_target_valid_count": int(cand_valid.sum()),
        "baseline_target_valid_count": int(base_valid.sum()),
        "candidate_only_target_valid_events": int(candidate_only_target_valid),
        "baseline_only_target_valid_events": int(baseline_only_target_valid),
        "levels": _paired_levels(cand_hits, base_hits, names, seed=0),
        "strata": {
            "anchor_popularity_quartile": _strata_summary(cand_hits, base_hits, pop_labels, names, seed=100),
            "history_length_quartile": _strata_summary(cand_hits, base_hits, len_labels, names, seed=200),
        },
    }
    events_path = payload.get("output_npz")
    if events_path:
        out = Path(events_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            event_indices=np.asarray(keep_rows, dtype=np.int64),
            anchor_item_ids=np.asarray(anchor_ids, dtype=np.int64),
            target_item_ids=np.asarray(target_ids, dtype=np.int64),
            candidate_hits=cand_hits,
            baseline_hits=base_hits,
            ks=np.asarray(ks, dtype=np.int64),
            history_lengths=np.asarray(history_lengths, dtype=np.int64),
            anchor_popularity=anchor_popularity,
        )
        summary["events_npz"] = str(out)
        summary["events_npz_sha256"] = _sha256(out)
    return summary


def _load_sids(path: str):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = sorted(data.keys(), key=lambda value: int(value))
    ids = np.asarray([int(key) for key in keys], dtype=np.int64)
    rows = np.asarray([data[key] for key in keys], dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] < 3:
        raise ValueError(f"SID rows must be at least 3 levels: {path}")
    return ids, rows


def _sid_metrics(rows: np.ndarray) -> dict:
    n = int(rows.shape[0])
    levels = {}
    for name, level in (("L1", 1), ("L2", 2), ("L3", 3)):
        prefix = rows[:, :level]
        unique, counts = np.unique(prefix, axis=0, return_counts=True)
        probs = counts.astype(np.float64) / max(n, 1)
        levels[name] = {
            "distinct": int(unique.shape[0]),
            "collision": float(1.0 - unique.shape[0] / n) if n else None,
            "max_bucket": int(counts.max()) if counts.size else 0,
            "entropy_bits": float(-np.sum(probs * np.log2(probs))) if probs.size else 0.0,
        }
    full_unique = np.unique(rows[:, :4] if rows.shape[1] >= 4 else rows, axis=0)
    levels["full"] = {
        "distinct": int(full_unique.shape[0]),
        "collision": float(1.0 - full_unique.shape[0] / n) if n else None,
    }
    return {"items": n, "levels": levels}


def _sid_prefix_hit(sid_rows: np.ndarray, anchor_rows: np.ndarray,
                    target_rows: np.ndarray, level: int) -> np.ndarray:
    if level >= 4:
        return (sid_rows[anchor_rows] == sid_rows[target_rows]).all(axis=1)
    return (sid_rows[anchor_rows, :level] == sid_rows[target_rows, :level]).all(axis=1)


def sid_layers(payload: dict) -> dict:
    cand_ids, cand_rows = _load_sids(payload["candidate_sids"])
    base_ids, base_rows = _load_sids(payload["baseline_sids"])
    common_ids = np.intersect1d(cand_ids, base_ids)
    if common_ids.size == 0:
        raise ValueError("no common item ids between candidate and baseline SIDs")
    cand_map = {int(x): i for i, x in enumerate(cand_ids)}
    base_map = {int(x): i for i, x in enumerate(base_ids)}
    cand_sub = cand_rows[[cand_map[int(x)] for x in common_ids]]
    base_sub = base_rows[[base_map[int(x)] for x in common_ids]]
    pop = _popularity(Path(payload["train_path"]), int(common_ids.max()))
    item_pop = np.asarray([int(pop[int(x)]) if int(x) < pop.size else 0 for x in common_ids],
                          dtype=np.int64)
    item_labels = _quartile_labels(item_pop)
    labels_arr = np.asarray(item_labels, dtype=object)
    strata = {}
    for label in sorted(set(item_labels)):
        mask = labels_arr == label
        strata[label] = {
            "n_items": int(mask.sum()),
            "candidate": _sid_metrics(cand_sub[mask]),
            "baseline": _sid_metrics(base_sub[mask]),
        }
    migration = {}
    # Compute bucket migration fractions on the common item set.
    for name, level in (("L1", 1), ("L2", 2), ("L3", 3)):
        same = (cand_sub[:, :level] == base_sub[:, :level]).all(axis=1)
        migration[name] = {"same_fraction": float(same.mean()),
                            "changed_items": int((~same).sum())}
    same_full = (cand_sub[:, :4] == base_sub[:, :4]).all(axis=1) if cand_sub.shape[1] >= 4 else (
        cand_sub == base_sub).all(axis=1)
    migration["full"] = {"same_fraction": float(same_full.mean()),
                         "changed_items": int((~same_full).sum())}
    strata_migration = {}
    for label in sorted(set(item_labels)):
        mask = labels_arr == label
        strata_migration[label] = {
            name: float((cand_sub[mask, :level] == base_sub[mask, :level]).all(axis=1).mean())
            for name, level in (("L1", 1), ("L2", 2), ("L3", 3))
        }
    histories, targets = _load_validation(Path(payload["valid_path"]))
    keep_rows, anchor_ids, target_ids, history_lengths = [], [], [], []
    for row_idx, (history, target) in enumerate(zip(histories, targets)):
        if not history:
            continue
        anchor = int(history[-1])
        target = int(target)
        if anchor in cand_map and anchor in base_map and target in cand_map and target in base_map:
            keep_rows.append(row_idx)
            anchor_ids.append(anchor)
            target_ids.append(target)
            history_lengths.append(len(history))
    if not keep_rows:
        raise ValueError("no validation event is present in both candidate and baseline SIDs")
    cand_anchor_rows = np.asarray([cand_map[int(a)] for a in anchor_ids], dtype=np.int64)
    base_anchor_rows = np.asarray([base_map[int(a)] for a in anchor_ids], dtype=np.int64)
    cand_target_rows = np.asarray([cand_map[int(t)] for t in target_ids], dtype=np.int64)
    base_target_rows = np.asarray([base_map[int(t)] for t in target_ids], dtype=np.int64)
    level_names = ["L1", "L2", "L3", "full"]
    cand_hits = np.column_stack([
        _sid_prefix_hit(cand_rows, cand_anchor_rows, cand_target_rows, level)
        for level in (1, 2, 3, 4)
    ]).astype(np.uint8)
    base_hits = np.column_stack([
        _sid_prefix_hit(base_rows, base_anchor_rows, base_target_rows, level)
        for level in (1, 2, 3, 4)
    ]).astype(np.uint8)
    anchor_pop = np.asarray([int(pop[int(a)]) if int(a) < pop.size else 0 for a in anchor_ids],
                            dtype=np.int64)
    pop_labels = _quartile_labels(anchor_pop)
    len_labels = _quartile_labels(np.asarray(history_lengths, dtype=np.int64))
    summary = {
        "schema": "genrec.stage4.sid_layers/1",
        "candidate": payload.get("candidate", ""),
        "baseline": payload.get("baseline", ""),
        "items_common": int(common_ids.size),
        "candidate_items": int(cand_ids.size),
        "baseline_items": int(base_ids.size),
        "candidate_global": _sid_metrics(cand_sub),
        "baseline_global": _sid_metrics(base_sub),
        "strata_items": strata,
        "bucket_migration": migration,
        "strata_bucket_migration": strata_migration,
        "validation_paired": {
            "n_validation_rows": int(len(histories)),
            "n_events": int(len(keep_rows)),
            "events_dropped": int(len(histories) - len(keep_rows)),
            "levels": _paired_levels(cand_hits, base_hits, level_names, seed=10),
            "strata": {
                "anchor_popularity_quartile": _strata_summary(cand_hits, base_hits, pop_labels, level_names, seed=110),
                "history_length_quartile": _strata_summary(cand_hits, base_hits, len_labels, level_names, seed=210),
            },
        },
    }
    events_path = payload.get("output_npz")
    if events_path:
        out = Path(events_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            event_indices=np.asarray(keep_rows, dtype=np.int64),
            anchor_item_ids=np.asarray(anchor_ids, dtype=np.int64),
            target_item_ids=np.asarray(target_ids, dtype=np.int64),
            candidate_hits=cand_hits,
            baseline_hits=base_hits,
            level_names=np.asarray(level_names),
            history_lengths=np.asarray(history_lengths, dtype=np.int64),
            anchor_popularity=anchor_pop,
        )
        summary["events_npz"] = str(out)
        summary["events_npz_sha256"] = _sha256(out)
    return summary


def _geometry_stats(coords: np.ndarray, valid: np.ndarray, norms: np.ndarray) -> dict:
    valid_count = int(valid.sum())
    out = {
        "items": int(coords.shape[0]),
        "dim": int(coords.shape[1]),
        "valid_count": valid_count,
        "valid_fraction": float(valid_count / max(coords.shape[0], 1)),
        "norm_min": float(norms[valid].min()) if valid_count else None,
        "norm_max": float(norms[valid].max()) if valid_count else None,
        "norm_mean": float(norms[valid].mean()) if valid_count else None,
        "effective_rank": None,
        "top1_variance_fraction": None,
        "mean_pairwise_cos": None,
    }
    if valid_count >= 2:
        valid_coords = coords[valid]
        cov = np.cov(valid_coords, rowvar=False, bias=True)
        eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
        eig_sum = float(eig.sum())
        out["effective_rank"] = float((eig_sum ** 2) / max(float((eig ** 2).sum()), 1e-30))
        out["top1_variance_fraction"] = float(eig[0] / max(eig_sum, 1e-30))
        units = valid_coords / np.maximum(np.linalg.norm(valid_coords, axis=1, keepdims=True), 1e-12)
        total = units.sum(axis=0)
        n = valid_count
        out["mean_pairwise_cos"] = float((float(total @ total) - n) / max(n * (n - 1), 1))
    return out


def _neighbor_topk(units: np.ndarray, k: int, chunk: int = 256) -> np.ndarray:
    n = units.shape[0]
    k = min(int(k), max(n - 1, 0))
    if k <= 0:
        return np.zeros((n, 0), dtype=np.int64)
    out = np.zeros((n, k), dtype=np.int64)
    for start in range(0, n, int(chunk)):
        end = min(start + int(chunk), n)
        scores = units[start:end] @ units.T
        for offset in range(end - start):
            scores[offset, start + offset] = -np.inf
        part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
        out[start:end] = part
    return out


def target_geometry(payload: dict) -> dict:
    cand_coords, cand_valid, cand_ids, cand_norms, cand_header = _load_target(payload["candidate_target"])
    base_coords, base_valid, base_ids, base_norms, base_header = _load_target(payload["baseline_target"])
    summary = {
        "schema": "genrec.stage4.target_geometry/1",
        "candidate": payload.get("candidate", ""),
        "baseline": payload.get("baseline", ""),
        "candidate_geometry": _geometry_stats(cand_coords, cand_valid, cand_norms),
        "baseline_geometry": _geometry_stats(base_coords, base_valid, base_norms),
        "candidate_header": cand_header,
        "baseline_header": base_header,
    }
    cand_stats_path = payload.get("candidate_stats")
    base_stats_path = payload.get("baseline_stats")
    if cand_stats_path and Path(cand_stats_path).is_file():
        data = json.loads(Path(cand_stats_path).read_text(encoding="utf-8"))
        summary["candidate_builder_stats"] = {
            "schema": data.get("schema"),
            "fusion": data.get("fusion"),
            "coordinates": data.get("coordinates"),
        }
    if base_stats_path and Path(base_stats_path).is_file():
        data = json.loads(Path(base_stats_path).read_text(encoding="utf-8"))
        summary["baseline_builder_stats"] = {
            "schema": data.get("schema"),
            "fusion": data.get("fusion"),
            "coordinates": data.get("coordinates"),
        }
    common_ids = np.intersect1d(cand_ids, base_ids)
    cand_map = {int(x): i for i, x in enumerate(cand_ids)}
    base_map = {int(x): i for i, x in enumerate(base_ids)}
    common_cand_rows = np.asarray([cand_map[int(x)] for x in common_ids], dtype=np.int64)
    common_base_rows = np.asarray([base_map[int(x)] for x in common_ids], dtype=np.int64)
    cand_units = _unit_rows(cand_coords, cand_norms)[common_cand_rows]
    base_units = _unit_rows(base_coords, base_norms)[common_base_rows]
    cand_valid_common = cand_valid[common_cand_rows]
    base_valid_common = base_valid[common_base_rows]
    k = min(10, max(common_ids.size - 1, 0))
    overlap = None
    if k > 0:
        cand_top = _neighbor_topk(cand_units, k)
        base_top = _neighbor_topk(base_units, k)
        matched = (cand_top[:, :, None] == base_top[:, None, :]).any(axis=2).sum(axis=1)
        overlap = float(matched.mean() / float(k))
    summary.update({
        "items_common": int(common_ids.size),
        "candidate_only_items": int(np.setdiff1d(cand_ids, base_ids).size),
        "baseline_only_items": int(np.setdiff1d(base_ids, cand_ids).size),
        "valid_mask_agreement": float((cand_valid_common == base_valid_common).mean())
        if common_ids.size else None,
        "valid_mask_changed_items": int((cand_valid_common != base_valid_common).sum()),
        "neighbor_overlap_at_10_vs_baseline": overlap,
        "neighbor_overlap_method": f"unit cosine top-{k} neighbor sets on common items; self excluded",
    })
    return summary


def main() -> int:
    request = json.load(sys.stdin)
    command = request.get("command")
    payload = request.get("payload") or {}
    handlers = {
        "validation_paired": validation_paired,
        "sid_layers": sid_layers,
        "target_geometry": target_geometry,
    }
    if command not in handlers:
        print(json.dumps({"error": f"unknown stage4 worker command: {command}"}))
        return 2
    try:
        result = handlers[command](payload)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
