#!/usr/bin/env python3
"""Reproducible v73 diagnostic (no formal training): Stage3-sensitivity and SID
partition audit across v41 (best), v72 (geodesic midpoint), v70, v68, v54, v38.

Reads saved SID exports, frozen targets, Stage2 training_metrics, Stage3 result
JSONs and stage4 collect bundles. test.parquet is never read.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

CANDIDATE_RESULTS = {
    "v38": "STAGE3_RESULT_v38_hyperbolic.json",
    "v41": "STAGE3_RESULT_v41_hyperbolic.json",
    "v54": "STAGE3_RESULT_v54_hyperbolic.json",
    "v68": "STAGE3_RESULT_v68_hyperbolic.json",
    "v70": "STAGE3_RESULT_v70_hyperbolic.json",
    "v72": "STAGE3_RESULT_v72_hyperbolic.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_py(value):
    if isinstance(value, dict):
        return {str(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [to_py(v) for v in value.tolist()]
    return value


def contingency_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """NMI (sqrt normalization) and ARI between two integer label vectors."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("label vectors must be aligned 1-D arrays")
    n = a.size
    if n == 0:
        raise ValueError("empty label vectors")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((int(ai.max()) + 1, int(bi.max()) + 1), dtype=np.float64)
    np.add.at(table, (ai, bi), 1.0)
    row = table.sum(axis=1)
    col = table.sum(axis=0)
    pij = table / n
    pi = row / n
    pj = col / n
    nz = pij > 0
    mi = float((pij[nz] * np.log(pij[nz] / (pi[:, None] @ pj[None, :])[nz])).sum())
    ha = float(-(pi[pi > 0] * np.log(pi[pi > 0])).sum())
    hb = float(-(pj[pj > 0] * np.log(pj[pj > 0])).sum())
    denom = np.sqrt(max(ha * hb, 0.0))
    if denom <= 1e-15:
        nmi = 1.0 if (ha == 0.0 and hb == 0.0) else 0.0
    else:
        nmi = float(np.clip(mi / denom, 0.0, 1.0))
    sum_comb = float((table * (table - 1.0) / 2.0).sum())
    sum_row = float((row * (row - 1.0) / 2.0).sum())
    sum_col = float((col * (col - 1.0) / 2.0).sum())
    total_comb = n * (n - 1) / 2.0
    if total_comb <= 0.0:
        ari = 1.0
    else:
        expected = sum_row * sum_col / total_comb
        max_index = 0.5 * (sum_row + sum_col)
        ari_denom = max_index - expected
        if abs(ari_denom) <= 1e-15:
            ari = 1.0 if abs(sum_comb - expected) <= 1e-15 else 0.0
        else:
            ari = float((sum_comb - expected) / ari_denom)
    return {"nmi": nmi, "ari": ari, "n": int(n)}


def target_topk(coords: np.ndarray, k: int = 50, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    x = coords.astype(np.float32)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    n = x.shape[0]
    idx_out = np.empty((n, k), dtype=np.int64)
    sim_out = np.empty((n, k), dtype=np.float32)
    all_arange = np.arange(n)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sim = x[start:end] @ x.T
        rows = np.arange(end - start)
        sim[rows, all_arange[start:end]] = -np.inf
        part = np.argpartition(-sim, kth=k, axis=1)[:, :k]
        row_idx = np.arange(end - start)[:, None]
        vals = sim[row_idx, part]
        order = np.argsort(-vals, axis=1)
        idx_out[start:end] = part[row_idx, order]
        sim_out[start:end] = vals[row_idx, order]
    return idx_out, sim_out


def overlap_fraction(a: np.ndarray, b: np.ndarray, k: int) -> float:
    aa = a[:, :k]
    bb = b[:, :k]
    matches = (aa[:, :, None] == bb[:, None, :]).any(axis=2)
    return float(matches.sum(axis=1).mean() / float(k))


def target_geometry(coords: np.ndarray, valid: np.ndarray) -> dict:
    valid_coords = coords[valid]
    norms = np.linalg.norm(valid_coords, axis=1)
    centered = valid_coords - valid_coords.mean(axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False, bias=True)
    eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    eff_rank = float((eig.sum() ** 2) / max((eig ** 2).sum(), 1e-30))
    mean_norm_sq = float(np.mean(np.linalg.norm(valid_coords, axis=1) ** 2))
    mean_pair_cos = float(
        np.linalg.norm(valid_coords.mean(axis=0)) ** 2 / max(mean_norm_sq, 1e-30)
    )
    return {
        "valid_count": int(valid.sum()),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "mean_pairwise_cos": mean_pair_cos,
        "effective_rank": eff_rank,
        "top1_variance_fraction": float(eig[0] / max(eig.sum(), 1e-30)),
    }


def entropy_bits(values: np.ndarray) -> float:
    arr = np.asarray(values)
    if arr.ndim > 1:
        _, arr = np.unique(arr, axis=0, return_inverse=True)
    counts = np.asarray(list(Counter(arr.tolist()).values()), dtype=np.float64)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def prefix_labels(tokens: np.ndarray, level: int) -> np.ndarray:
    _, inverse = np.unique(tokens[:, :level], axis=0, return_inverse=True)
    return inverse.astype(np.int64)


def conditional_structure(tokens: np.ndarray) -> dict:
    l1 = tokens[:, 0]
    l2 = tokens[:, :2]
    l3 = tokens[:, :3]
    l1_children, l2_children = {}, {}
    for i in range(len(tokens)):
        l1_children.setdefault(int(l1[i]), set()).add(int(tokens[i, 1]))
        l2_children.setdefault((int(l2[i, 0]), int(l2[i, 1])), set()).add(int(tokens[i, 2]))
    l1_cc = np.asarray([len(v) for v in l1_children.values()], dtype=np.float64)
    l2_cc = np.asarray([len(v) for v in l2_children.values()], dtype=np.float64)
    h1 = entropy_bits(l1)
    h2 = entropy_bits(l2)
    h3 = entropy_bits(l3)
    return {
        "L1_groups": int(len(l1_children)),
        "L2_groups": int(len(l2_children)),
        "H_L1_bits": h1,
        "H_L2_bits": h2,
        "H_L3_bits": h3,
        "H_L2_given_L1_bits": h2 - h1,
        "H_L3_given_L2_bits": h3 - h2,
        "L1_children_mean": float(l1_cc.mean()),
        "L1_children_max": int(l1_cc.max()),
        "L2_children_mean": float(l2_cc.mean()),
        "L2_children_max": int(l2_cc.max()),
        "L2_singleton_L3_child_fraction": float((l2_cc == 1).mean()),
    }


def partition_summary(tokens: np.ndarray, level: int) -> dict:
    labels = prefix_labels(tokens, level)
    counts = np.bincount(labels).astype(np.float64)
    n = int(labels.size)
    return {
        "n_groups": int(counts.size),
        "n_singletons": int((counts == 1).sum()),
        "largest_fraction": float(counts.max() / n),
        "max_bucket": int(counts.max()),
        "p90_group_size": float(np.percentile(counts, 90)),
        "pair_fraction": float((counts * (counts - 1)).sum() / (n * (n - 1)))
        if n > 1 else 0.0,
        "entropy_bits": entropy_bits(labels),
    }


def selected_trajectory(metrics_path: Path) -> dict:
    rows = []
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("event") == "train" and rec.get("raw_unique") is not None:
                rows.append({
                    "epoch": int(rec.get("epoch", 0)),
                    "raw_unique": int(rec.get("raw_unique", 0)),
                    "collision": float(rec.get("collision", 0.0)),
                    "l1_unique": int(rec.get("l1_unique", 0)),
                    "l1_max_bucket": int(rec.get("l1_max_bucket", 0)),
                    "l2_unique": int(rec.get("l2_unique", 0)),
                    "l3_unique": int(rec.get("l3_unique", 0)),
                    "structure_loss": rec.get("structure_loss"),
                    "loss": rec.get("loss"),
                })
    rows.sort(key=lambda r: r["epoch"])
    selected = [r for r in rows if r["epoch"] in (50, 200, 500, 1000)]
    return {
        "source": str(metrics_path),
        "selected_epochs": selected,
        "final": rows[-1] if rows else None,
        "max_l1_bucket": max((r["l1_max_bucket"] for r in rows), default=0),
        "max_l1_bucket_epoch": max(rows, key=lambda r: r["l1_max_bucket"])["epoch"] if rows else None,
    }


def stage3_metrics(result: dict) -> dict:
    layer = result.get("stage3_run", {}).get("layer_hits", {})
    n_eval = result.get("stage3_run", {}).get("n_eval")
    metrics = result.get("stage3_run", {}).get("metrics", {})
    l1 = layer.get("L1", 0)
    l2 = layer.get("L2", 0)
    l3 = layer.get("L3", 0)
    full = layer.get("full", 0)
    return {
        "metrics": metrics,
        "layer_hits": layer,
        "n_eval": n_eval,
        "L1_rate": (l1 / n_eval) if n_eval else None,
        "L2_given_L1": (l2 / l1) if l1 else None,
        "L3_given_L2": (l3 / l2) if l2 else None,
        "full_given_L3": (full / l3) if l3 else None,
        "full_rate": (full / n_eval) if n_eval else None,
        "L1_first_loss_fraction": (layer.get("L1_first_loss", 0) / n_eval) if n_eval else None,
    }


def rank_shift_stats(candidate_coords: np.ndarray, reference_top: np.ndarray, chunk: int = 128) -> dict:
    """Candidate rank (among valid peers, self excluded) of reference top-10 neighbors."""
    unit = candidate_coords.astype(np.float32)
    unit = unit / np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-12)
    n = unit.shape[0]
    ranks_top1 = []
    ranks_top10 = []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sim = unit[start:end] @ unit.T
        rows = np.arange(end - start)
        row_ranks = []
        for k in range(10):
            neighbor = reference_top[start:end, k]
            vals = sim[rows, neighbor]
            # rank = 1-based rank among candidates excluding self; self sim=1 is
            # counted in sim > vals and then removed, leaving rank = count_raw.
            count = (sim > vals[:, None]).sum(axis=1)
            row_ranks.append(count.astype(np.float64))
        mat = np.stack(row_ranks, axis=1)
        ranks_top1.append(mat[:, 0])
        ranks_top10.append(mat.mean(axis=1))
    top1 = np.concatenate(ranks_top1)
    top10 = np.concatenate(ranks_top10)
    return {
        "reference_top1_rank_mean": float(top1.mean()),
        "reference_top1_rank_median": float(np.median(top1)),
        "reference_top10_rank_mean": float(top10.mean()),
        "reference_top10_rank_median": float(np.median(top10)),
        "reference_top10_rank_p90": float(np.percentile(top10, 90)),
    }


def main() -> None:
    root = ROOT
    candidates = {}
    target_cache = {}
    for key, rel in CANDIDATE_RESULTS.items():
        result_path = HERE / rel
        result = json.loads(result_path.read_text())
        sid_path = Path(result["stage2_provenance"]["result_item_sids"])
        sid_payload = json.loads(sid_path.read_text())
        tokens = np.asarray([sid_payload[str(i)] for i in range(len(sid_payload))], dtype=np.int64)
        target_path = Path(result["stage2_provenance"]["target"]["path"])
        target_sha = result["stage2_provenance"]["target"]["sha256"]
        if target_sha not in target_cache:
            data = np.load(target_path, allow_pickle=True)
            coords_raw = np.asarray(data["coords"], dtype=np.float32)
            valid = np.asarray(data["valid"], dtype=bool).reshape(-1)
            target_cache[target_sha] = {
                "path": str(target_path),
                "sha256": target_sha,
                "coords_raw": coords_raw,
                "coords": coords_raw / np.maximum(
                    np.linalg.norm(coords_raw, axis=1, keepdims=True), 1e-12
                ),
                "valid": valid,
            }
        tgt = target_cache[target_sha]
        candidates[key] = {
            "arm": result["arm"], "result": result, "result_path": result_path,
            "sid_path": sid_path, "sid_sha256": sha256_file(sid_path),
            "tokens": tokens, "target": tgt, "run_dir": sid_path.parent,
        }
    base_valid = candidates["v41"]["target"]["valid"]
    for key, cand in candidates.items():
        if not np.array_equal(cand["target"]["valid"], base_valid):
            raise ValueError(f"target valid mismatch for {key}")
    valid_idx = np.flatnonzero(base_valid)
    coords_v41 = candidates["v41"]["target"]["coords"][valid_idx]
    top_v41, sim_v41 = target_topk(coords_v41, k=50)
    valid_tokens_v41 = candidates["v41"]["tokens"][valid_idx]
    ref_labels = {f"L{level}": prefix_labels(valid_tokens_v41, level) for level in (1, 2, 3)}
    ref_tokens = {f"L{level}": valid_tokens_v41[:, :level] for level in (1, 2, 3)}
    reference = {"v41_layer_hits": stage3_metrics(candidates["v41"]["result"])}

    per_candidate = {}
    for key, cand in candidates.items():
        tokens = cand["tokens"]
        valid_tokens = tokens[valid_idx]
        sid_vs_v41 = {}
        for level in (1, 2, 3):
            labels = prefix_labels(valid_tokens, level)
            cont = contingency_metrics(labels, ref_labels[f"L{level}"])
            same_prefix = np.all(valid_tokens[:, :level] == ref_tokens[f"L{level}"], axis=1)
            sid_vs_v41[f"L{level}"] = {
                "nmi": cont["nmi"], "ari": cont["ari"],
                "same_prefix_fraction": float(same_prefix.mean()),
                "prefix_groups": int(labels.max()) + 1 if labels.size else 0,
                "partition": partition_summary(valid_tokens, level),
            }
        same_full4 = np.all(valid_tokens[:, :4] == candidates["v41"]["tokens"][valid_idx][:, :4], axis=1)
        target_vs_v41 = {}
        if key == "v41":
            target_vs_v41 = {
                "target_sha256": cand["target"]["sha256"], "same_target_bytes": True,
                "cosine_mean": 1.0, "cosine_std": 0.0,
                "top10_overlap": 1.0, "top50_overlap": 1.0,
                "neighbor_rank_shift": rank_shift_stats(coords_v41, top_v41),
            }
        else:
            coords = cand["target"]["coords"][valid_idx]
            top, sim = target_topk(coords, k=50)
            same_target = cand["target"]["sha256"] == candidates["v41"]["target"]["sha256"]
            cosine_pair = (coords.astype(np.float64) * coords_v41.astype(np.float64)).sum(axis=1)
            target_vs_v41 = {
                "target_sha256": cand["target"]["sha256"],
                "same_target_bytes": bool(same_target),
                "cosine_mean": float(cosine_pair.mean()),
                "cosine_std": float(cosine_pair.std()),
                "cosine_min": float(cosine_pair.min()),
                "cosine_p05": float(np.percentile(cosine_pair, 5)),
                "cosine_p95": float(np.percentile(cosine_pair, 95)),
                "l2_distance_mean": float(np.linalg.norm(coords - coords_v41, axis=1).mean()),
                "top10_overlap": overlap_fraction(top, top_v41, 10),
                "top50_overlap": overlap_fraction(top, top_v41, 50),
                "neighbor_rank_shift": rank_shift_stats(coords, top_v41),
                "geometry": target_geometry(
                    cand["target"]["coords_raw"], cand["target"]["valid"]
                ),
            }
            target_vs_v41["neighbor_cosine_mean_top10"] = float(sim[:, :10].mean())
        stage2_metrics_path = Path(cand["result"]["stage2_provenance"]["stage2_metrics_record"])
        stage2_metrics = json.loads(stage2_metrics_path.read_text()) if stage2_metrics_path.is_file() else {}
        per_candidate[key] = {
            "arm": cand["arm"],
            "result_json": str(cand["result_path"].relative_to(root)),
            "result_json_sha256": sha256_file(cand["result_path"]),
            "sid_sha256": cand["sid_sha256"],
            "target_path": cand["target"]["path"],
            "target_sha256": cand["target"]["sha256"],
            "sid_vs_v41": sid_vs_v41,
            "same_full4_fraction": float(same_full4.mean()),
            "conditional_structure": conditional_structure(valid_tokens),
            "target_vs_v41": target_vs_v41,
            "stage2_trajectory": selected_trajectory(cand["run_dir"] / "logs" / "training_metrics.jsonl"),
            "stage2_metrics": {
                k: stage2_metrics.get(k) for k in (
                    "l1_hard_er", "l1_positive_hit_rate", "l1_negative_hit_probability",
                    "l1_distinct", "distinct_l2_prefixes", "distinct_l3_triples",
                    "l1_collision", "l2_collision", "l3_collision",
                    "conditional_g3_bits", "l3_refinement_gain_bits",
                    "entropy_bits", "codebook_occupancy", "max_bucket_by_level",
                )
            },
            "stage3": stage3_metrics(cand["result"]),
        }
    base3 = per_candidate["v41"]["stage3"]
    factors = ("L1_rate", "L2_given_L1", "L3_given_L2", "full_given_L3")
    for key, item in per_candidate.items():
        if key == "v41":
            continue
        c3 = item["stage3"]
        item["stage3_delta_vs_v41"] = {
            "R@5_pp": (c3["metrics"]["test_R@5"] - base3["metrics"]["test_R@5"]) * 100.0,
            "R@10_pp": (c3["metrics"]["test_R@10"] - base3["metrics"]["test_R@10"]) * 100.0,
            "NDCG@5_pp": (c3["metrics"]["test_NDCG@5"] - base3["metrics"]["test_NDCG@5"]) * 100.0,
            "NDCG@10_pp": (c3["metrics"]["test_NDCG@10"] - base3["metrics"]["test_NDCG@10"]) * 100.0,
            "L2_given_L1_pp": (c3["L2_given_L1"] - base3["L2_given_L1"]) * 100.0,
            "L3_given_L2_pp": (c3["L3_given_L2"] - base3["L3_given_L2"]) * 100.0,
            "full_hits": c3["layer_hits"].get("full", 0) - base3["layer_hits"].get("full", 0),
            "full_given_L3_pp": (c3["full_given_L3"] - base3["full_given_L3"]) * 100.0,
        }
        # Full hit rate (== test_R@10) is a product of four non-negative
        # conditional factors because n_eval is shared. log contributions sum
        # exactly to log(full_hits/full_hits_v41) and are order-invariant.
        log_contrib = {
            f: float(np.log(max(c3[f], 1e-30) / max(base3[f], 1e-30)))
            for f in factors
        }
        item["hierarchy_full_hit_decomposition"] = {
            "full_hits_vs_v41": c3["layer_hits"].get("full", 0) - base3["layer_hits"].get("full", 0),
            "full_hit_ratio_vs_v41": c3["layer_hits"].get("full", 0)
            / max(base3["layer_hits"].get("full", 0), 1),
            "log_ratio": float(np.log(
                max(c3["layer_hits"].get("full", 0), 1)
                / max(base3["layer_hits"].get("full", 0), 1)
            )),
            "log_factor_contributions": log_contrib,
            "layer_hit_absolute_deltas": {
                L: c3["layer_hits"].get(L, 0) - base3["layer_hits"].get(L, 0)
                for L in ("L1", "L2", "L3", "full")
            },
            "dominant_negative_log_factor": min(log_contrib, key=log_contrib.get),
            "dominant_positive_log_factor": max(log_contrib, key=log_contrib.get),
        }
    # Stage4 refresh summary for v72 vs v3 and retained vs v41/v54.
    v72_result = candidates["v72"]["result"]
    stage4 = v72_result.get("stage4_diagnostics", {})
    stage4_summary = {}
    for name, item in stage4.items():
        bundle = Path(item["bundle_path"])
        stage4_summary[name] = {
            "bundle_path": str(bundle),
            "bundle_sha256": sha256_file(bundle) if bundle.is_file() else item.get("bundle_sha256"),
            "validation_top10": item["validation_paired"]["top10"],
            "baseline": item["baseline"],
        }
    payload = {
        "schema": "genrec.motifgraphsid.v73_sid_stage3_sensitivity_diagnostic/1",
        "scope": "diagnostic_only_no_formal_training",
        "leakage_boundary": {
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "reference_baseline": "v41 Stage3/SID/target",
            "valid_target_items": int(base_valid.sum()),
        },
        "reference_v41": {
            "arm": candidates["v41"]["arm"],
            "result_json": str(candidates["v41"]["result_path"].relative_to(root)),
            "result_json_sha256": sha256_file(candidates["v41"]["result_path"]),
            "sid_sha256": candidates["v41"]["sid_sha256"],
            "target_sha256": candidates["v41"]["target"]["sha256"],
            "stage3": reference["v41_layer_hits"],
        },
        "candidates": per_candidate,
        "stage4_v72": stage4_summary,
    }
    out_path = HERE / "V73_DIAGNOSTIC_SID_SENSITIVITY.json"
    out_path.write_text(json.dumps(to_py(payload), indent=2) + "\n", encoding="utf-8")
    print(out_path)
    print("sha256", sha256_file(out_path))
    for key, item in per_candidate.items():
        t = item["target_vs_v41"]
        s1 = item["sid_vs_v41"]["L1"]
        s2 = item["sid_vs_v41"]["L2"]
        s3 = item["sid_vs_v41"]["L3"]
        st = item["stage3"]
        d = item.get("stage3_delta_vs_v41", {})
        print(
            key,
            "tgtCos", round(t["cosine_mean"], 6),
            "tgtOv10", round(t["top10_overlap"], 4),
            "rankTop1", round(t["neighbor_rank_shift"]["reference_top1_rank_mean"], 2),
            "rankTop10", round(t["neighbor_rank_shift"]["reference_top10_rank_mean"], 2),
            "L1 NMI/ARI/same", round(s1["nmi"], 4), round(s1["ari"], 4), round(s1["same_prefix_fraction"], 4),
            "L2 NMI/ARI/same", round(s2["nmi"], 4), round(s2["ari"], 4), round(s2["same_prefix_fraction"], 4),
            "L3 NMI/ARI/same", round(s3["nmi"], 4), round(s3["ari"], 4), round(s3["same_prefix_fraction"], 4),
            "R10", round(st["metrics"]["test_R@10"], 6),
            "dR10pp", round(d.get("R@10_pp", 0.0), 3),
            "L3|L2", round(st["L3_given_L2"], 4),
            "full", st["layer_hits"]["full"],
        )


if __name__ == "__main__":
    main()
