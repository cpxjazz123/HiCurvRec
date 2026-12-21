#!/usr/bin/env python3
"""Pre-Stage4 structure, SID-prefix, quantization and fusion diagnostics (#1206)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research.continuous_relation_supervision import (
    continuous_similarity_from_probabilities,
)
from tools.research.rq2_multigranularity_geometry import (
    _transition_counts_from_split,
    build_same_anchor_relation_pools,
    load_hierarchy,
    sample_same_anchor_relation_pairs,
)
from tools.research.rq3_revision_p0_multigranularity import dense_probability_rows

OUT = ROOT / "results/research/rq2_continuous_fusion"
TARGETS = {
    "G_full": "results/research/motifgraphsid/stage5_targets/rq2_G_full",
    "G_uniform": "results/research/motifgraphsid/stage5_targets/rq2_G_uniform",
    "G": "results/research/motifgraphsid/stage5_targets/v3_G_continuous",
    "G1_uniform": "results/research/motifgraphsid/stage5_targets/rq2_G1_uniform",
    "G1": "results/research/motifgraphsid/stage5_targets/rq2_G1",
    "G2": "results/research/motifgraphsid/stage5_targets/rq2_G2",
    "G1_G2": "results/research/motifgraphsid/stage5_targets/rq2_G1_G2",
}
ARMS = {
    "G_full": "TIGER_2018_motifgraphsid_G_full_rq",
    "G_uniform": "TIGER_2018_motifgraphsid_G_uniform_rq",
    "G": "TIGER_2018_motifgraphsid_G_continuous_rq",
    "G1_uniform": "TIGER_2018_motifgraphsid_G1_uniform_rq",
    "G1": "TIGER_2018_motifgraphsid_G1_rq",
    "G2": "TIGER_2018_motifgraphsid_G2_rq",
    "G1_G2": "TIGER_2018_motifgraphsid_G1_G2_rq",
}
SAMPLE_PAIRS = 200_000


def _metrics_path(arm: str) -> Path:
    paths = sorted((ROOT / "results/stage2_RQ-VAE" / arm / "stage2_metrics").glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no metrics for {arm}")
    return paths[0]


def _sid_rows(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)


def _prefix_entropy_bits(rows: np.ndarray) -> dict:
    out = {}
    for level in (1, 2, 3):
        counts = {}
        for row in np.asarray(rows, dtype=np.int64)[:, :level]:
            key = tuple(int(x) for x in row)
            counts[key] = counts.get(key, 0) + 1
        total = float(len(rows))
        out[f"L{level}"] = float(
            -sum((count / total) * math.log2(count / total) for count in counts.values())
        )
    return out


def _effective_rank(coords: np.ndarray) -> dict:
    coords = np.asarray(coords, dtype=np.float64)
    norms = np.linalg.norm(coords, axis=1)
    valid = norms > 1e-12
    unit = coords[valid] / norms[valid, None]
    covariance = np.cov(unit, rowvar=False, bias=True)
    eig = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0.0)
    total = max(float(eig.sum()), 1e-30)
    return {
        "valid_rows": int(valid.sum()),
        "norm_mean": float(norms[valid].mean()) if valid.any() else None,
        "effective_rank": float((eig.sum() ** 2) / max(float((eig ** 2).sum()), 1e-30)),
        "top1_variance_fraction": float(eig[0] / total),
        "mean_pairwise_cos": float(
            np.linalg.norm(unit.mean(axis=0)) ** 2
            / max(float(np.mean(np.sum(unit ** 2, axis=1))), 1e-30)
        ) if valid.any() else None,
    }


def _top10(sim: np.ndarray, k: int = 10) -> np.ndarray:
    arr = np.asarray(sim, dtype=np.float32).copy()
    np.fill_diagonal(arr, -np.inf)
    if arr.shape[0] <= k:
        return np.argsort(-arr, axis=1)[:, :min(k, arr.shape[0])]
    idx = np.argpartition(-arr, kth=k, axis=1)[:, :k]
    # sort selected indices for deterministic membership comparison
    rows = np.arange(arr.shape[0])[:, None]
    order = np.argsort(-arr[rows, idx], axis=1)
    return np.take_along_axis(idx, order, axis=1)


def _neighbor_overlap(a: np.ndarray, b: np.ndarray) -> float:
    k = min(a.shape[1], b.shape[1])
    values = []
    for i in range(a.shape[0]):
        values.append(len(set(a[i, :k].tolist()) & set(b[i, :k].tolist())) / float(k))
    return float(np.mean(values))


def _pair_metrics(coords: np.ndarray, target_sim: np.ndarray, *, seed: int = 42) -> dict:
    coords = np.asarray(coords, dtype=np.float32)
    target_sim = np.asarray(target_sim, dtype=np.float32)
    if coords.shape[0] != target_sim.shape[0]:
        raise ValueError("coord/target sample size mismatch")
    # restrict to rows with finite target coords for pair metrics (all expected valid)
    norms = np.linalg.norm(coords, axis=1)
    keep = np.isfinite(coords).all(axis=1) & (norms > 1e-12)
    if not keep.all():
        coords = coords[keep]
        target_sim = target_sim[np.ix_(keep, keep)]
    pred = (coords @ coords.T).astype(np.float64)
    target = target_sim.astype(np.float64)
    n = coords.shape[0]
    iu, ju = np.triu_indices(n, 1)
    total = int(iu.size)
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(total, size=min(int(SAMPLE_PAIRS), total), replace=False)
    chosen.sort()
    x = pred[iu[chosen], ju[chosen]]
    y = target[iu[chosen], ju[chosen]]
    pearson = float(np.corrcoef(x, y)[0, 1]) if x.size > 1 else None
    spearman = float(spearmanr(x, y).statistic) if x.size > 1 else None
    overlap = _neighbor_overlap(_top10(pred), _top10(target))
    return {
        "n_items": int(n),
        "n_offdiagonal_pairs": int(total),
        "n_pairs_sampled": int(x.size),
        "sample_seed": int(seed),
        "pearson_target_vs_jsd": pearson,
        "spearman_target_vs_jsd": spearman,
        "mean_neighbor_overlap_at_10_vs_jsd": overlap,
    }


def _same_anchor_order(
    coords: np.ndarray,
    hierarchy: dict,
    *,
    seed: int = 42,
    pool_size: int = 32768,
    per_class: int = 512,
) -> dict:
    item_ids = np.asarray(hierarchy["item_ids"], dtype=np.int64)
    local = np.asarray(coords, dtype=np.float32)[item_ids]
    pools = build_same_anchor_relation_pools(
        hierarchy["labels"], pool_size=int(pool_size), seed=int(seed)
    )
    sampled = sample_same_anchor_relation_pairs(
        pools, np.random.default_rng(int(seed)), per_class=int(per_class)
    )
    distances = {"fine": [], "coarse": [], "inter": []}
    fc, ci, fi, joint = [], [], [], []
    by_level = {}
    for level in sorted(sampled):
        t = sampled[level]
        anchor = np.asarray(t["anchor"], dtype=np.int64)
        d = {}
        for name in ("fine", "coarse", "inter"):
            other = np.asarray(t[name], dtype=np.int64)
            d[name] = np.linalg.norm(local[anchor] - local[other], axis=1)
            distances[name].append(d[name])
        c = min(len(v) for v in d.values())
        df, dc, di = (d[k][:c] for k in ("fine", "coarse", "inter"))
        a = df < dc
        b = dc < di
        j = a & b
        fc.append(float(a.mean()))
        ci.append(float(b.mean()))
        fi.append(float((df < di).mean()))
        joint.append(float(j.mean()))
        by_level[str(level)] = {
            "mean_distance": {k: float(d[k].mean()) for k in ("fine", "coarse", "inter")},
            "fine_lt_coarse": float(a.mean()),
            "coarse_lt_inter": float(b.mean()),
            "joint_fine_lt_coarse_lt_inter": float(j.mean()),
            "n": int(c),
        }
    return {
        "mean_distance": {
            k: float(np.concatenate(v).mean())
            for k, v in distances.items()
        },
        "fine_lt_coarse": float(np.mean(fc)),
        "coarse_lt_inter": float(np.mean(ci)),
        "fine_lt_inter": float(np.mean(fi)),
        "joint_fine_lt_coarse_lt_inter": float(np.mean(joint)),
        "by_level": by_level,
    }


def _prefix_sharing(rows: np.ndarray, item_ids: np.ndarray, hierarchy: dict, *, seed: int = 42, per_class: int = 512) -> dict:
    local_rows = rows[np.asarray(item_ids, dtype=np.int64)]
    pools = build_same_anchor_relation_pools(
        hierarchy["labels"], pool_size=32768, seed=int(seed)
    )
    sampled = sample_same_anchor_relation_pairs(
        pools, np.random.default_rng(int(seed)), per_class=int(per_class)
    )
    levels = {}
    for level in sorted(sampled):
        t = sampled[level]
        a = local_rows[np.asarray(t["anchor"], dtype=np.int64)]
        entry = {}
        for name in ("fine", "coarse", "inter"):
            b = local_rows[np.asarray(t[name], dtype=np.int64)]
            eq = a == b
            entry[name] = {
                "same_l1": float(eq[:, 0].mean()),
                "same_l2": float(eq[:, :2].all(axis=1).mean()),
                "same_l3": float(eq[:, :3].all(axis=1).mean()),
                "same_full": float(eq[:, :4].all(axis=1).mean()),
                "n": int(len(a)),
            }
        levels[str(level)] = entry
    overall = {
        name: {
            key: float(np.mean([levels[l][name][key] for l in levels]))
            for key in ("same_l1", "same_l2", "same_l3", "same_full")
        }
        for name in ("fine", "coarse", "inter")
    }
    return {"levels": levels, "overall": overall}


def _readout(arm: str, run_id: str, rows: np.ndarray, checkpoint_dir: Path) -> np.ndarray:
    rq = torch.load(checkpoint_dir / "rqvae_best.pth", map_location="cpu")
    head = torch.load(checkpoint_dir / "motifgraphsid_head.pth", map_location="cpu")
    sd = rq["state_dict"]
    emb = [np.asarray(sd[f"rq.vq_layers.{i}.embed.weight"].detach().cpu().numpy(), dtype=np.float32) for i in range(3)]
    q = np.zeros((rows.shape[0], emb[0].shape[1]), dtype=np.float32)
    for level in range(3):
        codes = np.clip(rows[:, level].astype(np.int64), 0, emb[level].shape[0] - 1)
        q += emb[level][codes]
    weight = np.asarray(head["state_dict"]["weight"], dtype=np.float32)
    bias = np.asarray(head["state_dict"]["bias"], dtype=np.float32)
    return (q @ weight.T + bias).astype(np.float32)


def _fusion_diagnostics(manifest: dict) -> dict:
    fusion = manifest.get("fusion") or {}
    attention = manifest.get("attention") or {}
    rel = manifest.get("relation_supervision") or {}
    have_detailed = "effective_valid" in attention and "vector_norm_diagnostics" in attention
    return {
        "mechanism": {
            "projection_normalize": fusion.get("projection_normalize", attention.get("projection_normalize")),
            "residual_alpha": fusion.get("residual_alpha", attention.get("residual_alpha")),
            "uniform_attention": fusion.get("uniform_attention"),
            "attention_scorers_frozen": fusion.get("attention_scorers_frozen"),
            "attention_mode": fusion.get("attention_mode"),
            "detailed_diagnostics_available": bool(have_detailed),
            "missing_detail_note": None if have_detailed else "Locked pre-#1206 manifest records only per-view attention/projection norms; per-item norm/entropy/masking details were not stored and cannot be reconstructed without retraining.",
        },
        "attention": {
            "valid": attention.get("valid"),
            "relation_support": attention.get("relation_support"),
            "relation_non_support": attention.get("relation_non_support"),
            "effective_valid": attention.get("effective_valid"),
            "effective_relation_support": attention.get("effective_relation_support"),
            "effective_relation_non_support": attention.get("effective_relation_non_support"),
            "attention_entropy": attention.get("attention_entropy"),
            "effective_weight_entropy": attention.get("effective_weight_entropy"),
            "attention_max_weight": attention.get("attention_max_weight"),
            "effective_max_weight": attention.get("effective_max_weight"),
            "by_available_views": attention.get("by_available_views"),
            "projection_weight_norms": attention.get("projection_weight_norms"),
            "scorer_weight_norms": attention.get("scorer_weight_norms"),
        },
        "vector_norm_diagnostics": attention.get("vector_norm_diagnostics"),
        "view_masking": fusion.get("view_masking") or rel.get("view_masking"),
        "continuous_supervision": fusion.get("continuous_supervision"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train_h = load_hierarchy(ROOT / "results/research/rq2_multigranularity_geometry/relation_train_hierarchy.npz")
    valid_h = load_hierarchy(ROOT / "results/research/rq2_multigranularity_geometry/relation_valid_hierarchy.npz")
    test_h = load_hierarchy(ROOT / "results/research/rq2_multigranularity_geometry/relation_test_hierarchy.npz")
    with np.load(ROOT / "results/research/motifgraphsid/continuous_relation_supervision/relation_continuous_similarity.npz", allow_pickle=False) as z:
        train_ids = np.asarray(z["item_ids"], dtype=np.int64)
        train_sim = np.asarray(z["similarity"], dtype=np.float32)
    # Independent valid-split JSD similarity; uses valid transitions only.
    counts, _support, _edge = _transition_counts_from_split("valid")
    valid_ids = np.asarray(valid_h["item_ids"], dtype=np.int64)
    valid_probs = dense_probability_rows(counts, valid_ids)
    valid_sim = continuous_similarity_from_probabilities(valid_probs)

    results = {"structure": {}, "fusion": {}, "sid": {}}
    for name, rel_dir in TARGETS.items():
        tdir = ROOT / rel_dir
        manifest = json.loads((tdir / "manifest.json").read_text(encoding="utf-8"))
        with np.load(tdir / "target.npz", allow_pickle=False) as z:
            coords = np.asarray(z["coords"], dtype=np.float32)
            valid_mask = np.asarray(z["valid"], dtype=bool)
        entry = {
            "target_path": str((tdir / "target.npz").relative_to(ROOT)),
            "target_sha256": manifest["target"]["sha256"],
            "content_digest": manifest["target"]["content_digest"],
            "valid_rows": int(valid_mask.sum()),
            "coordinates": manifest.get("coordinates"),
            "effective_rank_recomputed": _effective_rank(coords[valid_mask]),
            "train_relation": _pair_metrics(coords[train_ids], train_sim),
            "valid_relation": _pair_metrics(coords[valid_ids], valid_sim),
            "same_anchor_train_hierarchy": _same_anchor_order(coords, train_h),
            "same_anchor_valid_hierarchy": _same_anchor_order(coords, valid_h),
            "same_anchor_test_hierarchy": _same_anchor_order(coords, test_h),
        }
        # read the Stage2 metric metadata for run_id/checkpoint location
        metrics_path = _metrics_path(ARMS[name])
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        run_id = metrics["run_id"]
        ckpt_dir = ROOT / "results/stage2_RQ-VAE/_runs" / run_id / ARMS[name] / "result"
        sid_path = ckpt_dir / "item_sids.json"
        rows = _sid_rows(sid_path)
        readout = _readout(name, run_id, rows, ckpt_dir)
        readout_norm = np.linalg.norm(readout, axis=1)
        readout_unit = readout / np.maximum(readout_norm[:, None], 1e-12)
        entry["readout"] = {
            "run_id": run_id,
            "norm_mean": float(readout_norm.mean()),
            "norm_min": float(readout_norm.min()),
            "norm_max": float(readout_norm.max()),
            "effective_rank": _effective_rank(readout_unit),
            "mean_cosine_to_target": float(np.mean(np.sum(coords * readout_unit, axis=1))),
            "train_relation": _pair_metrics(readout_unit[train_ids], train_sim),
            "valid_relation": _pair_metrics(readout_unit[valid_ids], valid_sim),
            "same_anchor_valid_hierarchy": _same_anchor_order(readout_unit, valid_h),
            "same_anchor_test_hierarchy": _same_anchor_order(readout_unit, test_h),
        }
        results["structure"][name] = entry
        results["fusion"][name] = _fusion_diagnostics(manifest)
        results["sid"][name] = {
            "run_id": run_id,
            "sid_sha256": metrics["sid_sha256"],
            "sid_path": str(sid_path.relative_to(ROOT)),
            "layer_metrics": {
                "l1_distinct": metrics["l1_distinct"],
                "distinct_l2_prefixes": metrics["distinct_l2_prefixes"],
                "distinct_l3_triples": metrics["distinct_l3_triples"],
                "distinct_full": metrics["distinct_full"],
                "l1_collision": metrics["l1_collision"],
                "l2_collision": metrics["l2_collision"],
                "l3_collision": metrics["l3_collision"],
                "l4_collision": metrics["l4_collision"],
                "codebook_occupancy": metrics["codebook_occupancy"],
                "max_bucket_by_level": metrics["max_bucket_by_level"],
                "entropy_bits": _prefix_entropy_bits(rows),
                "conditional_g3_bits": metrics["conditional_g3_bits"],
                "l1_hard_er": metrics["l1_hard_er"],
                "l1_positive_hit_rate": metrics["l1_positive_hit_rate"],
                "l1_negative_hit_probability": metrics["l1_negative_hit_probability"],
            },
            "prefix_sharing_train_hierarchy": _prefix_sharing(rows, train_ids, train_h),
            "prefix_sharing_valid_hierarchy": _prefix_sharing(rows, valid_ids, valid_h),
            "raw_sid_max_by_col": rows.max(axis=0).tolist(),
            "max_sid_token": int(rows.max() + 1),
        }
        print(f"analyzed {name}", flush=True)
    (OUT / "structure_sid_fusion_diagnostics.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("wrote", OUT / "structure_sid_fusion_diagnostics.json")


if __name__ == "__main__":
    main()
