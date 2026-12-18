#!/usr/bin/env python3
"""Reproducible v67 diagnostic (no formal training): post-v66 level-1/level-2
assignment-collapse, encoder/codebook latent geometry, and Stage3 layer-hit audit.

Reads only training-side artifacts (frozen target v53/v54/v64/v66 bytes, saved
RQ-VAE checkpoints, exported SID JSONs, Stage2 training_metrics logs, Stage3
result JSONs, and the valid.parquet reference for independent hierarchy checks).
test.parquet is never read.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnose_v46_reference_geometry as V46  # noqa: E402
import diagnose_v61_orthogonalized_geometry as V61  # noqa: E402
import diagnose_v65_codebook_encoder_geometry as V65  # noqa: E402

CANDIDATE_FILES = {
    "v41": "STAGE3_RESULT_v41_hyperbolic.json",
    "v54": "STAGE3_RESULT_v54_hyperbolic.json",
    "v60": "STAGE3_RESULT_v60_hyperbolic.json",
    "v64": "STAGE3_RESULT_v64_hyperbolic.json",
    "v66": "STAGE3_RESULT_v66_hyperbolic.json",
}


def entropy_bits(values) -> float:
    arr = np.asarray(list(values))
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, axis=0, return_counts=True)
    p = counts.astype(np.float64) / counts.sum()
    return float(-(p * np.log2(p)).sum())


def table_geometry(table: np.ndarray, used_indices: np.ndarray, counts: np.ndarray) -> dict:
    used_mask = counts > 0
    active = table[used_mask]
    inactive = table[~used_mask]
    norms = np.linalg.norm(table, axis=1)
    active_norms = norms[used_mask] if used_mask.any() else np.zeros(0)
    inactive_norms = norms[~used_mask] if (~used_mask).any() else np.zeros(0)
    unit = table / np.maximum(norms[:, None], 1e-12)
    gram = unit @ unit.T
    n = table.shape[0]
    all_cos = (gram.sum() - np.trace(gram)) / (n * (n - 1)) if n > 1 else 0.0
    if used_mask.sum() > 1:
        sub = gram[np.ix_(used_mask, used_mask)]
        active_cos = (sub.sum() - np.trace(sub)) / (used_mask.sum() * (used_mask.sum() - 1))
    else:
        active_cos = 0.0
    if used_mask.any() and (~used_mask).any():
        cross = gram[np.ix_(used_mask, ~used_mask)].mean()
    else:
        cross = 0.0
    return {
        "rows": int(n),
        "dim": int(table.shape[1]),
        "used_rows": int(used_mask.sum()),
        "unused_rows": int((~used_mask).sum()),
        "used_norm_mean": float(active_norms.mean()) if active_norms.size else 0.0,
        "used_norm_std": float(active_norms.std()) if active_norms.size else 0.0,
        "unused_norm_mean": float(inactive_norms.mean()) if inactive_norms.size else 0.0,
        "unused_norm_std": float(inactive_norms.std()) if inactive_norms.size else 0.0,
        "assigned_to_unassigned_norm_ratio": (
            float(active_norms.mean() / inactive_norms.mean())
            if inactive_norms.size and inactive_norms.mean() > 1e-12 else None
        ),
        "table_svd_effective_rank": V65.effective_rank_from_matrix(table),
        "all_row_mean_pairwise_cos": float(all_cos),
        "used_row_mean_pairwise_cos": float(active_cos),
        "used_vs_unused_cross_cos": float(cross),
        "max_bucket": int(counts.max()) if counts.size else 0,
        "max_bucket_fraction": float(counts.max() / counts.sum()) if counts.size else 0.0,
        "usage_entropy_bits": entropy_bits(np.repeat(np.arange(n), counts)),
    }


def trajectory(metrics_path: Path) -> dict:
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
                    "raw_total": int(rec.get("raw_total", 0)),
                    "collision": float(rec.get("collision", 0.0)),
                    "l1_unique": int(rec.get("l1_unique", 0)),
                    "l1_max_bucket": int(rec.get("l1_max_bucket", 0)),
                    "l2_unique": int(rec.get("l2_unique", 0)),
                    "l2_max_bucket": int(rec.get("l2_max_bucket", 0)),
                    "l3_unique": int(rec.get("l3_unique", 0)),
                    "l3_max_bucket": int(rec.get("l3_max_bucket", 0)),
                    "structure_loss": rec.get("structure_loss"),
                    "loss": rec.get("loss"),
                })
    rows.sort(key=lambda item: item["epoch"])
    selected = [r for r in rows if r["epoch"] in (50, 100, 200, 300, 500, 750, 1000)]
    return {
        "source": str(metrics_path),
        "source_sha256": V65.sha256_file(metrics_path) if metrics_path.is_file() else None,
        "eval_points": rows,
        "selected_epochs": selected,
        "final": rows[-1] if rows else None,
        "max_l1_bucket_epoch": max(rows, key=lambda r: r["l1_max_bucket"])["epoch"] if rows else None,
        "max_l1_bucket_value": max((r["l1_max_bucket"] for r in rows), default=0),
        "l1_distinct_at_50": next((r["l1_unique"] for r in rows if r["epoch"] == 50), None),
        "l1_distinct_at_1000": rows[-1]["l1_unique"] if rows else None,
    }


def stage3_summary(result: dict) -> dict:
    tf = result.get("stage3_run", {}).get("test_final")
    layer = result.get("stage3_run", {}).get("layer_hits", {})
    metrics = result.get("stage3_run", {}).get("metrics", {})
    n_eval = result.get("stage3_run", {}).get("n_eval")
    if n_eval is None and tf:
        try:
            n_eval = json.loads(Path(tf).read_text()).get("n_eval")
        except Exception:
            n_eval = None
    out = {
        "metrics": metrics,
        "layer_hits": layer,
        "n_eval": n_eval,
        "full_rate": (layer.get("full", 0) / n_eval) if n_eval else None,
        "L2_given_L1_recomputed": (layer.get("L2", 0) / layer.get("L1")) if layer.get("L1") else None,
        "L3_given_L2_recomputed": (layer.get("L3", 0) / layer.get("L2")) if layer.get("L2") else None,
        "full_given_L3_recomputed": (layer.get("full", 0) / layer.get("L3")) if layer.get("L3") else None,
    }
    return out


def main() -> None:
    root = V46.repo_root()
    cands = {}
    for key, rel in CANDIDATE_FILES.items():
        result_path = HERE / rel
        result = json.loads(result_path.read_text())
        sid_path = Path(result["stage2_provenance"]["result_item_sids"])
        sid = json.loads(sid_path.read_text())
        cands[key] = {
            "arm": result["arm"],
            "result": result,
            "result_path": result_path,
            "sid": sid,
            "sid_path": sid_path,
            "run_dir": sid_path.parent,
        }
    target_path = root / "results/research/motifgraphsid/motifgraphsid_target_v66_hyperbolic.npz"
    target_data = np.load(target_path, allow_pickle=True)
    target = np.asarray(target_data["coords"], dtype=np.float32)
    valid = np.asarray(target_data["valid"], dtype=bool).reshape(-1)
    idx_valid, nbr = V61.target_knn(target, valid)

    tree = root / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v53_hyperbolic_rq"
    sys.path.insert(0, str(tree))
    import train_rqvae as T  # noqa: E402
    from model import RQVAE  # noqa: E402
    embeddings = np.load(root / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").astype(np.float32)
    x_tensor = torch.from_numpy(embeddings)

    outputs = {}
    for key, cand in cands.items():
        ckpt = torch.load(cand["run_dir"] / "rqvae_best.pth", map_location="cpu", weights_only=False)
        state = ckpt["state_dict"]
        model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1], distance=T.DISTANCE).cpu()
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            encoded = model.encoder(x_tensor)
            _, _, _, tokens, quantized, levels = model(
                x_tensor, return_quantized=True, return_levels=True
            )
        enc = encoded.numpy().astype(np.float64)
        q = quantized.numpy().astype(np.float64)
        lvl = [t.numpy().astype(np.float64) for t in levels]
        tok = tokens.numpy().astype(np.int64)
        sid = cand["sid"]
        exp = np.asarray([[int(v) for v in sid[str(i)][:3]] for i in range(tok.shape[0])], dtype=np.int64)
        mismatch = int((tok != exp).any(axis=1).sum())
        codebooks = {}
        conditional = {}
        for level in range(3):
            table = state[f"rq.vq_layers.{level}.embed.weight"].detach().cpu().numpy().astype(np.float64)
            counts = np.bincount(tok[:, level], minlength=table.shape[0]).astype(np.int64)
            used = np.unique(tok[:, level])
            codebooks[f"L{level + 1}"] = table_geometry(table, used, counts)
        l1 = tok[:, 0]
        l2 = tok[:, :2]
        l3 = tok[:, :3]
        l1_children = {}
        l2_children = {}
        for i in range(len(tok)):
            l1_children.setdefault(int(l1[i]), set()).add(int(tok[i, 1]))
            l2_children.setdefault((int(tok[i, 0]), int(tok[i, 1])), set()).add(int(tok[i, 2]))
        l1_cc = np.asarray([len(v) for v in l1_children.values()], dtype=np.float64)
        l2_cc = np.asarray([len(v) for v in l2_children.values()], dtype=np.float64)
        conditional = {
            "L1_groups": int(len(l1_children)),
            "L2_groups": int(len(l2_children)),
            "H_L1_bits": entropy_bits(l1),
            "H_L2_bits": entropy_bits(l2),
            "H_L3_bits": entropy_bits(l3),
            "H_L2_given_L1_bits": entropy_bits(l2) - entropy_bits(l1),
            "H_L3_given_L2_bits": entropy_bits(l3) - entropy_bits(l2),
            "L1_children_mean": float(l1_cc.mean()),
            "L1_children_max": int(l1_cc.max()),
            "L2_children_mean": float(l2_cc.mean()),
            "L2_children_max": int(l2_cc.max()),
            "L2_singleton_L3_child_fraction": float((l2_cc == 1).mean()),
        }
        enc_centered = enc - enc.mean(axis=0, keepdims=True)
        enc_svd = np.linalg.svd(enc_centered, compute_uv=False)
        enc_eff = float((enc_svd ** 2).sum() ** 2 / ((enc_svd ** 4).sum() + 1e-18))
        enc_norms = np.linalg.norm(enc, axis=1)
        q_norms = np.linalg.norm(q, axis=1)
        quant_l2 = np.linalg.norm(enc - q, axis=1)
        level_stats = []
        residual = enc.copy()
        for level_idx, level_vec in enumerate(lvl):
            residual = residual - level_vec
            level_stats.append({
                "level": level_idx + 1,
                "quantized_norm_mean": float(np.linalg.norm(level_vec, axis=1).mean()),
                "residual_norm_mean_after_level": float(np.linalg.norm(residual, axis=1).mean()),
            })
        outputs[key] = {
            "arm": cand["arm"],
            "result_json": str(cand["result_path"].relative_to(root)),
            "result_json_sha256": V65.sha256_file(cand["result_path"]),
            "sid_path": str(cand["sid_path"]),
            "sid_sha256": V65.sha256_file(cand["sid_path"]),
            "export_token_mismatch_rows": mismatch,
            "codebook_by_level": codebooks,
            "conditional_structure": conditional,
            "encoder_output": {
                "norm_mean": float(enc_norms.mean()),
                "norm_std": float(enc_norms.std()),
                "norm_min": float(enc_norms.min()),
                "norm_max": float(enc_norms.max()),
                "centered_svd_effective_rank": enc_eff,
                "mean_pairwise_cos_subsample512": V65.mean_pairwise_cosine(enc[:512]),
                "quantized_norm_mean": float(q_norms.mean()),
                "quantized_norm_std": float(q_norms.std()),
                "encoder_minus_quantized_l2_mean": float(quant_l2.mean()),
                "encoder_minus_quantized_l2_p95": float(np.quantile(quant_l2, 0.95)),
            },
            "incremental_quantization_norms": level_stats,
            "stage2_trajectory": trajectory(cand["run_dir"] / "logs" / "training_metrics.jsonl"),
            "stage3": stage3_summary(cand["result"]),
            "stage2_metrics": json.loads(Path(cand["result"]["stage2_provenance"]["stage2_metrics_record"]).read_text()),
        }

    ref = V61.reference_hierarchy(cands, valid, idx_valid, nbr)
    stage4_v66_v3_path = root / (
        "results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v66_hyperbolic_rq/"
        "TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json"
    )
    stage4 = json.loads(stage4_v66_v3_path.read_text()) if stage4_v66_v3_path.is_file() else None
    stage4_summary = None
    if stage4 is not None:
        vp = stage4["validation_paired"]["levels"]["top10"]
        sid_layers = stage4["sid_layers"]
        tg = stage4["target_geometry"]
        stage4_summary = {
            "bundle_path": str(stage4_v66_v3_path),
            "bundle_sha256": V65.sha256_file(stage4_v66_v3_path),
            "validation_paired_top10": vp,
            "sid_candidate_global": sid_layers["candidate_global"]["levels"],
            "sid_baseline_global": sid_layers["baseline_global"]["levels"],
            "bucket_migration": sid_layers["bucket_migration"],
            "target_geometry": {
                "candidate_effective_rank": tg["candidate_geometry"]["effective_rank"],
                "baseline_effective_rank": tg["baseline_geometry"]["effective_rank"],
                "neighbor_overlap_at_10_vs_baseline": tg["neighbor_overlap_at_10_vs_baseline"],
                "valid_mask_agreement": tg["valid_mask_agreement"],
            },
        }

    payload = {
        "schema": "genrec.motifgraphsid.v67_assignment_geometry_diagnostic/1",
        "scope": "diagnostic_only_no_formal_training",
        "leakage_boundary": {
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "reference_source": "results/stage0_build_parquet_2018/valid.parquet",
            "reference_valid_target_items": int(valid.sum()),
            "candidates": list(cands),
        },
        "candidates": outputs,
        "reference_hierarchy": ref,
        "stage4_v66_vs_v3": stage4_summary,
    }
    out_path = HERE / "V67_DIAGNOSTIC_ASSIGNMENT_GEOMETRY.json"
    out_path.write_text(json.dumps(V61.to_py(payload), indent=2) + "\n", encoding="utf-8")
    print(out_path)
    print("sha256", V65.sha256_file(out_path))
    for key, item in outputs.items():
        cb = item["codebook_by_level"]
        tr = item["stage2_trajectory"]
        s3 = item["stage3"]
        print(
            key,
            "L1dist", cb["L1"]["used_rows"], "max", cb["L1"]["max_bucket"],
            "L1ent", round(cb["L1"]["usage_entropy_bits"], 2),
            "usedNorm", round(cb["L1"]["used_norm_mean"], 3),
            "unusedNorm", round(cb["L1"]["unused_norm_mean"], 3),
            "usedCos", round(cb["L1"]["used_row_mean_pairwise_cos"], 3),
            "L2dist", cb["L2"]["used_rows"],
            "encNorm", round(item["encoder_output"]["norm_mean"], 3),
            "encEff", round(item["encoder_output"]["centered_svd_effective_rank"], 2),
            "qL2", round(item["encoder_output"]["encoder_minus_quantized_l2_mean"], 3),
            "traj50->1000", (tr["l1_distinct_at_50"], tr["l1_distinct_at_1000"]),
            "maxBucketTraj", tr["max_l1_bucket_value"],
            "R10", round(s3["metrics"].get("test_R@10", 0), 6),
            "L3|L2", round(s3["layer_hits"].get("L3_given_L2", 0), 4),
        )


if __name__ == "__main__":
    main()
