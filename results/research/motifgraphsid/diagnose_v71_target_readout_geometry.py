#!/usr/bin/env python3
"""Reproducible v71 diagnostic (no formal training): target geometry and
independent valid.parquet reference hierarchy for v70/v41/v38/v3 targets plus
V69-style readout/assignment/codebook geometry for v70/v41/v54/v68/v38.

Reads saved target npz files, checkpoints/heads, Stage2/Stage3 result JSONs and
valid.parquet reference transitions. test.parquet is never read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnose_v46_reference_geometry as V46  # noqa: E402
import diagnose_v49_sid_reference_hierarchy as V49  # noqa: E402
import diagnose_v61_orthogonalized_geometry as V61  # noqa: E402
import diagnose_v65_codebook_encoder_geometry as V65  # noqa: E402
import diagnose_v67_assignment_geometry as V67  # noqa: E402
import diagnose_v69_assignment_readout_geometry as V69  # noqa: E402

TARGETS = {
    "v3": "results/research/motifgraphsid/motifgraphsid_target_v3.npz",
    "v38": "results/research/motifgraphsid/motifgraphsid_target_v38_hyperbolic.npz",
    "v41": "results/research/motifgraphsid/motifgraphsid_target_v41_hyperbolic.npz",
    "v70": "results/research/motifgraphsid/motifgraphsid_target_v70_hyperbolic.npz",
}
CANDIDATE_RESULTS = {
    "v38": "STAGE3_RESULT_v38_hyperbolic.json",
    "v41": "STAGE3_RESULT_v41_hyperbolic.json",
    "v54": "STAGE3_RESULT_v54_hyperbolic.json",
    "v68": "STAGE3_RESULT_v68_hyperbolic.json",
    "v70": "STAGE3_RESULT_v70_hyperbolic.json",
}
TARGET_FOR_CANDIDATE = {
    "v38": "v38",
    "v41": "v41",
    "v54": "v41",
    "v68": "v41",
    "v70": "v70",
}


def target_topk(coords: np.ndarray, k: int = 50, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    x = coords.astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-12)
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


def main() -> None:
    root = V46.repo_root()
    targets = {}
    for key, rel in TARGETS.items():
        path = root / rel
        data = np.load(path, allow_pickle=True)
        targets[key] = {
            "path": str(path.relative_to(root)),
            "sha256": V65.sha256_file(path),
            "coords": np.asarray(data["coords"], dtype=np.float32),
            "valid": np.asarray(data["valid"], dtype=bool).reshape(-1),
        }
    base_valid = targets["v41"]["valid"]
    for key in TARGETS:
        if not np.array_equal(base_valid, targets[key]["valid"]):
            raise ValueError(f"target valid mask mismatch for {key}")
        targets[key]["coords"] = targets[key]["coords"] / np.maximum(
            np.linalg.norm(targets[key]["coords"], axis=1, keepdims=True), 1e-12
        )
    # Independent reference hierarchy from valid.parquet only.
    reference = V49.build_reference(root)
    n_items = targets["v41"]["coords"].shape[0]
    normalized, ref_stats = V49.build_normalized_reference(
        root, n_items, reference["histories"], reference["next_targets"]
    )
    supported = np.asarray(normalized.getnnz(axis=1) > 0)
    common = np.flatnonzero(supported & base_valid).astype(np.int64)
    normalized_common = normalized[common].tocsr()
    ref_top, _ = V46.sparse_topk_neighbors(normalized_common, V49.MAX_K)
    n_common = int(common.size)
    ref_partitions = {}
    ref_partition_stats = {}
    for scale in (5, 10, 20, 50):
        labels, stats = V49.reference_mutual_partition(ref_top, scale)
        pf = V49.pair_fraction(labels)
        ref_partitions[scale] = labels
        ref_partition_stats[str(scale)] = {**stats, "pair_fraction": pf}

    target_outputs = {}
    target_top = {}
    for key, info in targets.items():
        coords_common = info["coords"][common]
        top_idx, top_sim = target_topk(coords_common, k=50)
        target_top[key] = top_idx
        geom = target_geometry(info["coords"], info["valid"])
        neighbor_cos = float(top_sim[:, :10].mean())
        neighbor_margin = neighbor_cos - geom["mean_pairwise_cos"]
        ref_overlap = {}
        for k in (5, 10, 20, 50):
            ov = overlap_fraction(top_idx, ref_top, k)
            expected = float(k) / float(n_common - 1)
            ref_overlap[str(k)] = {
                "overlap": ov,
                "random_expected": expected,
                "enrichment_ratio": ov / expected if expected > 0 else None,
            }
        hierarchy = {}
        for scale, labels in ref_partitions.items():
            pf = ref_partition_stats[str(scale)]["pair_fraction"]
            same = labels[:, None] == labels[top_idx[:, :10]]
            capture = float(same.mean())
            hierarchy[str(scale)] = {
                "target_top10_edge_capture": capture,
                "reference_pair_fraction": pf,
                "enrichment_ratio": capture / pf if pf > 1e-15 else None,
            }
        scales_sorted = [5, 10, 20, 50]
        nested = {}
        for coarse, fine in zip(scales_sorted[:-1], scales_sorted[1:]):
            cc = hierarchy[str(coarse)]["target_top10_edge_capture"]
            cf = hierarchy[str(fine)]["target_top10_edge_capture"]
            pc = hierarchy[str(coarse)]["reference_pair_fraction"]
            pf = hierarchy[str(fine)]["reference_pair_fraction"]
            edge_ret = cf / cc if cc > 1e-15 else None
            pair_ret = pf / pc if pc > 1e-15 else None
            lift = edge_ret / pair_ret if edge_ret is not None and pair_ret is not None and pair_ret > 1e-15 else None
            nested[f"{coarse}_to_{fine}"] = {
                "edge_retention": edge_ret,
                "pair_retention": pair_ret,
                "lift": lift,
            }
        target_outputs[key] = {
            "path": info["path"], "sha256": info["sha256"],
            "geometry": geom,
            "smoothness": {"target_top10_neighbor_cosine": neighbor_cos,
                           "neighbor_minus_pairwise_cosine": neighbor_margin},
            "reference_neighbor_overlap": ref_overlap,
            "reference_partition_enrichment": hierarchy,
            "nested_refinement_lifts": nested,
        }

    pair_overlaps = {}
    keys = list(TARGETS)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            pair_overlaps[f"{a}_vs_{b}"] = {
                "top10_overlap": overlap_fraction(target_top[a], target_top[b], 10),
                "top50_overlap": overlap_fraction(target_top[a], target_top[b], 50),
            }

    # Readout / assignment / encoder geometry for v38/v41/v54/v68/v70.
    tree = root / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v53_hyperbolic_rq"
    sys.path.insert(0, str(tree))
    import train_rqvae as T  # noqa: E402
    from model import RQVAE  # noqa: E402
    import motifgraphsid as M  # noqa: E402
    embeddings = np.load(root / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").astype(np.float32)
    x_tensor = torch.from_numpy(embeddings)
    v41_target = torch.from_numpy(targets["v41"]["coords"])
    v41_valid = torch.from_numpy(targets["v41"]["valid"])
    candidates = {}
    for key, rel in CANDIDATE_RESULTS.items():
        result_path = HERE / rel
        result = json.loads(result_path.read_text())
        sid_path = Path(result["stage2_provenance"]["result_item_sids"])
        sid = json.loads(sid_path.read_text())
        run_dir = sid_path.parent
        ckpt = torch.load(run_dir / "rqvae_best.pth", map_location="cpu", weights_only=False)
        state = ckpt["state_dict"]
        model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1], distance=T.DISTANCE).cpu()
        model.load_state_dict(state)
        model.eval()
        hckpt = torch.load(run_dir / "motifgraphsid_head.pth", map_location="cpu", weights_only=False)
        hstate = hckpt["state_dict"] if isinstance(hckpt, dict) and "state_dict" in hckpt else hckpt
        target_key = TARGET_FOR_CANDIDATE[key]
        own_target = targets[target_key]
        head = M.build_readout(int(state["encoder.mlp.10.weight"].shape[0]), own_target["coords"].shape[1])
        head.load_state_dict({k: v for k, v in hstate.items() if k in ("weight", "bias")})
        head.eval()
        with torch.no_grad():
            encoded = model.encoder(x_tensor)
            _, _, _, tokens, quantized, levels = model(
                x_tensor, return_quantized=True, return_levels=True
            )
        tok = tokens.numpy().astype(np.int64)
        codebooks = {}
        for level in range(3):
            table = state[f"rq.vq_layers.{level}.embed.weight"].detach().cpu().numpy().astype(np.float64)
            counts = np.bincount(tok[:, level], minlength=table.shape[0]).astype(np.int64)
            used = np.unique(tok[:, level])
            codebooks[f"L{level + 1}"] = V67.table_geometry(table, used, counts)
        l1, l2, l3 = tok[:, 0], tok[:, :2], tok[:, :3]
        l1_children, l2_children = {}, {}
        for i in range(len(tok)):
            l1_children.setdefault(int(l1[i]), set()).add(int(tok[i, 1]))
            l2_children.setdefault((int(l2[i, 0]), int(l2[i, 1])), set()).add(int(tok[i, 2]))
        l1_cc = np.asarray([len(v) for v in l1_children.values()], dtype=np.float64)
        l2_cc = np.asarray([len(v) for v in l2_children.values()], dtype=np.float64)
        enc = encoded.numpy().astype(np.float64)
        q = quantized.numpy().astype(np.float64)
        enc_centered = enc - enc.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(enc_centered, compute_uv=False)
        own_t = torch.from_numpy(own_target["coords"])
        own_v = torch.from_numpy(own_target["valid"])
        own_ro = V69.readout_geometry(model, head, x_tensor, own_t, own_v, T, M)
        v41_ro = V69.readout_geometry(model, head, x_tensor, v41_target, v41_valid, T, M)
        stage2_metrics_path = Path(result["stage2_provenance"]["stage2_metrics_record"])
        candidates[key] = {
            "arm": result["arm"],
            "result_json": rel,
            "result_json_sha256": V65.sha256_file(result_path),
            "sid_sha256": V65.sha256_file(sid_path),
            "target_key": target_key,
            "readout_geometry_own_target": own_ro,
            "readout_geometry_v41_target": v41_ro,
            "codebook_by_level": codebooks,
            "conditional_structure": {
                "L1_groups": int(len(l1_children)), "L2_groups": int(len(l2_children)),
                "H_L1_bits": V67.entropy_bits(l1), "H_L2_bits": V67.entropy_bits(l2),
                "H_L3_bits": V67.entropy_bits(l3),
                "H_L2_given_L1_bits": V67.entropy_bits(l2) - V67.entropy_bits(l1),
                "H_L3_given_L2_bits": V67.entropy_bits(l3) - V67.entropy_bits(l2),
                "L1_children_mean": float(l1_cc.mean()),
                "L1_children_max": int(l1_cc.max()),
                "L2_children_mean": float(l2_cc.mean()),
                "L2_singleton_L3_child_fraction": float((l2_cc == 1).mean()),
            },
            "encoder_output": {
                "norm_mean": float(np.linalg.norm(enc, axis=1).mean()),
                "norm_std": float(np.linalg.norm(enc, axis=1).std()),
                "centered_svd_effective_rank": float((sv ** 2).sum() ** 2 / ((sv ** 4).sum() + 1e-18)),
                "mean_pairwise_cos_subsample512": V65.mean_pairwise_cosine(enc[:512]),
                "quantized_norm_mean": float(np.linalg.norm(q, axis=1).mean()),
                "encoder_minus_quantized_l2_mean": float(np.linalg.norm(enc - q, axis=1).mean()),
            },
            "stage2_trajectory": V67.trajectory(run_dir / "logs" / "training_metrics.jsonl"),
            "stage3": V67.stage3_summary(result),
            "stage2_metrics": json.loads(stage2_metrics_path.read_text()) if stage2_metrics_path.is_file() else None,
        }

    v70_result = json.loads((HERE / "STAGE3_RESULT_v70_hyperbolic.json").read_text())
    stage4 = v70_result.get("stage4_diagnostics", {})
    v3_bundle = Path(stage4.get("vs_v3", {}).get("bundle_path", ""))
    stage4_summary = {
        "vs_v3_bundle_path": str(v3_bundle),
        "vs_v3_current_bundle_sha256": V65.sha256_file(v3_bundle) if v3_bundle.is_file() else None,
        "vs_v3_validation_top10": stage4.get("vs_v3", {}).get("validation_paired", {}).get("top10"),
        "vs_prev_best_v41_bundle_sha256": stage4.get("vs_prev_best_v41", {}).get("bundle_sha256"),
        "vs_v54_bundle_sha256": stage4.get("vs_v54", {}).get("bundle_sha256"),
    }
    payload = {
        "schema": "genrec.motifgraphsid.v71_target_readout_geometry_diagnostic/1",
        "scope": "diagnostic_only_no_formal_training",
        "leakage_boundary": {
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "reference_source": str(reference["valid_path"]),
            "reference_valid_rows": reference["valid_rows"],
            "reference_supported_items": int(supported.sum()),
            "common_valid_supported_items": n_common,
        },
        "reference": {
            "stats": ref_stats,
            "mutual_partition_stats": ref_partition_stats,
        },
        "targets": target_outputs,
        "target_pair_neighbor_overlaps": pair_overlaps,
        "candidates": candidates,
        "stage4_v70": stage4_summary,
    }
    out_path = HERE / "V71_DIAGNOSTIC_TARGET_READOUT_GEOMETRY.json"
    out_path.write_text(json.dumps(V61.to_py(payload), indent=2) + "\n", encoding="utf-8")
    print(out_path)
    print("sha256", V65.sha256_file(out_path))
    for key, item in target_outputs.items():
        print("TARGET", key, "eff", round(item["geometry"]["effective_rank"], 3),
              "neighbor_cos", round(item["smoothness"]["target_top10_neighbor_cosine"], 4),
              "ref_ov10", round(item["reference_neighbor_overlap"]["10"]["overlap"], 4),
              "ref_enr10", round(item["reference_neighbor_overlap"]["10"]["enrichment_ratio"], 2),
              "ref_hier10", round(item["reference_partition_enrichment"]["10"]["enrichment_ratio"], 2),
              "lift5_10", round(item["nested_refinement_lifts"]["5_to_10"]["lift"], 3))
    print("TARGET_PAIRS", json.dumps(pair_overlaps, indent=2))
    for key, item in candidates.items():
        own = item["readout_geometry_own_target"]
        v41 = item["readout_geometry_v41_target"]
        cb = item["codebook_by_level"]["L1"]
        print("CAND", key, "own_cosFull", round(own["cos_full"], 4), "own_cosP1", round(own["cos_p1_target"], 4),
              "own_huber", round(own["full_huber_mean"], 4), "v41target_cosFull", round(v41["cos_full"], 4),
              "L1", cb["used_rows"], "max", cb["max_bucket"], "used/unused", round(cb["assigned_to_unassigned_norm_ratio"], 3),
              "encEff", round(item["encoder_output"]["centered_svd_effective_rank"], 2),
              "R10", round(item["stage3"]["metrics"].get("test_R@10", 0), 6),
              "L3|L2", round(item["stage3"]["layer_hits"].get("L3_given_L2", 0), 4))


if __name__ == "__main__":
    main()
