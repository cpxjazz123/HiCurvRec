#!/usr/bin/env python3
"""Reproducible v69 diagnostic (no formal training): extend the v67
assignment/codebook/encoder geometry audit to v68 and add RQ-VAE readout
geometry (Huber, prediction/residual cosines, unit Lorentz residual distance,
head spectrum) for v41/v54/v60/v64/v66/v68.

Reads saved checkpoints/heads, Stage2 training_metrics logs, Stage2 metrics,
Stage3 result JSONs, frozen target and valid.parquet reference hierarchy.
test.parquet is never read.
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
import diagnose_v61_orthogonalized_geometry as V61  # noqa: E402
import diagnose_v65_codebook_encoder_geometry as V65  # noqa: E402
import diagnose_v67_assignment_geometry as V67  # noqa: E402

CANDIDATE_FILES = {
    "v41": "STAGE3_RESULT_v41_hyperbolic.json",
    "v54": "STAGE3_RESULT_v54_hyperbolic.json",
    "v60": "STAGE3_RESULT_v60_hyperbolic.json",
    "v64": "STAGE3_RESULT_v64_hyperbolic.json",
    "v66": "STAGE3_RESULT_v66_hyperbolic.json",
    "v68": "STAGE3_RESULT_v68_hyperbolic.json",
}


def readout_geometry(model, head, embeddings, target, valid, T, M) -> dict:
    with torch.no_grad():
        encoded = model.encoder(embeddings)
        _, _, _, tokens, quantized, levels = model(
            embeddings, return_quantized=True, return_levels=True
        )
    q = quantized.double()
    q1, q2, q3 = [level.double() for level in levels[:3]]
    q_rest = q2 + q3
    weight = head.weight.detach().double()
    bias = head.bias.detach().double()
    p = q @ weight.t() + bias
    p1 = q1 @ weight.t() + bias
    p_res = q_rest @ weight.t()
    t = target.double()
    mask = valid.bool()
    pv = p[mask]
    tv = t[mask]
    p1v = p1[mask]
    presv = p_res[mask]
    t_res = tv - p1v

    def cosine(left, right):
        left_norm = left.norm(dim=-1)
        right_norm = right.norm(dim=-1)
        denom = (left_norm * right_norm).clamp_min(1e-12)
        return ((left * right).sum(dim=-1) / denom)

    diff = pv - tv
    absolute = diff.abs()
    huber = torch.where(absolute <= 1.0, 0.5 * diff * diff, absolute - 0.5).mean()
    p_hat = F.normalize(presv, p=2.0, dim=-1, eps=1e-6)
    t_hat = F.normalize(t_res, p=2.0, dim=-1, eps=1e-6)
    residual_distance = M.hyperbolic_tangent_distance_pairs(p_hat, t_hat, eps=1e-6).mean()
    weight_svd = torch.linalg.svdvals(weight)
    weight_s2 = weight_svd * weight_svd
    weight_effrank = float(weight_s2.sum() ** 2 / (weight_s2 * weight_s2).sum())
    unit_rows = F.normalize(weight.double(), p=2.0, dim=-1, eps=1e-12)
    row_gram = unit_rows @ unit_rows.t()
    n_rows = weight.shape[0]
    weight_row_cos = float((row_gram.sum() - torch.trace(row_gram)) / (n_rows * (n_rows - 1)))
    p1_unit = F.normalize(p1v, p=2.0, dim=-1, eps=1e-12)
    return {
        "full_huber_mean": float(huber),
        "cos_full": float(cosine(pv, tv).mean()),
        "cos_p1_target": float(cosine(p1v, tv).mean()),
        "cos_residual_target_residual": float(cosine(presv, t_res).mean()),
        "residual_unit_lorentz_distance": float(residual_distance),
        "prediction_norm_mean": float(pv.norm(dim=-1).mean()),
        "p1_norm_mean": float(p1v.norm(dim=-1).mean()),
        "p_res_norm_mean": float(presv.norm(dim=-1).mean()),
        "target_residual_norm_mean": float(t_res.norm(dim=-1).mean()),
        "target_residual_projection_on_unit_p1": float((t_res * p1_unit).sum(dim=-1).mean()),
        "head_weight_effective_rank": weight_effrank,
        "head_weight_fro_norm": float(weight.norm()),
        "head_weight_condition": float((weight_svd.max() / weight_svd.min().clamp_min(1e-12))),
        "head_weight_row_mean_cos": weight_row_cos,
        "head_bias_norm": float(bias.norm()),
        "head_bias_mean_abs": float(bias.abs().mean()),
        "head_output_dim": int(weight.shape[0]),
        "head_input_dim": int(weight.shape[1]),
    }


def main() -> None:
    root = V46.repo_root()
    cands = {}
    for key, rel in CANDIDATE_FILES.items():
        result_path = HERE / rel
        result = json.loads(result_path.read_text())
        sid_path = Path(result["stage2_provenance"]["result_item_sids"])
        sid = json.loads(sid_path.read_text())
        cands[key] = {
            "arm": result["arm"], "result": result, "result_path": result_path,
            "sid": sid, "sid_path": sid_path, "run_dir": sid_path.parent,
        }
    target_path = root / "results/research/motifgraphsid/motifgraphsid_target_v68_hyperbolic.npz"
    target_data = np.load(target_path, allow_pickle=True)
    target = np.asarray(target_data["coords"], dtype=np.float32)
    valid = np.asarray(target_data["valid"], dtype=bool).reshape(-1)
    idx_valid, nbr = V61.target_knn(target, valid)
    tree = root / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v53_hyperbolic_rq"
    sys.path.insert(0, str(tree))
    import train_rqvae as T  # noqa: E402
    from model import RQVAE  # noqa: E402
    import motifgraphsid as M  # noqa: E402
    embeddings = np.load(root / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").astype(np.float32)
    x_tensor = torch.from_numpy(embeddings)
    t_tensor = torch.from_numpy(target)
    v_tensor = torch.from_numpy(valid)

    outputs = {}
    for key, cand in cands.items():
        ckpt = torch.load(cand["run_dir"] / "rqvae_best.pth", map_location="cpu", weights_only=False)
        state = ckpt["state_dict"]
        model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1], distance=T.DISTANCE).cpu()
        model.load_state_dict(state)
        model.eval()
        hckpt = torch.load(cand["run_dir"] / "motifgraphsid_head.pth", map_location="cpu", weights_only=False)
        hstate = hckpt["state_dict"] if isinstance(hckpt, dict) and "state_dict" in hckpt else hckpt
        head = M.build_readout(int(state["encoder.mlp.10.weight"].shape[0]), target.shape[1])
        head.load_state_dict({k: v for k, v in hstate.items() if k in ("weight", "bias")})
        head.eval()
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
        for level in range(3):
            table = state[f"rq.vq_layers.{level}.embed.weight"].detach().cpu().numpy().astype(np.float64)
            counts = np.bincount(tok[:, level], minlength=table.shape[0]).astype(np.int64)
            used = np.unique(tok[:, level])
            codebooks[f"L{level + 1}"] = V67.table_geometry(table, used, counts)
        l1, l2, l3 = tok[:, 0], tok[:, :2], tok[:, :3]
        l1_children, l2_children = {}, {}
        for i in range(len(tok)):
            l1_children.setdefault(int(l1[i]), set()).add(int(tok[i, 1]))
            l2_children.setdefault((int(tok[i, 0]), int(tok[i, 1])), set()).add(int(tok[i, 2]))
        l1_cc = np.asarray([len(v) for v in l1_children.values()], dtype=np.float64)
        l2_cc = np.asarray([len(v) for v in l2_children.values()], dtype=np.float64)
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
        readout = readout_geometry(model, head, x_tensor, t_tensor, v_tensor, T, M)
        stage2_metrics_path = Path(cand["result"]["stage2_provenance"]["stage2_metrics_record"])
        outputs[key] = {
            "arm": cand["arm"],
            "result_json": str(cand["result_path"].relative_to(root)),
            "result_json_sha256": V65.sha256_file(cand["result_path"]),
            "sid_path": str(cand["sid_path"]),
            "sid_sha256": V65.sha256_file(cand["sid_path"]),
            "export_token_mismatch_rows": mismatch,
            "codebook_by_level": codebooks,
            "conditional_structure": {
                "L1_groups": int(len(l1_children)),
                "L2_groups": int(len(l2_children)),
                "H_L1_bits": V67.entropy_bits(l1),
                "H_L2_bits": V67.entropy_bits(l2),
                "H_L3_bits": V67.entropy_bits(l3),
                "H_L2_given_L1_bits": V67.entropy_bits(l2) - V67.entropy_bits(l1),
                "H_L3_given_L2_bits": V67.entropy_bits(l3) - V67.entropy_bits(l2),
                "L1_children_mean": float(l1_cc.mean()),
                "L1_children_max": int(l1_cc.max()),
                "L2_children_mean": float(l2_cc.mean()),
                "L2_children_max": int(l2_cc.max()),
                "L2_singleton_L3_child_fraction": float((l2_cc == 1).mean()),
            },
            "encoder_output": {
                "norm_mean": float(enc_norms.mean()), "norm_std": float(enc_norms.std()),
                "norm_min": float(enc_norms.min()), "norm_max": float(enc_norms.max()),
                "centered_svd_effective_rank": enc_eff,
                "mean_pairwise_cos_subsample512": V65.mean_pairwise_cosine(enc[:512]),
                "quantized_norm_mean": float(q_norms.mean()), "quantized_norm_std": float(q_norms.std()),
                "encoder_minus_quantized_l2_mean": float(quant_l2.mean()),
                "encoder_minus_quantized_l2_p95": float(np.quantile(quant_l2, 0.95)),
            },
            "incremental_quantization_norms": level_stats,
            "readout_geometry": readout,
            "stage2_trajectory": V67.trajectory(cand["run_dir"] / "logs" / "training_metrics.jsonl"),
            "stage3": V67.stage3_summary(cand["result"]),
            "stage2_metrics": json.loads(stage2_metrics_path.read_text()) if stage2_metrics_path.is_file() else None,
        }

    ref = V61.reference_hierarchy(cands, valid, idx_valid, nbr)
    stage4 = {}
    v68_result = cands["v68"]["result"]
    for name, s in v68_result.get("stage4_diagnostics", {}).items():
        vp = s["validation_paired"]["top10"]
        stage4[name] = {
            "bundle_path": s["bundle_path"],
            "bundle_sha256": V65.sha256_file(Path(s["bundle_path"])) if Path(s["bundle_path"]).is_file() else s.get("bundle_sha256"),
            "baseline": s["baseline"],
            "validation_paired_top10": vp,
            "sid_candidate_global": s["sid_layers"]["candidate"],
            "sid_baseline_global": s["sid_layers"]["baseline"],
            "bucket_migration": s["sid_layers"]["bucket_migration"],
            "target_geometry": s["target_geometry"],
        }
    payload = {
        "schema": "genrec.motifgraphsid.v69_assignment_readout_geometry_diagnostic/1",
        "scope": "diagnostic_only_no_formal_training",
        "leakage_boundary": {
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "reference_source": "results/stage0_build_parquet_2018/valid.parquet",
            "reference_valid_target_items": int(valid.sum()),
            "candidates": list(cands),
            "frozen_target_path": str(target_path.relative_to(root)),
            "frozen_target_sha256": V65.sha256_file(target_path),
        },
        "candidates": outputs,
        "reference_hierarchy": ref,
        "stage4_v68": stage4,
    }
    out_path = HERE / "V69_DIAGNOSTIC_ASSIGNMENT_READOUT_GEOMETRY.json"
    out_path.write_text(json.dumps(V61.to_py(payload), indent=2) + "\n", encoding="utf-8")
    print(out_path)
    print("sha256", V65.sha256_file(out_path))
    for key, item in outputs.items():
        cb = item["codebook_by_level"]["L1"]
        ro = item["readout_geometry"]
        s3 = item["stage3"]
        enc = item["encoder_output"]
        print(
            key,
            "L1dist", cb["used_rows"], "max", cb["max_bucket"],
            "used/unused", round(cb["assigned_to_unassigned_norm_ratio"], 3),
            "usedCos", round(cb["used_row_mean_pairwise_cos"], 3),
            "tableEff", round(cb["table_svd_effective_rank"], 2),
            "L2dist", int(item["codebook_by_level"]["L2"]["used_rows"]),
            "encEff", round(enc["centered_svd_effective_rank"], 2),
            "qL2", round(enc["encoder_minus_quantized_l2_mean"], 4),
            "huber", round(ro["full_huber_mean"], 4),
            "cosFull", round(ro["cos_full"], 4),
            "cosP1", round(ro["cos_p1_target"], 4),
            "cosRes", round(ro["cos_residual_target_residual"], 4),
            "resLor", round(ro["residual_unit_lorentz_distance"], 4),
            "headEff", round(ro["head_weight_effective_rank"], 2),
            "biasNorm", round(ro["head_bias_norm"], 3),
            "R10", round(s3["metrics"].get("test_R@10", 0), 6),
            "L3|L2", round(s3["layer_hits"].get("L3_given_L2", 0), 4),
        )


if __name__ == "__main__":
    main()
