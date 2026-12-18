#!/usr/bin/env python3
"""v79 diagnostic-only historical meta-audit of saved MotifGraphSID Stage3 result
arms + available Stage2 model/readout checkpoints + export manifests + candidate
distances.DEFAULT. Uses catalog Stage1 embeddings only; no labels/test.parquet.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE/TIGER_2018_motifgraphsid_v41_hyperbolic_rq"
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402

EMBEDDING_FILE = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
CONFIG_FILE = TREE / "config/train_config.json"
EPS = 1e-6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def euclidean_cost(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (
        x.pow(2).sum(dim=1, keepdim=True)
        - 2.0 * x @ y.t()
        + y.pow(2).sum(dim=1, keepdim=True).t()
    )


def hyperbolic_cost(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    left = x.to(dtype=torch.float64)
    right = y.to(dtype=torch.float64)
    left_norm = left.norm(dim=-1, keepdim=True)
    right_norm = right.norm(dim=-1, keepdim=True)
    denominator = (left_norm @ right_norm.t()).clamp_min(EPS)
    cosine = torch.clamp((left @ right.t()) / denominator, -1.0, 1.0)
    radial = torch.sinh(0.5 * (left_norm - right_norm.t()))
    angular = (
        0.5
        * torch.sinh(left_norm)
        * torch.sinh(right_norm.t())
        * (1.0 - cosine).clamp_min(0.0)
    )
    return 2.0 * torch.asinh(torch.sqrt(radial.square() + angular + EPS * EPS))


def norm_stats(values: torch.Tensor) -> dict:
    v = values.double()
    return {
        "mean": float(v.mean().item()),
        "std": float(v.std(unbiased=False).item()),
        "min": float(v.min().item()),
        "median": float(torch.median(v).item()),
        "max": float(v.max().item()),
        "std_over_mean": float(v.std(unbiased=False).item() / max(v.mean().item(), 1e-30)),
        "max_over_min": float(v.max().item() / max(v.min().item(), 1e-30)),
    }


def rank_stats(x: torch.Tensor, indices: torch.Tensor) -> dict:
    pts = x[indices].double()
    sq_e = euclidean_cost(pts, pts)
    hyp = hyperbolic_cost(pts, pts)
    n = pts.shape[0]
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    ep = sq_e[triu].numpy()
    hp = hyp[triu].numpy()
    rho = float(spearmanr(ep, hp).statistic)
    e2 = sq_e.clone()
    e2.fill_diagonal_(float("inf"))
    h2 = hyp.clone()
    h2.fill_diagonal_(float("inf"))
    top_e = torch.topk(e2, k=50, largest=False, dim=-1).indices
    top_h = torch.topk(h2, k=50, largest=False, dim=-1).indices
    overlaps = {}
    for k in (10, 50):
        aa, bb = top_e[:, :k], top_h[:, :k]
        match = (aa[:, :, None] == bb[:, None, :]).any(dim=2)
        overlaps[f"top{k}_neighbor_overlap"] = float(match.float().mean().item())
    return {
        "spearman_rho_pairwise": rho,
        "top10_neighbor_overlap": overlaps["top10_neighbor_overlap"],
        "top50_neighbor_overlap": overlaps["top50_neighbor_overlap"],
        "top1_neighbor_change_fraction": float(
            (top_e[:, 0] != top_h[:, 0]).float().mean().item()
        ),
    }


def normalized_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(EPS)


def candidate_source_info(arm: str) -> dict:
    tree = REPO / "stage2_RQ-VAE" / arm
    if not tree.is_dir():
        alt = REPO / "stage2_RQ-VAE/_archive" / arm
        tree = alt if alt.is_dir() else tree
    if not tree.is_dir():
        alt = REPO / "stage2_RQ-VAE/reproduce" / arm
        tree = alt if alt.is_dir() else tree
    info = {"tree": str(tree) if tree.is_dir() else None, "default_lines": [],
            "trainer_distance_lines": []}
    init_py = tree / "distances/__init__.py"
    if init_py.is_file():
        info["default_lines"] = [
            line.strip() for line in init_py.read_text().splitlines()
            if line.strip().startswith("DEFAULT =")
        ]
    trainer_py = tree / "train_rqvae.py"
    if trainer_py.is_file():
        info["trainer_distance_lines"] = [
            line.strip() for line in trainer_py.read_text().splitlines()
            if "build_distance(" in line
        ]
    return info


def arm_metric_name(source_info: dict) -> str:
    text = " ".join(source_info.get("trainer_distance_lines", [])) + " " + " ".join(
        source_info.get("default_lines", [])
    )
    if "hyperbolic_lorentz" in text:
        return "hyperbolic"
    return "euclidean"


def load_head(head_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.load(head_path, map_location="cpu", weights_only=False)
    state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    if "weight" in state and "bias" in state:
        weight, bias = state["weight"], state["bias"]
    elif "0.weight" in state and "0.bias" in state:
        weight, bias = state["0.weight"], state["0.bias"]
    else:
        raise KeyError("unsupported head state keys: " + ",".join(map(str, state.keys())))
    if tuple(weight.shape) != (32, 32) or tuple(bias.shape) != (32,):
        raise ValueError(f"unexpected head shapes {tuple(weight.shape)} {tuple(bias.shape)}")
    return weight.double(), bias.double()


def main() -> None:
    cfg_json = json.loads(CONFIG_FILE.read_text())
    cfg = SimpleNamespace(
        hidden_sizes=tuple(cfg_json["HIDDEN_SIZES"]),
        codebook_num=int(cfg_json["CODEBOOK_NUM"]),
        codebook_size=tuple(cfg_json["CODEBOOK_SIZE"]),
        codebook_dim=int(cfg_json["CODEBOOK_DIM"]),
        dropout=0.0,
        beta=float(cfg_json["BETA"]),
        vq_type=str(cfg_json["VQ_TYPE"]),
        ema_decay=float(cfg_json["EMA_DECAY"]),
        fix_code_embs=False,
        sk_epsilon=float(cfg_json["SK_EPSILON"]),
        sk_iters=int(cfg_json["SK_ITERS"]),
    )
    sample_indices = np.linspace(0, 9921, 512).round().astype(np.int64)
    unique_indices = torch.from_numpy(np.unique(sample_indices))
    embeddings_np = np.asarray(np.load(EMBEDDING_FILE), dtype=np.float32)
    embeddings = torch.from_numpy(embeddings_np)
    result_files = sorted(
        [Path(p) for p in glob.glob(str(HERE / "STAGE3_RESULT_v*hyperbolic.json"))]
        + [HERE / "STAGE3_RESULT_v3.json"]
    )
    arms = {}
    skipped = []
    discovered = 0
    for result_path in result_files:
        try:
            result = json.loads(result_path.read_text())
        except Exception as exc:
            skipped.append({"file": str(result_path), "reason": f"json: {exc}"})
            continue
        arm = result.get("arm") or result.get("variant")
        sp = result.get("stage2_provenance", {})
        run_id = sp.get("run_id")
        metrics = result.get("stage3_run", {}).get("metrics")
        layer_hits = result.get("stage3_run", {}).get("layer_hits")
        if not (arm and run_id and metrics and layer_hits):
            skipped.append({"file": str(result_path), "arm": arm, "reason": "missing provenance/metrics"})
            continue
        discovered += 1
        run_dir = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm
        result_dir = run_dir / "result"
        ckpt = result_dir / "rqvae_best.pth"
        head_path = result_dir / "motifgraphsid_head.pth"
        manifest_path = result_dir / "export_manifest.json"
        sid_path = Path(sp.get("result_item_sids", result_dir / "item_sids.json"))
        backup_path = result_dir / "item_sids.trainer.json"
        source_info = candidate_source_info(arm)
        metric = arm_metric_name(source_info)
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
        backup_exists = backup_path.is_file()
        backup_diff = None
        if manifest_path.is_file() and backup_exists:
            try:
                fw = json.loads(sid_path.read_text())
                bk = json.loads(backup_path.read_text())
                a = np.asarray([fw[str(i)] for i in range(len(fw))], dtype=np.int64)
                b = np.asarray([bk[str(i)] for i in range(len(bk))], dtype=np.int64)
                backup_diff = int(np.any(a[:, :3] != b[:, :3], axis=1).sum())
            except Exception:
                backup_diff = None
        export_info = {
            "manifest_present": manifest_path.is_file(),
            "manifest_rewritten_from_checkpoint": manifest.get("rewritten_from_checkpoint") if manifest else None,
            "manifest_original_differing_items": manifest.get("original_differing_items") if manifest else None,
            "manifest_differing_items": manifest.get("differing_items") if manifest else None,
            "trainer_backup_present": backup_exists,
            "trainer_backup_sha256": sha256(backup_path) if backup_exists else None,
            "framework_vs_trainer_backup_changed_items": backup_diff,
        }
        arm_record = {
            "arm": arm,
            "result_json": str(result_path.relative_to(HERE)),
            "result_json_sha256": sha256(result_path),
            "stage2_run_id": run_id,
            "stage3": {
                "R@5": float(metrics.get("test_R@5")),
                "R@10": float(metrics.get("test_R@10")),
                "NDCG@5": float(metrics.get("test_NDCG@5")),
                "NDCG@10": float(metrics.get("test_NDCG@10")),
                "layer_hits": layer_hits,
                "n_eval": int(result.get("stage3_run", {}).get("n_eval", 0) or 0),
            },
            "stage2_provenance": {
                "sid_sha256": sp.get("sid_sha256"),
                "l1_distinct": sp.get("l1_distinct"),
                "distinct_l2_prefixes": sp.get("distinct_l2_prefixes"),
                "distinct_l3_triples": sp.get("distinct_l3_triples"),
                "l1_collision": sp.get("l1_collision"),
                "l2_collision": sp.get("l2_collision"),
                "l3_collision": sp.get("l3_collision"),
                "target_sha256": (sp.get("target") or {}).get("sha256"),
            },
            "candidate_source": source_info,
            "metric_used_for_q_path": metric,
            "export_integrity": export_info,
            "compatible_readout_audit": False,
        }
        try:
            if not ckpt.is_file() or not head_path.is_file():
                raise FileNotFoundError("checkpoint or head missing")
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            state = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
            model = RQVAE(cfg, in_dim=embeddings.shape[1], distance=None)
            model.load_state_dict(state, strict=True)
            model.eval()
            weight, bias = load_head(head_path)
            metric_fn = euclidean_cost if metric == "euclidean" else hyperbolic_cost
            with torch.no_grad():
                encoded = model.encoder(embeddings).double()
                residual = encoded
                q = torch.zeros_like(encoded)
                tokens = []
                for vq_layer in model.rq.vq_layers:
                    codebook = vq_layer.get_code_embs().detach().double()
                    field = metric_fn(residual, codebook)
                    assign = torch.argmin(field, dim=-1)
                    tokens.append(assign.cpu().numpy())
                    assigned = codebook[assign]
                    q = q + assigned
                    residual = residual - assigned
                tokens = np.stack(tokens, axis=1)
                pred = q @ weight.t() + bias
            sid_payload = json.loads(sid_path.read_text())
            saved_rows = np.asarray(
                [sid_payload[str(i)] for i in range(len(sid_payload))], dtype=np.int64
            )
            fw_mismatch = tokens[:, :3] != saved_rows[:, :3]
            token_match_framework = bool(not np.any(fw_mismatch))
            token_match_backup = None
            backup_mismatch_per_level = None
            backup_mismatch_items = None
            if backup_exists:
                bp = json.loads(backup_path.read_text())
                brows = np.asarray([bp[str(i)] for i in range(len(bp))], dtype=np.int64)
                bm = tokens[:, :3] != brows[:, :3]
                token_match_backup = bool(not np.any(bm))
                backup_mismatch_per_level = [int(bm[:, i].sum()) for i in range(3)]
                backup_mismatch_items = int(np.any(bm, axis=1).sum())
            raw_rank = rank_stats(pred, unique_indices)
            norm_rank = rank_stats(normalized_rows(pred), unique_indices)
            arm_record["compatible_readout_audit"] = True
            arm_record["checkpoint_sha256"] = sha256(ckpt)
            arm_record["head_sha256"] = sha256(head_path)
            arm_record["token_match_framework_sid"] = token_match_framework
            arm_record["token_match_trainer_backup"] = token_match_backup
            arm_record["framework_mismatch_per_level"] = [
                int(fw_mismatch[:, i].sum()) for i in range(3)
            ]
            arm_record["framework_mismatch_items"] = int(np.any(fw_mismatch, axis=1).sum())
            arm_record["trainer_backup_mismatch_per_level"] = backup_mismatch_per_level
            arm_record["trainer_backup_mismatch_items"] = backup_mismatch_items
            arm_record["prediction_norm_stats"] = norm_stats(pred.norm(dim=-1))
            arm_record["raw_distance_rank"] = raw_rank
            arm_record["normalized_distance_rank"] = norm_rank
        except Exception as exc:
            arm_record["readout_audit_error"] = str(exc)
            skipped.append({"file": str(result_path), "arm": arm, "reason": str(exc)})
        arms[arm] = arm_record

    # Correlations across compatible arms with valid Stage3 metrics.
    compatible = [r for r in arms.values() if r["compatible_readout_audit"]]
    arm_record_values = list(arms.values())
    export_anomalies = [
        r["arm"] for r in arm_record_values
        if (r["export_integrity"].get("manifest_rewritten_from_checkpoint") is True
            or (r["export_integrity"].get("manifest_original_differing_items") or 0) > 0
            or (r["export_integrity"].get("framework_vs_trainer_backup_changed_items") or 0) > 0)
    ]
    default_anomalies = [
        r["arm"] for r in arm_record_values
        if any("DEFAULT" in line and "euclidean" not in line
               for line in r["candidate_source"].get("default_lines", []))
    ]
    non_euclidean_metric_arms = [
        r["arm"] for r in arm_record_values
        if r["metric_used_for_q_path"] != "euclidean"
    ]
    token_mismatch_arms = [
        r["arm"] for r in compatible
        if r.get("token_match_framework_sid") is False
        or (r.get("token_match_trainer_backup") is False)
    ]
    token_mismatch_details = [
        {
            "arm": r["arm"],
            "framework_mismatch_items": r.get("framework_mismatch_items"),
            "framework_mismatch_per_level": r.get("framework_mismatch_per_level"),
            "trainer_backup_mismatch_items": r.get("trainer_backup_mismatch_items"),
            "trainer_backup_mismatch_per_level": r.get("trainer_backup_mismatch_per_level"),
            "token_match_framework_sid": r.get("token_match_framework_sid"),
            "token_match_trainer_backup": r.get("token_match_trainer_backup"),
        }
        for r in compatible
        if r.get("token_match_framework_sid") is False
        or (r.get("token_match_trainer_backup") is False)
    ]
    def corr(field_fn, target_fn, pool):
        xs, ys, labels = [], [], []
        for r in pool:
            x = field_fn(r)
            y = target_fn(r)
            if x is None or y is None or not math.isfinite(float(x)) or not math.isfinite(float(y)):
                continue
            xs.append(float(x)); ys.append(float(y)); labels.append(r["arm"])
        if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
            return {"n": len(xs), "spearman_rho": None, "p": None}
        res = spearmanr(xs, ys)
        return {"n": len(xs), "spearman_rho": float(res.statistic), "p": float(res.pvalue)}
    valid_pool = [r for r in compatible if r["arm"] not in export_anomalies]
    correlations = {}
    for pool_name, pool in (("all_compatible", compatible), ("compatible_excluding_export_anomalies", valid_pool)):
        correlations[pool_name] = {
            "radial_cv_vs_R@10": corr(
                lambda r: r["prediction_norm_stats"]["std_over_mean"],
                lambda r: r["stage3"]["R@10"], pool),
            "radial_std_vs_R@10": corr(
                lambda r: r["prediction_norm_stats"]["std"],
                lambda r: r["stage3"]["R@10"], pool),
            "radial_max_min_vs_R@10": corr(
                lambda r: r["prediction_norm_stats"]["max_over_min"],
                lambda r: r["stage3"]["R@10"], pool),
            "raw_top1_change_vs_R@10": corr(
                lambda r: r["raw_distance_rank"]["top1_neighbor_change_fraction"],
                lambda r: r["stage3"]["R@10"], pool),
            "raw_top10_overlap_vs_R@10": corr(
                lambda r: r["raw_distance_rank"]["top10_neighbor_overlap"],
                lambda r: r["stage3"]["R@10"], pool),
            "radial_cv_vs_full_rate": corr(
                lambda r: r["prediction_norm_stats"]["std_over_mean"],
                lambda r: r["stage3"]["layer_hits"].get("full", 0) / max(r["stage3"]["n_eval"], 1), pool),
            "n": len(pool),
        }
    # Top arms / radial extremes.
    sorted_by_r10 = sorted(compatible, key=lambda r: r["stage3"]["R@10"], reverse=True)
    sorted_by_radial = sorted(
        compatible, key=lambda r: r["prediction_norm_stats"]["std_over_mean"], reverse=True
    )
    above_baseline = [r for r in compatible if r["stage3"]["R@10"] > 0.10410947844340385]
    best = sorted_by_r10[0] if sorted_by_r10 else None
    payload = {
        "schema": "genrec.motifgraphsid.v79_historical_radial_export_meta_audit/1",
        "scope": "diagnostic_only_no_training_no_labels",
        "inputs": {
            "embedding_file": str(EMBEDDING_FILE),
            "embedding_sha256": sha256(EMBEDDING_FILE),
            "embedding_shape": list(embeddings_np.shape),
            "config_file": str(CONFIG_FILE),
            "config_sha256": sha256(CONFIG_FILE),
            "sample_items_for_pairwise_rank": int(unique_indices.numel()),
            "sample_indices": unique_indices.tolist(),
            "labels_read": [],
            "discovered_result_files": len(result_files),
            "discovered_arms": discovered,
            "compatible_readout_arms": len(compatible),
            "skipped": skipped,
        },
        "arms": arms,
        "summary": {
            "best_R@10_arm": best["arm"] if best else None,
            "best_R@10": best["stage3"]["R@10"] if best else None,
            "export_anomaly_arms": export_anomalies,
            "default_non_euclidean_arms": default_anomalies,
            "non_euclidean_metric_arms": non_euclidean_metric_arms,
            "token_mismatch_arms": token_mismatch_arms,
            "token_mismatch_details": token_mismatch_details,
            "arms_above_v3_R@10_baseline": [
                {"arm": r["arm"], "R@10": r["stage3"]["R@10"],
                 "radial_cv": r["prediction_norm_stats"]["std_over_mean"],
                 "radial_max_over_min": r["prediction_norm_stats"]["max_over_min"],
                 "raw_top1_change": r["raw_distance_rank"]["top1_neighbor_change_fraction"],
                 "raw_top10_overlap": r["raw_distance_rank"]["top10_neighbor_overlap"]}
                for r in above_baseline
            ],
            "top15_by_R@10": [
                {"arm": r["arm"], "R@10": r["stage3"]["R@10"],
                 "R@5": r["stage3"]["R@5"], "NDCG@10": r["stage3"]["NDCG@10"],
                 "layer_full": r["stage3"]["layer_hits"].get("full"),
                 "norm_mean": r["prediction_norm_stats"]["mean"],
                 "norm_std": r["prediction_norm_stats"]["std"],
                 "norm_cv": r["prediction_norm_stats"]["std_over_mean"],
                 "norm_min": r["prediction_norm_stats"]["min"],
                 "norm_max": r["prediction_norm_stats"]["max"],
                 "raw_rho": r["raw_distance_rank"]["spearman_rho_pairwise"],
                 "raw_top10": r["raw_distance_rank"]["top10_neighbor_overlap"],
                 "raw_top1_change": r["raw_distance_rank"]["top1_neighbor_change_fraction"],
                 "norm_rho": r["normalized_distance_rank"]["spearman_rho_pairwise"],
                 "norm_top10": r["normalized_distance_rank"]["top10_neighbor_overlap"],
                 "token_framework": r.get("token_match_framework_sid"),
                 "token_backup": r.get("token_match_trainer_backup"),
                 "rewritten": r["export_integrity"].get("manifest_rewritten_from_checkpoint")}
                for r in sorted_by_r10[:15]
            ],
            "top15_by_radial_cv": [
                {"arm": r["arm"], "R@10": r["stage3"]["R@10"],
                 "norm_cv": r["prediction_norm_stats"]["std_over_mean"],
                 "norm_max_over_min": r["prediction_norm_stats"]["max_over_min"],
                 "raw_top1_change": r["raw_distance_rank"]["top1_neighbor_change_fraction"],
                 "raw_top10": r["raw_distance_rank"]["top10_neighbor_overlap"]}
                for r in sorted_by_radial[:15]
            ],
        },
        "correlations": correlations,
        "reference_v78": {
            "path": "results/research/motifgraphsid/V78_HYPERBOLIC_RANK_EQUIVALENCE_AUDIT.json",
            "sha256": sha256(HERE / "V78_HYPERBOLIC_RANK_EQUIVALENCE_AUDIT.json")
            if (HERE / "V78_HYPERBOLIC_RANK_EQUIVALENCE_AUDIT.json").is_file() else None,
            "note": "V78 established exact hyperbolic-vs-Euclidean order equivalence on unit-radius frozen targets; this v79 audit extends radial/export checks across all saved arms.",
        },
        "stage4_v75_vs_v3": {
            "bundle_path": str(
                REPO / "results/research/motifgraphsid/stage4/"
                "TIGER_2018_motifgraphsid_v75_hyperbolic_rq/"
                "TIGER_2018_motifgraphsid_v3_rq/"
                "4e829b73bb92_5ac79efa7647/collect.json"
            ),
            "bundle_sha256": sha256(
                REPO / "results/research/motifgraphsid/stage4/"
                "TIGER_2018_motifgraphsid_v75_hyperbolic_rq/"
                "TIGER_2018_motifgraphsid_v3_rq/"
                "4e829b73bb92_5ac79efa7647/collect.json"
            ),
        },
    }
    out = HERE / "V79_HISTORICAL_RADIAL_EXPORT_META_AUDIT.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)
    print("sha256", sha256(out))
    print("discovered", discovered, "compatible", len(compatible), "skipped", len(skipped))
    print("export_anomalies", export_anomalies)
    print("default_anomalies", default_anomalies, "non_euclid", non_euclidean_metric_arms)
    print("best", best["arm"] if best else None, best["stage3"]["R@10"] if best else None)
    print("correlations")
    print(json.dumps(correlations, indent=2))
    print("top10_by_R@10")
    for row in payload["summary"]["top15_by_R@10"][:10]:
        print(row)


if __name__ == "__main__":
    main()
