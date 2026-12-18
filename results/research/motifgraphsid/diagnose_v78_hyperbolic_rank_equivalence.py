#!/usr/bin/env python3
"""v78 diagnostic-only: Euclidean vs c=1 Lorentz hyperbolic rank equivalence on
frozen unit-radius targets and trained Stage2 readout predictions across best arms.

Reads only catalog Stage1 embeddings, frozen target npz files, Stage2 checkpoints
and readout head checkpoints, saved SID exports and Stage3 result JSONs. No
train/valid/test labels or test.parquet.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v41_hyperbolic_rq"
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402

EMBEDDING_FILE = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
CONFIG_FILE = TREE / "config/train_config.json"
EPS = 1e-6
ARMS = {
    "v3": ("TIGER_2018_motifgraphsid_v3_rq", "STAGE3_RESULT_v3.json"),
    "v38": ("TIGER_2018_motifgraphsid_v38_hyperbolic_rq", "STAGE3_RESULT_v38_hyperbolic.json"),
    "v41": ("TIGER_2018_motifgraphsid_v41_hyperbolic_rq", "STAGE3_RESULT_v41_hyperbolic.json"),
    "v54": ("TIGER_2018_motifgraphsid_v54_hyperbolic_rq", "STAGE3_RESULT_v54_hyperbolic.json"),
    "v72": ("TIGER_2018_motifgraphsid_v72_hyperbolic_rq", "STAGE3_RESULT_v72_hyperbolic.json"),
    "v74": ("TIGER_2018_motifgraphsid_v74_hyperbolic_rq", "STAGE3_RESULT_v74_hyperbolic.json"),
    "v75": ("TIGER_2018_motifgraphsid_v75_hyperbolic_rq", "STAGE3_RESULT_v75_hyperbolic.json"),
}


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
        "n": int(v.numel()),
        "mean": float(v.mean().item()),
        "std": float(v.std(unbiased=False).item()),
        "min": float(v.min().item()),
        "q25": float(torch.quantile(v, 0.25).item()),
        "median": float(torch.median(v).item()),
        "q75": float(torch.quantile(v, 0.75).item()),
        "max": float(v.max().item()),
        "std_over_mean": float(v.std(unbiased=False).item() / max(v.mean().item(), 1e-30)),
        "max_over_min": float(v.max().item() / max(v.min().item(), 1e-30)),
    }


def pairwise_stats(x: torch.Tensor, sample_indices: torch.Tensor,
                   k_list=(10, 50)) -> dict:
    pts = x[sample_indices].double()
    sq_e = euclidean_cost(pts, pts)
    hyp = hyperbolic_cost(pts, pts)
    n = pts.shape[0]
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    e_pairs = sq_e[triu].numpy()
    h_pairs = hyp[triu].numpy()
    rho = float(spearmanr(e_pairs, h_pairs).statistic)
    tau = float(kendalltau(e_pairs, h_pairs).statistic)
    # neighbor sets excluding self
    inf = torch.tensor(float("inf"), dtype=torch.float64)
    e2 = sq_e.clone()
    e2.fill_diagonal_(float("inf"))
    h2 = hyp.clone()
    h2.fill_diagonal_(float("inf"))
    top_e = torch.topk(e2, k=max(k_list), largest=False, dim=-1).indices
    top_h = torch.topk(h2, k=max(k_list), largest=False, dim=-1).indices
    overlaps = {}
    for k in k_list:
        aa = top_e[:, :k]
        bb = top_h[:, :k]
        match = (aa[:, :, None] == bb[:, None, :]).any(dim=2)
        overlaps[f"top{k}_neighbor_overlap"] = float(match.float().mean().item())
    top1_change = float((top_e[:, 0] != top_h[:, 0]).float().mean().item())
    return {
        "sample_items": int(n),
        "pairs": int(e_pairs.size),
        "spearman_rho_pairwise": rho,
        "kendall_tau_pairwise": tau,
        **overlaps,
        "top1_neighbor_change_fraction": top1_change,
    }


def normalized_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(EPS)


def target_audit(target_path: Path, sample_indices: np.ndarray) -> dict:
    data = np.load(target_path, allow_pickle=False)
    coords = np.asarray(data["coords"], dtype=np.float32)
    valid = np.asarray(data["valid"], dtype=bool).reshape(-1)
    valid_coords = coords[valid].astype(np.float64)
    t = torch.from_numpy(valid_coords)
    norms = t.norm(dim=-1)
    idx = torch.from_numpy(sample_indices % t.shape[0])
    stats = pairwise_stats(t, idx)
    normalized = pairwise_stats(normalized_rows(t), idx)
    return {
        "path": str(target_path),
        "sha256": sha256(target_path),
        "content_digest": str(data["content_digest"].item()),
        "valid_rows": int(valid.sum()),
        "total_rows": int(len(valid)),
        "current_sha256_present": True,
        "norm_stats": norm_stats(norms),
        "unit_norm_max_abs_error": float((norms - 1.0).abs().max().item()),
        "raw_distance_rank": stats,
        "normalized_distance_rank": normalized,
    }


def readout_audit(model_ckpt: Path, head_ckpt: Path, embeddings: torch.Tensor,
                  metric_name: str, sample_indices: np.ndarray,
                  saved_sid: Path, trainer_backup: Path | None) -> dict:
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
    ckpt = torch.load(model_ckpt, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model = RQVAE(cfg, in_dim=embeddings.shape[1], distance=None)
    model.load_state_dict(state, strict=True)
    model.eval()
    head_ckpt_data = torch.load(head_ckpt, map_location="cpu", weights_only=False)
    head_state = (
        head_ckpt_data["state_dict"]
        if isinstance(head_ckpt_data, dict) and "state_dict" in head_ckpt_data
        else head_ckpt_data
    )
    weight = head_state["weight"].double()
    bias = head_state["bias"].double()
    metric = euclidean_cost if metric_name == "euclidean" else hyperbolic_cost
    with torch.no_grad():
        encoded = model.encoder(embeddings).double()
        residual = encoded
        q = torch.zeros_like(encoded)
        tokens = []
        for vq_layer in model.rq.vq_layers:
            codebook = vq_layer.get_code_embs().detach().double()
            cost = metric(residual, codebook)
            assign = torch.argmin(cost, dim=-1)
            tokens.append(assign.cpu().numpy())
            assigned = codebook[assign]
            q = q + assigned
            residual = residual - assigned
        tokens = np.stack(tokens, axis=1)
        predictions = q @ weight.t() + bias
    norm = predictions.norm(dim=-1)
    idx = torch.from_numpy(sample_indices % predictions.shape[0])
    raw_stats = pairwise_stats(predictions, idx)
    normalized_stats = pairwise_stats(normalized_rows(predictions), idx)
    saved_payload = json.loads(saved_sid.read_text())
    saved_rows = np.asarray(
        [saved_payload[str(i)] for i in range(len(saved_payload))], dtype=np.int64
    )
    backup_match = None
    if trainer_backup is not None and trainer_backup.is_file():
        bp = json.loads(trainer_backup.read_text())
        brows = np.asarray([bp[str(i)] for i in range(len(bp))], dtype=np.int64)
        backup_match = bool(np.array_equal(tokens[:, :3], brows[:, :3]))
    return {
        "model_checkpoint": str(model_ckpt),
        "model_checkpoint_sha256": sha256(model_ckpt),
        "head_checkpoint": str(head_ckpt),
        "head_checkpoint_sha256": sha256(head_ckpt),
        "metric_used_for_readout_q_path": metric_name,
        "prediction_norm_stats": norm_stats(norm),
        "token_match_framework_sid": bool(
            np.array_equal(tokens[:, :3], saved_rows[:, :3])
        ),
        "token_match_trainer_backup": backup_match,
        "raw_distance_rank": raw_stats,
        "normalized_distance_rank": normalized_stats,
    }


def main() -> None:
    # deterministic samples of item ids, independent of labels
    sample_indices = np.linspace(0, 9921, 512).round().astype(np.int64)
    unique_indices = np.unique(sample_indices)
    embeddings_np = np.asarray(np.load(EMBEDDING_FILE), dtype=np.float32)
    embeddings = torch.from_numpy(embeddings_np)
    targets = {}
    readouts = {}
    stage3 = {}
    for name, (arm, result_file) in ARMS.items():
        result_path = HERE / result_file
        result = json.loads(result_path.read_text())
        target_path = Path(result["stage2_provenance"]["target"]["path"])
        target_sha = result["stage2_provenance"]["target"]["sha256"]
        if target_sha not in targets:
            targets[target_sha] = target_audit(target_path, unique_indices)
        else:
            targets[target_sha]["reused_by"].append(name) if "reused_by" in targets[target_sha] else None
        run_id = result["stage2_provenance"]["run_id"]
        run_dir = (
            REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm
        )
        sid_path = Path(result["stage2_provenance"]["result_item_sids"])
        model_ckpt = run_dir / "result/rqvae_best.pth"
        head_ckpt = run_dir / "result/motifgraphsid_head.pth"
        backup = run_dir / "result/item_sids.trainer.json"
        metric = "hyperbolic" if name == "v75" else "euclidean"
        readouts[name] = readout_audit(
            model_ckpt, head_ckpt, embeddings, metric, unique_indices,
            sid_path, backup,
        )
        readouts[name]["arm"] = arm
        readouts[name]["target_sha256"] = target_sha
        readouts[name]["stage2_run_id"] = run_id
        stage3[name] = {
            "arm": arm,
            "result_json": result_file,
            "result_json_sha256": sha256(result_path),
            "metrics": result["stage3_run"]["metrics"],
            "layer_hits": result["stage3_run"]["layer_hits"],
            "n_eval": result["stage3_run"]["n_eval"],
        }
    # map target reuse info cleanly
    for name, (arm, result_file) in ARMS.items():
        result = json.loads((HERE / result_file).read_text())
        sha = result["stage2_provenance"]["target"]["sha256"]
        targets[sha].setdefault("arms_using_target", []).append(name)
    payload = {
        "schema": "genrec.motifgraphsid.v78_hyperbolic_rank_equivalence_audit/1",
        "scope": "diagnostic_only_no_training_no_labels",
        "inputs": {
            "embedding_file": str(EMBEDDING_FILE),
            "embedding_sha256": sha256(EMBEDDING_FILE),
            "embedding_shape": list(embeddings_np.shape),
            "config_file": str(CONFIG_FILE),
            "config_sha256": sha256(CONFIG_FILE),
            "labels_read": [],
            "sample_items_for_pairwise_rank": int(unique_indices.size),
            "sample_indices": unique_indices.tolist(),
        },
        "targets_by_sha": targets,
        "readouts": readouts,
        "stage3": stage3,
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
    out = HERE / "V78_HYPERBOLIC_RANK_EQUIVALENCE_AUDIT.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)
    print("sha256", sha256(out))
    print("=== target rank equivalence")
    for sha, info in targets.items():
        print(sha[:12], "arms", info["arms_using_target"],
              "unit_err", info["unit_norm_max_abs_error"],
              "norms", round(info["norm_stats"]["mean"], 6),
              info["norm_stats"]["min"], info["norm_stats"]["max"],
              "rho", round(info["raw_distance_rank"]["spearman_rho_pairwise"], 8),
              "tau", round(info["raw_distance_rank"]["kendall_tau_pairwise"], 6),
              "ov10", round(info["raw_distance_rank"]["top10_neighbor_overlap"], 4),
              "ov50", round(info["raw_distance_rank"]["top50_neighbor_overlap"], 4),
              "top1chg", info["raw_distance_rank"]["top1_neighbor_change_fraction"])
    print("=== readout prediction norms and rank equivalence")
    for name, info in readouts.items():
        ns = info["prediction_norm_stats"]
        r = info["raw_distance_rank"]
        rn = info["normalized_distance_rank"]
        print(name, "metric", info["metric_used_for_readout_q_path"],
              "norm mean/std/min/max", round(ns["mean"], 4), round(ns["std"], 4),
              round(ns["min"], 4), round(ns["max"], 4),
              "rho_raw/norm", round(r["spearman_rho_pairwise"], 6),
              round(rn["spearman_rho_pairwise"], 6),
              "tau_raw/norm", round(r["kendall_tau_pairwise"], 6),
              round(rn["kendall_tau_pairwise"], 6),
              "ov10_raw/norm", round(r["top10_neighbor_overlap"], 4),
              round(rn["top10_neighbor_overlap"], 4),
              "ov50_raw/norm", round(r["top50_neighbor_overlap"], 4),
              round(rn["top50_neighbor_overlap"], 4),
              "top1chg_raw/norm", r["top1_neighbor_change_fraction"],
              rn["top1_neighbor_change_fraction"],
              "fmwkbackup", info["token_match_framework_sid"],
              info["token_match_trainer_backup"])
    print("stage4_sha", payload["stage4_v75_vs_v3"]["bundle_sha256"])


if __name__ == "__main__":
    main()
