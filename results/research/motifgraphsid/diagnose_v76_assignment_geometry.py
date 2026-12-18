#!/usr/bin/env python3
"""v76 diagnostic-only audit: Euclidean vs c=1 Lorentz quantization cost geometry
and assignment margins for frozen v41 and v75 Stage2 checkpoints.

Uses only the catalog Stage1 embedding matrix (no train/valid/test labels and no
test.parquet), saved Stage2 rqvae_best.pth checkpoints, saved SID exports and
saved Stage3 result JSONs.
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
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v75_hyperbolic_rq"
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402

EMBEDDING_FILE = REPO / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
CONFIG_FILE = TREE / "config" / "train_config.json"
ARMS = {
    "v41": {
        "arm": "TIGER_2018_motifgraphsid_v41_hyperbolic_rq",
        "run_id": "stage2_4c312fa35afd4f3e8816333d67dc8bdd",
        "metric": "euclidean",
    },
    "v75": {
        "arm": "TIGER_2018_motifgraphsid_v75_hyperbolic_rq",
        "run_id": "stage2_5363753d763a4eab845332d877ff90b6",
        "metric": "hyperbolic_lorentz",
    },
}
EPS = 1e-6
SK_EPSILON = 0.003
SK_ITERS = 50


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def euclidean_cost(latent: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    return (
        latent.pow(2).sum(dim=1, keepdim=True)
        - 2.0 * latent @ codebook.t()
        + codebook.pow(2).sum(dim=1, keepdim=True).t()
    )


def hyperbolic_cost(latent: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    left = latent.to(dtype=torch.float64)
    right = codebook.to(dtype=torch.float64)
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


def center_distance(distances: torch.Tensor) -> torch.Tensor:
    max_distance = distances.max()
    min_distance = distances.min()
    middle = (max_distance + min_distance) / 2.0
    amplitude = max_distance - middle + 1e-5
    if not bool(amplitude > 0):
        raise ValueError("Cannot center a constant distance matrix.")
    return (distances - middle) / amplitude


def sinkhorn(distances: torch.Tensor, epsilon: float = SK_EPSILON,
             iterations: int = SK_ITERS) -> torch.Tensor:
    q = torch.exp(-distances / epsilon)
    batch_size, codebook_size = q.shape
    q = q / q.sum(dim=-1, keepdim=True).sum(dim=-2, keepdim=True)
    for _ in range(iterations):
        q = q / q.sum(dim=0, keepdim=True)
        q = q / codebook_size
        q = q / q.sum(dim=1, keepdim=True)
        q = q / batch_size
    q = q * batch_size
    return q


def sinkhorn_assignment(cost: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        centered = center_distance(cost).double()
        q = sinkhorn(centered, SK_EPSILON, SK_ITERS)
    return torch.argmax(q, dim=-1)


def prefix_labels(rows: np.ndarray, level: int) -> np.ndarray:
    _, inv = np.unique(rows[:, :level], axis=0, return_inverse=True)
    return inv.astype(np.int64)


def nmi_ari(a: np.ndarray, b: np.ndarray) -> dict:
    n = a.size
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
    denom = math.sqrt(max(ha * hb, 0.0))
    nmi = float(np.clip(mi / denom, 0.0, 1.0)) if denom > 1e-15 else 0.0
    comb = lambda x: float((x * (x - 1.0) / 2.0).sum())
    sc, sr, sk = comb(table), comb(row), comb(col)
    total = n * (n - 1) / 2.0
    expected = sr * sk / total
    ari_den = 0.5 * (sr + sk) - expected
    ari = float((sc - expected) / ari_den) if abs(ari_den) > 1e-15 else 0.0
    return {"nmi": nmi, "ari": ari}


def rows_from(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text())
    return np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)


def matrix_rank_stats(left: torch.Tensor, right: torch.Tensor,
                      spearman_rows: int = 2048, kendall_rows: int = 256) -> dict:
    n = left.shape[0]
    idx_sp = torch.linspace(0, n - 1, min(n, spearman_rows)).round().long().unique()
    idx_ke = torch.linspace(0, n - 1, min(n, kendall_rows)).round().long().unique()
    sp = float(spearmanr(left[idx_sp].flatten().numpy(),
                         right[idx_sp].flatten().numpy()).statistic)
    kt = float(kendalltau(left[idx_ke].flatten().numpy(),
                          right[idx_ke].flatten().numpy()).statistic)
    return {
        "spearman_rho": sp,
        "kendall_tau": kt,
        "spearman_items": int(idx_sp.numel()),
        "kendall_items": int(idx_ke.numel()),
        "entries_per_item": int(left.shape[1]),
    }


def level_audit(vq_layer, metric_name: str, latent: torch.Tensor,
                level_index: int) -> tuple[dict, torch.Tensor, np.ndarray]:
    codebook = vq_layer.get_code_embs().detach().double()
    latent64 = latent.double()
    cost_e = euclidean_cost(latent64, codebook)
    cost_h = hyperbolic_cost(latent64, codebook)
    own_cost = cost_e if metric_name == "euclidean" else cost_h
    other_cost = cost_h if metric_name == "euclidean" else cost_e
    own_assign = torch.argmin(own_cost, dim=-1)
    other_assign = torch.argmin(other_cost, dim=-1)
    changed = own_assign != other_assign

    own_vals = torch.topk(own_cost, k=2, largest=False, dim=-1).values
    other_vals = torch.topk(other_cost, k=2, largest=False, dim=-1).values
    own_margin = (own_vals[:, 1] - own_vals[:, 0]).double()
    other_margin = (other_vals[:, 1] - other_vals[:, 0]).double()

    # rank of own top-1 under the other metric and vice versa
    other_order = torch.argsort(other_cost, dim=-1)
    own_order = torch.argsort(own_cost, dim=-1)
    own_top1 = own_assign.unsqueeze(-1)
    other_top1 = other_assign.unsqueeze(-1)
    rank_own_top1_in_other = (other_order == own_top1).nonzero(as_tuple=False)[:, 1].double()
    rank_other_top1_in_own = (own_order == other_top1).nonzero(as_tuple=False)[:, 1].double()

    q25 = float(torch.quantile(own_margin, 0.25).item())
    q75 = float(torch.quantile(own_margin, 0.75).item())
    changed_mask = changed
    own_margin_changed = own_margin[changed_mask]
    own_margin_unchanged = own_margin[~changed_mask]
    low_margin = own_margin <= q25
    low_margin_changed = changed & low_margin
    sinkhorn_block = None
    if level_index == 2:
        sink_own = sinkhorn_assignment(own_cost)
        sink_other = sinkhorn_assignment(other_cost)
        sink_own_vs_own_argmin_changed = int((sink_own != own_assign).sum().item())
        sink_own_vs_sink_other_changed = int((sink_own != sink_other).sum().item())
        sink_own_vs_other_argmin_changed = int((sink_own != other_assign).sum().item())
        sinkhorn_block = {
            "sinkhorn_own_vs_own_argmin_changed_items": sink_own_vs_own_argmin_changed,
            "sinkhorn_own_vs_own_argmin_change_fraction": float(
                sink_own_vs_own_argmin_changed / len(own_assign)
            ),
            "sinkhorn_own_vs_sinkhorn_other_changed_items": sink_own_vs_sink_other_changed,
            "sinkhorn_own_vs_sinkhorn_other_change_fraction": float(
                sink_own_vs_sink_other_changed / len(own_assign)
            ),
            "sinkhorn_own_vs_other_argmin_changed_items": sink_own_vs_other_argmin_changed,
            "sinkhorn_own_vs_other_argmin_change_fraction": float(
                sink_own_vs_other_argmin_changed / len(own_assign)
            ),
        }

    def norm_stats(values: torch.Tensor) -> dict:
        v = values.double()
        return {
            "mean": float(v.mean().item()),
            "std": float(v.std(unbiased=False).item()),
            "min": float(v.min().item()),
            "q25": float(torch.quantile(v, 0.25).item()),
            "median": float(torch.median(v).item()),
            "q75": float(torch.quantile(v, 0.75).item()),
            "max": float(v.max().item()),
        }

    result = {
        "metric_used_for_own_latent_path": metric_name,
        "cost_comparison": matrix_rank_stats(cost_e, cost_h),
        "argmin_changed_items": int(changed.sum().item()),
        "argmin_change_fraction": float(changed.float().mean().item()),
        "own_margin": norm_stats(own_margin),
        "other_margin": norm_stats(other_margin),
        "own_margin_changed_mean": float(own_margin_changed.mean().item())
        if own_margin_changed.numel() else None,
        "own_margin_changed_median": float(torch.median(own_margin_changed).item())
        if own_margin_changed.numel() else None,
        "own_margin_unchanged_mean": float(own_margin_unchanged.mean().item())
        if own_margin_unchanged.numel() else None,
        "own_margin_unchanged_median": float(torch.median(own_margin_unchanged).item())
        if own_margin_unchanged.numel() else None,
        "lowest_own_margin_quartile_threshold": q25,
        "lowest_own_margin_quartile_share_of_items": float(low_margin.float().mean().item()),
        "changed_in_lowest_own_margin_quartile_fraction": float(
            (low_margin_changed & changed).sum().item() / max(int(changed.sum().item()), 1)
        ),
        "low_margin_changed_enrichment_ratio": float(
            (low_margin_changed.float().mean().item())
            / max((low_margin.float().mean() * changed.float().mean()).item(), 1e-30)
        ),
        "changed_fraction_when_own_margin_below_q25": float(
            changed[low_margin].float().mean().item()
        ) if bool(low_margin.any()) else None,
        "changed_fraction_when_own_margin_at_or_above_q25": float(
            changed[~low_margin].float().mean().item()
        ) if bool((~low_margin).any()) else None,
        "rank_of_own_top1_in_other_metric": {
            "mean": float(rank_own_top1_in_other.mean().item()),
            "median": float(torch.median(rank_own_top1_in_other).item()),
            "p90": float(torch.quantile(rank_own_top1_in_other, 0.9).item()),
        },
        "rank_of_other_top1_in_own_metric": {
            "mean": float(rank_other_top1_in_own.mean().item()),
            "median": float(torch.median(rank_other_top1_in_own).item()),
            "p90": float(torch.quantile(rank_other_top1_in_own, 0.9).item()),
        },
        "sinkhorn_l3_training_audit": sinkhorn_block,
        "latent_norm": norm_stats(latent64.norm(dim=-1)),
        "codebook_norm": norm_stats(codebook.norm(dim=-1)),
    }
    return result, codebook[own_assign], own_assign.cpu().numpy()


def main() -> None:
    config_json = json.loads(CONFIG_FILE.read_text())
    cfg = SimpleNamespace(
        hidden_sizes=tuple(config_json["HIDDEN_SIZES"]),
        codebook_num=int(config_json["CODEBOOK_NUM"]),
        codebook_size=tuple(config_json["CODEBOOK_SIZE"]),
        codebook_dim=int(config_json["CODEBOOK_DIM"]),
        dropout=0.0,
        beta=float(config_json["BETA"]),
        vq_type=str(config_json["VQ_TYPE"]),
        ema_decay=float(config_json["EMA_DECAY"]),
        fix_code_embs=False,
        sk_epsilon=float(config_json["SK_EPSILON"]),
        sk_iters=int(config_json["SK_ITERS"]),
    )
    embeddings_np = np.asarray(np.load(EMBEDDING_FILE), dtype=np.float32)
    embeddings = torch.from_numpy(embeddings_np)
    results = {}
    for key, spec in ARMS.items():
        run_dir = REPO / "results/stage2_RQ-VAE/_runs" / spec["run_id"] / spec["arm"]
        ckpt_path = run_dir / "result/rqvae_best.pth"
        sid_path = run_dir / "result/item_sids.json"
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt["state_dict"]
        model = RQVAE(cfg, in_dim=embeddings.shape[1], distance=None)
        missing, unexpected = model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
        model.eval()
        with torch.no_grad():
            encoded = model.encoder(embeddings).double()
        residual = encoded
        level_results = {}
        tokens = []
        for level, vq_layer in enumerate(model.rq.vq_layers):
            audit, assigned_vec, assign = level_audit(
                vq_layer, spec["metric"], residual, level
            )
            level_results[f"L{level + 1}"] = audit
            tokens.append(assign.copy())
            residual = residual - assigned_vec
        tokens = np.stack(tokens, axis=1)
        sid_payload = json.loads(sid_path.read_text())
        saved_sid = np.asarray(
            [sid_payload[str(i)] for i in range(len(sid_payload))], dtype=np.int64
        )
        manifest = json.loads((run_dir / "result/export_manifest.json").read_text())
        backup_path = run_dir / "result/item_sids.trainer.json"
        backup_sid = None
        if backup_path.is_file():
            backup_payload = json.loads(backup_path.read_text())
            backup_sid = np.asarray(
                [backup_payload[str(i)] for i in range(len(backup_payload))],
                dtype=np.int64,
            )
        mismatch_framework = tokens[:, :3] != saved_sid[:, :3]
        backup_info = None
        if backup_sid is not None:
            mismatch_backup = tokens[:, :3] != backup_sid[:, :3]
            backup_info = {
                "path": str(backup_path),
                "sha256": sha256(backup_path),
                "tokens_match": bool(not np.any(mismatch_backup)),
                "mismatch_per_level": [
                    int(mismatch_backup[:, i].sum()) for i in range(3)
                ],
                "mismatch_items": int(np.any(mismatch_backup, axis=1).sum()),
            }
        results[key] = {
            "arm": spec["arm"],
            "run_id": spec["run_id"],
            "metric": spec["metric"],
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": sha256(ckpt_path),
            "sid_path": str(sid_path),
            "sid_sha256": sha256(sid_path),
            "levels": level_results,
            "tokens_match_framework_item_sids": bool(not np.any(mismatch_framework)),
            "framework_mismatch_per_level": [
                int(mismatch_framework[:, i].sum()) for i in range(3)
            ],
            "framework_mismatch_items": int(np.any(mismatch_framework, axis=1).sum()),
            "trainer_sid_backup_audit": backup_info,
            "export_manifest": {
                key: manifest.get(key) for key in (
                    "rewritten_from_checkpoint", "original_differing_items",
                    "original_sid_sha256", "sid_sha256", "checkpoint_sha256",
                    "tokens_match", "differing_items",
                )
            },
        }

    # Compare saved SID partitions and Stage3 layer decompositions across v41/v72/v74/v75.
    stage_results = {}
    for name, rel in {
        "v41": "STAGE3_RESULT_v41_hyperbolic.json",
        "v72": "STAGE3_RESULT_v72_hyperbolic.json",
        "v74": "STAGE3_RESULT_v74_hyperbolic.json",
        "v75": "STAGE3_RESULT_v75_hyperbolic.json",
    }.items():
        d = json.loads((HERE / rel).read_text())
        stage_results[name] = {
            "result_json": rel,
            "result_json_sha256": sha256(HERE / rel),
            "sid_path": d["stage2_provenance"]["result_item_sids"],
            "sid_sha256": d["stage2_provenance"]["sid_sha256"],
            "metrics": d["stage3_run"]["metrics"],
            "layer_hits": d["stage3_run"]["layer_hits"],
            "n_eval": d["stage3_run"]["n_eval"],
        }
    v41_rows = rows_from(Path(stage_results["v41"]["sid_path"]))
    sid_compare = {}
    for name in ("v72", "v74", "v75"):
        rows = rows_from(Path(stage_results[name]["sid_path"]))
        sid_compare[name] = {}
        for level in (1, 2, 3):
            la = prefix_labels(rows, level)
            lb = prefix_labels(v41_rows, level)
            cont = nmi_ari(la, lb)
            sid_compare[name][f"L{level}"] = {
                "nmi": cont["nmi"],
                "ari": cont["ari"],
                "same_prefix_fraction": float(
                    np.all(rows[:, :level] == v41_rows[:, :level], axis=1).mean()
                ),
                "candidate_groups": int(len(np.unique(la))),
                "v41_groups": int(len(np.unique(lb))),
            }
    ref_layer = stage_results["v41"]["layer_hits"]
    ref_n = int(stage_results["v41"]["n_eval"])
    ref_factors = {
        "L1_rate": ref_layer["L1"] / ref_n,
        "L2_given_L1": ref_layer["L2"] / ref_layer["L1"],
        "L3_given_L2": ref_layer["L3"] / ref_layer["L2"],
        "full_given_L3": ref_layer["full"] / ref_layer["L3"],
    }
    decomposition = {}
    for name in ("v72", "v74", "v75"):
        layer = stage_results[name]["layer_hits"]
        factors = {
            "L1_rate": layer["L1"] / ref_n,
            "L2_given_L1": layer["L2"] / layer["L1"],
            "L3_given_L2": layer["L3"] / layer["L2"],
            "full_given_L3": layer["full"] / layer["L3"],
        }
        decomposition[name] = {
            "full_hits_vs_v41": layer["full"] - ref_layer["full"],
            "log_ratio": float(math.log(layer["full"] / ref_layer["full"])),
            "log_factor_contributions": {
                k: float(math.log(factors[k] / ref_factors[k])) for k in factors
            },
            "layer_hit_deltas": {
                L: layer[L] - ref_layer[L] for L in ("L1", "L2", "L3", "full")
            },
        }
    # Framework export-rewrite audit: compare v75 trainer hyperbolic SID backup
    # against the framework-rewritten SID that Stage3 actually consumed.
    v75_run = REPO / "results/stage2_RQ-VAE/_runs" / ARMS["v75"]["run_id"] / ARMS["v75"]["arm"]
    fw75_rows = rows_from(v75_run / "result/item_sids.json")
    backup75_path = v75_run / "result/item_sids.trainer.json"
    backup75_rows = rows_from(backup75_path) if backup75_path.is_file() else None
    rewrite_partition = None
    if backup75_rows is not None:
        rewrite_partition = {}
        for level in (1, 2, 3):
            la = prefix_labels(fw75_rows, level)
            lb = prefix_labels(backup75_rows, level)
            cont = nmi_ari(la, lb)
            rewrite_partition[f"L{level}"] = {
                "nmi": cont["nmi"],
                "ari": cont["ari"],
                "same_prefix_fraction": float(
                    np.all(fw75_rows[:, :level] == backup75_rows[:, :level], axis=1).mean()
                ),
                "framework_groups": int(len(np.unique(la))),
                "trainer_hyperbolic_groups": int(len(np.unique(lb))),
                "changed_items": int(
                    np.any(fw75_rows[:, :level] != backup75_rows[:, :level], axis=1).sum()
                ),
            }
    defaults = {}
    for key, spec in ARMS.items():
        source = REPO / "stage2_RQ-VAE" / spec["arm"] / "distances/__init__.py"
        defaults[key] = [
            line.strip() for line in source.read_text().splitlines()
            if line.strip().startswith("DEFAULT =")
        ]
    framework_finding = {
        "v41_rewritten_from_checkpoint": results["v41"]["export_manifest"][
            "rewritten_from_checkpoint"
        ],
        "v75_rewritten_from_checkpoint": results["v75"]["export_manifest"][
            "rewritten_from_checkpoint"
        ],
        "v75_original_differing_items": results["v75"]["export_manifest"][
            "original_differing_items"
        ],
        "v75_trainer_backup_present": backup75_rows is not None,
        "v75_trainer_backup_vs_rewritten_sid_partition": rewrite_partition,
        "candidate_distances_default_lines": defaults,
        "finding": (
            "tools/stage2_runtime/launcher._bind_checkpoint_provenance invokes "
            "tools.stage2_identity.export_check --rewrite after training. export_check._build_model "
            "constructs RQVAE(config) without the trainer-selected distance argument; RQLayer "
            "falls back to distances.build_distance() -> distances.DEFAULT. v75 candidate kept "
            "DEFAULT='euclidean', so export_check re-exported the v75 checkpoint with Euclidean "
            "assignments and replaced 182 items of the trainer's hyperbolic SID (original_differing_items "
            "in export_manifest.json). Consequently v75 Stage3 consumed the framework Euclidean "
            "re-export, not the trainer hyperbolic export; v75 result cannot be treated as evidence "
            "on hyperbolic quantization SID quality. v41 was unaffected because its selected metric "
            "equals DEFAULT='euclidean' (rewritten_from_checkpoint=false)."
        ),
    }
    payload = {
        "schema": "genrec.motifgraphsid.v76_assignment_metric_diagnostic/1",
        "scope": "diagnostic_only_no_training_no_test_labels",
        "inputs": {
            "embedding_file": str(EMBEDDING_FILE),
            "embedding_sha256": sha256(EMBEDDING_FILE),
            "embedding_shape": list(embeddings_np.shape),
            "config_file": str(CONFIG_FILE),
            "config_sha256": sha256(CONFIG_FILE),
            "labels_read": [],
            "notes": "Only catalog Stage1 embeddings, saved checkpoint state dicts, saved SID exports and Stage3 result JSONs were read; no train/valid/test parquet or labels.",
        },
        "cost_geometry": results,
        "cross_candidate_sid_partition_vs_v41": sid_compare,
        "stage3_summary": stage_results,
        "stage3_layer_hit_decomposition_vs_v41": decomposition,
        "framework_export_rewrite_finding": framework_finding,
    }
    out = HERE / "V76_ASSIGNMENT_METRIC_DIAGNOSTIC.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)
    print("sha256", sha256(out))
    for key in ("v41", "v75"):
        print("===", key, "tokens_match_framework:", results[key]["tokens_match_framework_item_sids"], "framework_mismatch_items", results[key]["framework_mismatch_items"], "trainer_backup", results[key]["trainer_sid_backup_audit"])
        for level, info in results[key]["levels"].items():
            print(
                level,
                "spearman", round(info["cost_comparison"]["spearman_rho"], 4),
                "kendall", round(info["cost_comparison"]["kendall_tau"], 4),
                "argmin_change", round(info["argmin_change_fraction"], 4),
                "own_margin_changed/unchanged",
                info["own_margin_changed_mean"], info["own_margin_unchanged_mean"],
                "lowq_changed_frac", info["changed_in_lowest_own_margin_quartile_fraction"],
                "rank_own1_in_other_med", info["rank_of_own_top1_in_other_metric"]["median"],
            )
            print("  sinkhorn_l3", info["sinkhorn_l3_training_audit"])
    print("stage_results", json.dumps({k: v["metrics"] for k, v in stage_results.items()}, indent=2))


if __name__ == "__main__":
    main()
