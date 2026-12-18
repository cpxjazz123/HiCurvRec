#!/usr/bin/env python3
"""Reproducible v65 diagnostic (no formal training): codebook/encoder latent geometry
and level-specific code usage audit for v41/v54/v60/v64 on the frozen target and
independent valid.parquet reference.

Only training-side artifacts (frozen target, saved RQ-VAE checkpoints, SID exports,
Stage3 result JSONs) and results/stage0_build_parquet_2018/valid.parquet are read.
test.parquet labels are never used.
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

TARGET_REL = "results/research/motifgraphsid/motifgraphsid_target_v53_hyperbolic.npz"
CANDIDATES = {
    "v41": "STAGE3_RESULT_v41_hyperbolic.json",
    "v54": "STAGE3_RESULT_v54_hyperbolic.json",
    "v60": "STAGE3_RESULT_v60_hyperbolic.json",
    "v64": "STAGE3_RESULT_v64_hyperbolic.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def entropy_bits(values) -> float:
    arr = np.asarray(list(values))
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, axis=0, return_counts=True)
    p = counts.astype(np.float64) / counts.sum()
    return float(-(p * np.log2(p)).sum())


def effective_rank_from_matrix(mat: np.ndarray) -> float:
    s = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
    s2 = s * s
    return float(s2.sum() ** 2 / (s2 * s2).sum())


def mean_pairwise_cosine(mat: np.ndarray) -> float:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    unit = mat / np.maximum(norms, 1e-12)
    gram = unit @ unit.T
    n = mat.shape[0]
    return float((gram.sum() - np.trace(gram)) / (n * (n - 1))) if n > 1 else 0.0


def table_stats(table: np.ndarray, used_codes: np.ndarray) -> dict:
    used_mask = np.zeros(table.shape[0], dtype=bool)
    used_mask[used_codes] = True
    active = table[used_mask]
    norms = np.linalg.norm(table, axis=1)
    active_norms = norms[used_mask] if active.size else np.zeros(1)
    return {
        "rows": int(table.shape[0]),
        "dim": int(table.shape[1]),
        "active_codes": int(used_mask.sum()),
        "table_svd_effective_rank": effective_rank_from_matrix(table),
        "active_table_svd_effective_rank": effective_rank_from_matrix(active) if active.shape[0] > 1 else 0.0,
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "active_norm_mean": float(active_norms.mean()),
        "table_mean_pairwise_cos": mean_pairwise_cosine(table),
        "active_table_mean_pairwise_cos": mean_pairwise_cosine(active) if active.shape[0] > 1 else 0.0,
    }


def load_candidate(root: Path, key: str, result_file: str) -> dict:
    result_path = HERE / result_file
    result = json.loads(result_path.read_text())
    sid_path = Path(result["stage2_provenance"]["result_item_sids"])
    sid = json.loads(sid_path.read_text())
    return {
        "arm": result["arm"],
        "result": result,
        "result_path": result_path,
        "sid": sid,
        "sid_path": sid_path,
        "run_dir": sid_path.parent,
        "result_json": str(result_path.relative_to(root)),
        "result_json_sha256": sha256_file(result_path),
    }


def main() -> None:
    root = V46.repo_root()
    target_path = root / TARGET_REL
    target_data = np.load(target_path, allow_pickle=True)
    target = np.asarray(target_data["coords"], dtype=np.float32)
    valid = np.asarray(target_data["valid"], dtype=bool).reshape(-1)
    idx_valid, nbr = V61.target_knn(target, valid)
    cands = {key: load_candidate(root, key, rel) for key, rel in CANDIDATES.items()}

    tree = root / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v53_hyperbolic_rq"
    sys.path.insert(0, str(tree))
    import train_rqvae as T  # noqa: E402
    from model import RQVAE  # noqa: E402

    embeddings = np.load(
        root / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
    ).astype(np.float32)
    x_tensor = torch.from_numpy(embeddings)

    outputs = {}
    for key, cand in cands.items():
        ckpt = torch.load(cand["run_dir"] / "rqvae_best.pth", map_location="cpu", weights_only=False)
        state = ckpt["state_dict"]
        model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1], distance=T.DISTANCE).to("cpu")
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
        exp = np.asarray(
            [[int(v) for v in sid[str(i)][:3]] for i in range(tok.shape[0])], dtype=np.int64
        )
        mismatch = int((tok != exp).any(axis=1).sum())
        codebooks = []
        usage = []
        for level in range(3):
            table = state[f"rq.vq_layers.{level}.embed.weight"].detach().cpu().numpy().astype(np.float64)
            used = np.unique(tok[:, level])
            counts = np.bincount(tok[:, level], minlength=table.shape[0])
            codebooks.append(table_stats(table, used))
            usage.append({
                "used": int(used.size),
                "max_bucket": int(counts.max()),
                "usage_entropy_bits": entropy_bits(tok[:, level]),
                "unused": int((counts == 0).sum()),
            })
        # conditional level structure from exported SID/tokens
        l1 = tok[:, 0]
        l2 = tok[:, :2]
        l3 = tok[:, :3]
        l1_children = {}
        l2_children = {}
        for i in range(len(tok)):
            l1_children.setdefault(int(l1[i]), set()).add(int(tok[i, 1]))
            l2_children.setdefault((int(tok[i, 0]), int(tok[i, 1])), set()).add(int(tok[i, 2]))
        child_counts = np.array([len(v) for v in l1_children.values()], dtype=np.float64)
        l2_child_counts = np.array([len(v) for v in l2_children.values()], dtype=np.float64)
        cond = {
            "L1_entropy_bits": entropy_bits(l1),
            "L2_entropy_bits": entropy_bits(l2),
            "L3_entropy_bits": entropy_bits(l3),
            "L2_given_L1_bits": entropy_bits(l2) - entropy_bits(l1),
            "L3_given_L2_bits": entropy_bits(l3) - entropy_bits(l2),
            "l1_groups": int(len(l1_children)),
            "l2_groups": int(len(l2_children)),
            "l1_children_mean": float(child_counts.mean()),
            "l1_children_max": int(child_counts.max()),
            "l2_children_mean": float(l2_child_counts.mean()),
            "l2_children_max": int(l2_child_counts.max()),
            "l2_singleton_child_fraction": float((l2_child_counts == 1).mean()),
        }
        # encoder output and quantized-level norms/effective ranks
        enc_svd = np.linalg.svd(enc - enc.mean(axis=0, keepdims=True), compute_uv=False)
        enc_eff = float((enc_svd ** 2).sum() ** 2 / ((enc_svd ** 4).sum() + 1e-18))
        level_stats = []
        for level_vec in lvl:
            level_stats.append({
                "norm_mean": float(np.linalg.norm(level_vec, axis=1).mean()),
                "svd_effective_rank": effective_rank_from_matrix(level_vec),
                "mean_pairwise_cos": mean_pairwise_cosine(level_vec[:512]),
            })
        sidq = None
        md = cand["result"].get("mechanism_diagnosis", {}).get("stage2", {})
        sidq = md.get("sid_quality")
        outputs[key] = {
            "arm": cand["arm"],
            "result_json": cand["result_json"],
            "result_json_sha256": cand["result_json_sha256"],
            "sid_path": str(cand["sid_path"]),
            "sid_sha256": sha256_file(cand["sid_path"]),
            "export_token_mismatch_rows": mismatch,
            "codebook_tables": codebooks,
            "codebook_usage": usage,
            "conditional_structure": cond,
            "encoder_output": {
                "norm_mean": float(np.linalg.norm(enc, axis=1).mean()),
                "norm_std": float(np.linalg.norm(enc, axis=1).std()),
                "svd_effective_rank_centered": enc_eff,
                "mean_pairwise_cos": mean_pairwise_cosine(enc[:512]),
                "quantized_norm_mean": float(np.linalg.norm(q, axis=1).mean()),
            },
            "quantized_level_geometry": level_stats,
            "stage2_sid_quality": sidq,
            "stage3_layer_hits": cand["result"]["stage3_run"].get("layer_hits", {}),
            "stage3_metrics": cand["result"]["stage3_run"]["metrics"],
        }

    ref = V61.reference_hierarchy(cands, valid, idx_valid, nbr)
    payload = {
        "schema": "genrec.motifgraphsid.v65_codebook_encoder_geometry_diagnostic/1",
        "scope": "diagnostic_only_no_formal_training",
        "independence_and_leakage_boundary": {
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "reference_source": "results/stage0_build_parquet_2018/valid.parquet",
            "target_path": TARGET_REL,
            "target_sha256": sha256_file(target_path),
            "valid_target_items": int(valid.sum()),
        },
        "candidates": outputs,
        "reference_hierarchy": ref,
    }
    out_path = HERE / "V65_DIAGNOSTIC_CODEBOOK_ENCODER_GEOMETRY.json"
    out_path.write_text(json.dumps(V61.to_py(payload), indent=2) + "\n", encoding="utf-8")
    print(out_path)
    print("sha256", sha256_file(out_path))
    for key, item in outputs.items():
        cbs = item["codebook_tables"]
        us = item["codebook_usage"]
        cs = item["conditional_structure"]
        print(
            key,
            "cb_eff", [round(c["table_svd_effective_rank"], 2) for c in cbs],
            "cb_norm", [round(c["norm_mean"], 3) for c in cbs],
            "used", [u["used"] for u in us],
            "he", [round(u["usage_entropy_bits"], 2) for u in us],
            "cond", {k: round(cs[k], 3) for k in ("L2_given_L1_bits", "L3_given_L2_bits", "l1_children_mean", "l2_singleton_child_fraction")},
            "enc_eff", round(item["encoder_output"]["svd_effective_rank_centered"], 2),
            "enc_norm", round(item["encoder_output"]["norm_mean"], 3),
        )


if __name__ == "__main__":
    main()
