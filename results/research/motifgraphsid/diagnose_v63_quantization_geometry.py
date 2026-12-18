#!/usr/bin/env python3
"""Reproducible v63 diagnostic (no formal training): decompose q1 vs q2+q3 angular
readout objectives, head spectrum, and quantization quality for v41/v54/v60/v62
against the frozen target and the independent validation multi-scale reference hierarchy.

Only training-side artifacts (frozen target, saved RQ-VAE/head checkpoints, SID
exports) and results/stage0_build_parquet_2018/valid.parquet are read.
test.parquet labels are never used.
"""
from __future__ import annotations

import hashlib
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

SCALES = (5, 10, 20, 50, 100)
K_NEIGHBORS = (5, 10, 20, 50)
MAX_K = 50
TARGET_REL = "results/research/motifgraphsid/motifgraphsid_target_v53_hyperbolic.npz"
CANDIDATES = {
    "v41": {
        "arm": "TIGER_2018_motifgraphsid_v41_hyperbolic_rq",
        "result": "STAGE3_RESULT_v41_hyperbolic.json",
    },
    "v54": {
        "arm": "TIGER_2018_motifgraphsid_v54_hyperbolic_rq",
        "result": "STAGE3_RESULT_v54_hyperbolic.json",
    },
    "v60": {
        "arm": "TIGER_2018_motifgraphsid_v60_hyperbolic_rq",
        "result": "STAGE3_RESULT_v60_hyperbolic.json",
    },
    "v62": {
        "arm": "TIGER_2018_motifgraphsid_v62_hyperbolic_rq",
        "result": "STAGE3_RESULT_v62_hyperbolic.json",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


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


def cosine_rows(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    an = np.linalg.norm(a, axis=1)
    bn = np.linalg.norm(b, axis=1)
    return (a * b).sum(axis=1) / np.maximum(an * bn, eps)


def normalize_rows(a: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(n, eps)


def hyperbolic_tangent_pairs(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    an = np.linalg.norm(a, axis=1)
    bn = np.linalg.norm(b, axis=1)
    cos = (a * b).sum(axis=1) / np.maximum(an * bn, eps)
    cos = np.clip(cos, -1.0, 1.0)
    radial = np.sinh(0.5 * (an - bn))
    angular = 0.5 * np.sinh(an) * np.sinh(bn) * np.maximum(1.0 - cos, 0.0)
    return 2.0 * np.arcsinh(np.sqrt(radial * radial + angular + eps * eps))


def huber_mean(diff: np.ndarray, delta: float = 1.0) -> float:
    absolute = np.abs(diff)
    return float(np.where(absolute <= delta, 0.5 * diff * diff, absolute - 0.5 * delta).mean())


def target_knn(target: np.ndarray, valid: np.ndarray, k: int = MAX_K) -> tuple[np.ndarray, np.ndarray]:
    idx = np.flatnonzero(valid)
    tv = target[idx]
    tvn = tv / np.sqrt((tv * tv).sum(axis=1, keepdims=True) + 1e-12)
    n = len(idx)
    nbr = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, 512):
        end = min(start + 512, n)
        sim = tvn[start:end] @ tvn.T
        sim[np.arange(end - start), np.arange(start, end)] = -np.inf
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(sim, part, axis=1)
        order = np.argsort(-vals, axis=1, kind="stable")
        nbr[start:end] = np.take_along_axis(part, order, axis=1)
    return idx, nbr


def load_candidate(root: Path, key: str) -> dict:
    meta = CANDIDATES[key]
    result_path = HERE / meta["result"]
    result = json.loads(result_path.read_text())
    sid_path = Path(result["stage2_provenance"]["result_item_sids"])
    sid = json.loads(sid_path.read_text())
    return {
        "arm": meta["arm"],
        "result": result,
        "result_path": result_path,
        "sid": sid,
        "sid_path": sid_path,
        "sid_sha256": sha256_file(sid_path),
        "run_dir": sid_path.parent,
    }


def prepare_model_runner(root: Path):
    tree = root / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v53_hyperbolic_rq"
    sys.path.insert(0, str(tree))
    import train_rqvae as T  # noqa: E402
    from model import RQVAE  # noqa: E402

    embeddings = np.load(root / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").astype(np.float32)
    return T, RQVAE, torch.from_numpy(embeddings), embeddings.shape[1]


def run_candidate_model(cand: dict, T, RQVAE, x_tensor, in_dim: int) -> dict:
    run_dir = cand["run_dir"]
    ckpt = torch.load(run_dir / "rqvae_best.pth", map_location="cpu", weights_only=False)
    model = RQVAE(T._tokenizer_config(), in_dim=in_dim, distance=T.DISTANCE).to("cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    head = T.build_readout(32, 32).to("cpu")
    head_ckpt = torch.load(run_dir / "motifgraphsid_head.pth", map_location="cpu", weights_only=False)
    head.load_state_dict(head_ckpt["state_dict"])
    head.eval()
    with torch.no_grad():
        _, _, _, tokens, quantized, levels = model(
            x_tensor, return_quantized=True, return_levels=True
        )
        q1, q2, q3 = levels
        q_rest = q2 + q3
        p_full = head(quantized)
        p1 = head(q1)
        p_full_from_parts = p1 + F.linear(q_rest, head.weight, None)
        p_res = F.linear(q_rest, head.weight, None)
    tok = tokens.numpy().astype(np.int64)
    sid = cand["sid"]
    expected = np.asarray(
        [[int(x) for x in sid[str(i)][:3]] for i in range(tok.shape[0])], dtype=np.int64
    )
    mismatch_rows = int((tok != expected).any(axis=1).sum())
    if mismatch_rows > 4:
        raise ValueError(
            f"checkpoint tokens disagree with exported SID for {cand['arm']}: {mismatch_rows} rows"
        )
    return {
        "tokens": tok,
        "quantized": quantized.numpy(),
        "q1": q1.numpy(),
        "q2": q2.numpy(),
        "q3": q3.numpy(),
        "p_full": p_full.numpy(),
        "p1": p1.numpy(),
        "p_res": p_res.numpy(),
        "p_full_from_parts": p_full_from_parts.numpy(),
        "head_weight": head.weight.detach().numpy(),
        "head_bias": head.bias.detach().numpy(),
        "export_token_mismatch_rows": mismatch_rows,
    }


def decomposed_geometry(model_data: dict, target: np.ndarray, valid: np.ndarray, idx_valid: np.ndarray, nbr: np.ndarray) -> dict:
    tv = target[idx_valid]
    q = model_data["quantized"][idx_valid]
    q1v = model_data["q1"][idx_valid]
    q2v = model_data["q2"][idx_valid]
    q3v = model_data["q3"][idx_valid]
    pf = model_data["p_full"][idx_valid]
    p1v = model_data["p1"][idx_valid]
    prv = model_data["p_res"][idx_valid]
    # target residual relative to detached p1 direction (v53/v54 objective)
    tres = tv - p1v
    # orthogonalized target residual: remove projection onto detach(p1) direction
    p1_unit = normalize_rows(p1v)
    proj_scalar = (tres * p1_unit).sum(axis=1, keepdims=True)
    tres_perp = tres - proj_scalar * p1_unit
    # orthogonalized prediction residual: remove p1 direction
    proj_pred = (prv * p1_unit).sum(axis=1, keepdims=True)
    pres_perp = prv - proj_pred * p1_unit
    # unit sphere
    pf_hat = normalize_rows(pf)
    t_hat = normalize_rows(tv)
    p1_hat = normalize_rows(p1v)
    pres_hat = normalize_rows(prv)
    tres_hat = normalize_rows(tres)
    tres_perp_hat = normalize_rows(tres_perp)
    pres_perp_hat = normalize_rows(pres_perp)
    w = model_data["head_weight"]
    sv = np.linalg.svd(w, compute_uv=False)
    eff_rank = float((sv * sv).sum() ** 2 / (sv ** 4).sum())
    tok = model_data["tokens"]
    out = {
        "full_huber": huber_mean(pf - tv),
        "residual_huber_relative_to_p1": huber_mean(prv - tres),
        "orthogonalized_residual_huber": huber_mean(pres_perp - tres_perp),
        "full_lorentz_unnormalized": float(hyperbolic_tangent_pairs(pf, tv).mean()),
        "full_lorentz_unit": float(hyperbolic_tangent_pairs(pf_hat, t_hat).mean()),
        "level1_lorentz_unit": float(hyperbolic_tangent_pairs(p1_hat, t_hat).mean()),
        "residual_lorentz_unnormalized": float(hyperbolic_tangent_pairs(prv, tres).mean()),
        "residual_lorentz_unit": float(hyperbolic_tangent_pairs(pres_hat, tres_hat).mean()),
        "orthogonalized_residual_lorentz_unit": float(
            hyperbolic_tangent_pairs(pres_perp_hat, tres_perp_hat).mean()
        ),
        "cosine": {
            "full_target": float(cosine_rows(pf, tv).mean()),
            "level1_target": float(cosine_rows(p1v, tv).mean()),
            "residual_target_residual": float(cosine_rows(prv, tres).mean()),
            "orthogonalized_residual_target_residual": float(
                cosine_rows(pres_perp, tres_perp).mean()
            ),
            "residual_level1": float(cosine_rows(prv, p1v).mean()),
            "target_residual_level1": float(cosine_rows(tres, p1v).mean()),
            "orthogonalized_pred_vs_target": float(cosine_rows(pres_perp, tres_perp).mean()),
            "pred_perp_vs_target_residual": float(cosine_rows(pres_perp, tres).mean()),
            "pred_residual_vs_target_perp": float(cosine_rows(prv, tres_perp).mean()),
        },
        "norms": {
            "full_prediction_mean": float(np.linalg.norm(pf, axis=1).mean()),
            "full_target_mean": float(np.linalg.norm(tv, axis=1).mean()),
            "level1_prediction_mean": float(np.linalg.norm(p1v, axis=1).mean()),
            "residual_prediction_mean": float(np.linalg.norm(prv, axis=1).mean()),
            "residual_target_mean": float(np.linalg.norm(tres, axis=1).mean()),
            "orthogonalized_residual_prediction_mean": float(np.linalg.norm(pres_perp, axis=1).mean()),
            "orthogonalized_residual_target_mean": float(np.linalg.norm(tres_perp, axis=1).mean()),
            "residual_target_projection_fraction": float(
                np.linalg.norm(proj_scalar * p1_unit, axis=1).mean()
                / max(np.linalg.norm(tres, axis=1).mean(), 1e-12)
            ),
            "pred_residual_projection_fraction": float(
                np.linalg.norm(proj_pred * p1_unit, axis=1).mean()
                / max(np.linalg.norm(prv, axis=1).mean(), 1e-12)
            ),
            "q1_mean": float(np.linalg.norm(q1v, axis=1).mean()),
            "q2_mean": float(np.linalg.norm(q2v, axis=1).mean()),
            "q3_mean": float(np.linalg.norm(q3v, axis=1).mean()),
            "q_rest_mean": float(np.linalg.norm(q2v + q3v, axis=1).mean()),
            "quantized_total_mean": float(np.linalg.norm(q, axis=1).mean()),
        },
        "head": {
            "singular_values": [float(x) for x in sv],
            "effective_rank": eff_rank,
            "bias_norm": float(np.linalg.norm(model_data["head_bias"])),
            "full_from_parts_max_abs_error": float(
                np.abs(model_data["p_full"] - model_data["p_full_from_parts"]).max()
            ),
        },
        "sid": {
            "codebook_used": [int(len(np.unique(tok[:, i]))) for i in range(3)],
            "codebook_max_bucket": [int(np.bincount(tok[:, i], minlength=256).max()) for i in range(3)],
            "distinct_l2_prefixes": int(len(np.unique(tok[:, :2], axis=0))),
            "distinct_l3_triples": int(len(np.unique(tok, axis=0))),
            "l3_collision": float(1.0 - len(np.unique(tok, axis=0)) / tok.shape[0]),
        },
        "neighbor_consistency": {},
    }
    for k in K_NEIGHBORS:
        nn = nbr[:, :k]
        nbr_t = tv[nn].mean(axis=1)
        nbr_tres = tres[nn].mean(axis=1)
        delta = tv - nbr_t
        out["neighbor_consistency"][str(k)] = {
            "cosine_pred_residual_neighbor_residual_mean": float(cosine_rows(prv, nbr_tres).mean()),
            "cosine_target_residual_neighbor_residual_mean": float(cosine_rows(tres, nbr_tres).mean()),
            "cosine_orth_pred_residual_neighbor_orth_residual_mean": float(
                cosine_rows(pres_perp, nbr_tres - (nbr_tres * p1_unit).sum(axis=1, keepdims=True) * p1_unit).mean()
            ),
            "cosine_pred_residual_local_contrast": float(cosine_rows(prv, delta).mean()),
            "cosine_target_residual_local_contrast": float(cosine_rows(tres, delta).mean()),
        }
    return out


def reference_hierarchy(cands: dict, target_valid: np.ndarray, idx_valid: np.ndarray, nbr: np.ndarray) -> dict:
    root = V46.repo_root()
    reference = V49.build_reference(root)
    n_items = max(int(k) for c in cands.values() for k in c["sid"]) + 1
    normalized, ref_stats = V49.build_normalized_reference(
        root, n_items, reference["histories"], reference["next_targets"]
    )
    supported = np.asarray(normalized.getnnz(axis=1) > 0)
    common_indices = np.flatnonzero(supported & target_valid.astype(bool)).astype(np.int64)
    normalized_common = normalized[common_indices].tocsr()
    ref_top, _ = V46.sparse_topk_neighbors(normalized_common, V49.MAX_K)
    valid_pos = {int(item): idx for idx, item in enumerate(idx_valid)}
    ref_top10_items = common_indices[ref_top[:, :10]]
    target_top10_items = np.empty_like(ref_top10_items)
    for row, item in enumerate(common_indices):
        target_top10_items[row] = idx_valid[nbr[valid_pos[int(item)], :10]]
    overlap_at_10 = float(
        np.mean(
            [
                len(set(ref_top10_items[r]) & set(target_top10_items[r])) / 10.0
                for r in range(len(common_indices))
            ]
        )
    )
    out = {
        "reference": {
            "valid_parquet": str(reference["valid_path"]),
            "valid_parquet_sha256": sha256_file(reference["valid_path"]),
            "valid_rows": reference["valid_rows"],
            **ref_stats,
            "common_valid_supported_items": int(common_indices.size),
            "target_reference_top10_overlap": overlap_at_10,
        },
        "candidates": {},
    }
    for key, cand in cands.items():
        sid = cand["sid"]
        labels = {f"L{lvl}": V49.factorize_prefix_sid(common_indices, sid, lvl) for lvl in (1, 2, 3)}
        partition = {lvl: V49.partition_counts(lbl) for lvl, lbl in labels.items()}
        captures = {lvl: V49.reference_edge_capture(lbl, ref_top, V49.SCALES) for lvl, lbl in labels.items()}
        pair_frac = {lvl: partition[lvl]["pair_fraction"] for lvl in V49.LEVELS}
        enrichment = {}
        for lvl in V49.LEVELS:
            enrichment[lvl] = {}
            for k in V49.SCALES:
                kk = str(k)
                cap = captures[lvl][kk]["edge_capture"]
                enrichment[lvl][kk] = {
                    "enrichment_ratio": float(cap / pair_frac[lvl]) if pair_frac[lvl] > 1e-15 else None
                }
        nested = V49.nested_edge_metrics(captures, pair_frac, V49.SCALES)
        out["candidates"][key] = {
            "partition": partition,
            "edge_capture": captures,
            "enrichment": enrichment,
            "nested_refinement": nested,
        }
    return out


def _stage2_summary(root: Path, arm: str) -> dict:
    files = sorted((root / "results" / "stage2_RQ-VAE" / arm / "stage2_metrics").glob("*.json"))
    if not files:
        return {}
    data = json.loads(files[0].read_text())
    keys = (
        "l1_hard_er", "l1_positive_hit_rate", "l1_negative_hit_probability",
        "l1_distinct", "distinct_l2_prefixes", "distinct_l3_triples",
        "l2_collision", "l3_collision", "l3_refinement_gain_bits",
        "codebook_occupancy", "max_bucket_by_level", "stage2_dynamics",
    )
    return {k: data.get(k) for k in keys}


def _sid_quality(root: Path, cand: dict) -> dict:
    try:
        sys.path.insert(0, str(root))
        from tools.stage3_runtime import sid_quality as Q
        sid_path = Path(cand["result"]["stage2_provenance"]["result_item_sids"])
        ckpt = sid_path.parent / "rqvae_best.pth"
        emb = root / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
        verdict = Q.evaluate(str(sid_path), embeddings_path=str(emb), checkpoint_path=str(ckpt))
        return {k: verdict.get(k) for k in ("quant_error", "effective_rank", "warnings")}
    except Exception as exc:
        return {"error": repr(exc)}


def main() -> None:
    root = V46.repo_root()
    V46.self_test()
    V49.self_test()
    target_path = root / TARGET_REL
    target_data = np.load(target_path, allow_pickle=True)
    target = np.asarray(target_data["coords"], dtype=np.float32)
    valid = np.asarray(target_data["valid"], dtype=bool).reshape(-1)
    idx_valid, nbr = target_knn(target, valid)
    cands = {key: load_candidate(root, key) for key in CANDIDATES}
    T, RQVAE, x_tensor, in_dim = prepare_model_runner(root)
    outputs = {}
    for key, cand in cands.items():
        model_data = run_candidate_model(cand, T, RQVAE, x_tensor, in_dim)
        outputs[key] = {
            "arm": cand["arm"],
            "result_json": str(cand["result_path"].relative_to(root)),
            "result_json_sha256": sha256_file(cand["result_path"]),
            "sid_path": str(cand["sid_path"]),
            "sid_sha256": cand["sid_sha256"],
            "export_token_mismatch_rows": model_data["export_token_mismatch_rows"],
            "decomposed_geometry": decomposed_geometry(model_data, target, valid, idx_valid, nbr),
            "stage3_metrics": cand["result"]["stage3_run"]["metrics"],
            "stage3_layer_hits": cand["result"]["stage3_run"].get("layer_hits", {}),
            "stage3_protocol": cand["result"].get("stage3_protocol", {}),
            "stage2_metrics": _stage2_summary(root, cand["arm"]),
            "sid_quality": _sid_quality(root, cand),
        }
    ref = reference_hierarchy(cands, valid, idx_valid, nbr)
    tv = target[valid]
    sv_target = np.linalg.svd(tv, compute_uv=False)
    payload = {
        "schema": "genrec.motifgraphsid.v63_quantization_geometry_diagnostic/1",
        "scope": "diagnostic_only_no_formal_training",
        "independence_and_leakage_boundary": {
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "reference_source": "results/stage0_build_parquet_2018/valid.parquet",
            "target_path": TARGET_REL,
            "target_sha256": sha256_file(target_path),
            "valid_target_items": int(valid.sum()),
            "frozen_target_identical_across_candidates": True,
        },
        "target_geometry": {
            "effective_rank": float((sv_target ** 2).sum() ** 2 / (sv_target ** 4).sum()),
            "norm_mean": float(np.linalg.norm(tv, axis=1).mean()),
        },
        "candidates": outputs,
        "reference_hierarchy": ref,
    }
    out_path = HERE / "V63_DIAGNOSTIC_QUANTIZATION_GEOMETRY.json"
    out_path.write_text(json.dumps(to_py(payload), indent=2) + "\n", encoding="utf-8")
    print(out_path)
    print("sha256", sha256_file(out_path))
    for key, item in outputs.items():
        g = item["decomposed_geometry"]
        print(
            key,
            "huber", round(g["full_huber"], 6),
            "cos_full", round(g["cosine"]["full_target"], 4),
            "cos_p1_t", round(g["cosine"]["level1_target"], 4),
            "cos_pres_tres", round(g["cosine"]["residual_target_residual"], 4),
            "cos_orth", round(g["cosine"]["orthogonalized_residual_target_residual"], 4),
            "dH_res_unit", round(g["residual_lorentz_unit"], 4),
            "dH_orth_unit", round(g["orthogonalized_residual_lorentz_unit"], 4),
            "norms", round(g["norms"]["residual_prediction_mean"], 4), round(g["norms"]["residual_target_mean"], 4),
            "orth_norms", round(g["norms"]["orthogonalized_residual_prediction_mean"], 4), round(g["norms"]["orthogonalized_residual_target_mean"], 4),
            "proj_t", round(g["norms"]["residual_target_projection_fraction"], 4),
            "proj_p", round(g["norms"]["pred_residual_projection_fraction"], 4),
            "L1", g["sid"]["codebook_used"][0], "L2p", g["sid"]["distinct_l2_prefixes"], "L3t", g["sid"]["distinct_l3_triples"],
            "effrank", round(g["head"]["effective_rank"], 3),
        )


if __name__ == "__main__":
    main()
