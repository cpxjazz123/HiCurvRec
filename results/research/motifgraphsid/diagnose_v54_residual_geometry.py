#!/usr/bin/env python3
"""Reproducible v54 diagnostic: residual readout geometry of v41 vs v53 and
independent validation multi-scale reference hierarchy.

Only training-side artifacts (frozen target, saved RQ-VAE checkpoints, SID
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
CANDIDATES = {
    "v41": {
        "arm": "TIGER_2018_motifgraphsid_v41_hyperbolic_rq",
        "result": "STAGE3_RESULT_v41_hyperbolic.json",
        "tree": "stage2_RQ-VAE/TIGER_2018_motifgraphsid_v53_hyperbolic_rq",
    },
    "v53": {
        "arm": "TIGER_2018_motifgraphsid_v53_hyperbolic_rq",
        "result": "STAGE3_RESULT_v53_hyperbolic.json",
        "tree": "stage2_RQ-VAE/TIGER_2018_motifgraphsid_v53_hyperbolic_rq",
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
    run_dir = sid_path.parent
    target_path = (
        root / "results" / "research" / "motifgraphsid"
        / "motifgraphsid_target_v53_hyperbolic.npz"
    )
    return {
        "arm": meta["arm"],
        "result": result,
        "result_path": result_path,
        "sid": sid,
        "sid_path": sid_path,
        "sid_sha256": sha256_file(sid_path),
        "run_dir": run_dir,
        "tree": root / meta["tree"],
        "target_path": target_path,
    }


def prepare_model_runner(root: Path):
    tree = root / "stage2_RQ-VAE" / "TIGER_2018_motifgraphsid_v53_hyperbolic_rq"
    sys.path.insert(0, str(tree))
    import train_rqvae as T  # noqa: E402
    from model import RQVAE  # noqa: E402

    embeddings = np.load(root / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").astype(np.float32)
    x_tensor = torch.from_numpy(embeddings)
    return T, RQVAE, x_tensor, embeddings.shape[1]


def run_candidate_model(cand: dict, T, RQVAE, x_tensor, in_dim: int, target_coords: np.ndarray) -> dict:
    run_dir = cand["run_dir"]
    ckpt = torch.load(run_dir / "rqvae_best.pth", map_location="cpu", weights_only=False)
    config = T._tokenizer_config()
    model = RQVAE(config, in_dim=in_dim, distance=T.DISTANCE).to("cpu")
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
        prediction = head(quantized)
        prediction_level1 = head(q1)
        prediction_residual = F.linear(q2 + q3, head.weight, None)
    tok = tokens.numpy().astype(np.int64)
    sid = cand["sid"]
    expected = np.asarray(
        [[int(x) for x in sid[str(i)][:3]] for i in range(tok.shape[0])],
        dtype=np.int64,
    )
    mismatch_rows = int((tok != expected).any(axis=1).sum())
    if mismatch_rows > 4:
        raise ValueError(
            f"checkpoint tokens disagree with exported SID for {cand['arm']}: "
            f"{mismatch_rows} rows"
        )
    return {
        "tokens": tok,
        "quantized": quantized.numpy(),
        "q1": q1.numpy(),
        "q2": q2.numpy(),
        "q3": q3.numpy(),
        "prediction": prediction.numpy(),
        "prediction_level1": prediction_level1.numpy(),
        "prediction_residual": prediction_residual.numpy(),
        "head_weight": head.weight.detach().numpy(),
        "head_bias": head.bias.detach().numpy(),
        "export_token_mismatch_rows": mismatch_rows,
    }


def residual_geometry(
    model_data: dict,
    target: np.ndarray,
    valid: np.ndarray,
    idx_valid: np.ndarray,
    nbr: np.ndarray,
) -> dict:
    tv = target[idx_valid]
    pv = model_data["prediction"][idx_valid]
    p1v = model_data["prediction_level1"][idx_valid]
    prv = model_data["prediction_residual"][idx_valid]
    q1v = model_data["q1"][idx_valid]
    q2v = model_data["q2"][idx_valid]
    q3v = model_data["q3"][idx_valid]
    tres = tv - p1v
    diff = pv - tv
    rd = prv - tres
    w = model_data["head_weight"]
    sv = np.linalg.svd(w, compute_uv=False)
    eff_rank = float((sv * sv).sum() ** 2 / (sv ** 4).sum())
    tok = model_data["tokens"]
    out = {
        "full_huber": huber_mean(diff),
        "residual_huber": huber_mean(rd),
        "full_hyperbolic_distance": float(hyperbolic_tangent_pairs(pv, tv).mean()),
        "residual_hyperbolic_distance": float(hyperbolic_tangent_pairs(prv, tres).mean()),
        "prediction_norm_mean": float(np.linalg.norm(pv, axis=1).mean()),
        "prediction_level1_norm_mean": float(np.linalg.norm(p1v, axis=1).mean()),
        "prediction_residual_norm_mean": float(np.linalg.norm(prv, axis=1).mean()),
        "target_residual_norm_mean": float(np.linalg.norm(tres, axis=1).mean()),
        "q1_norm_mean": float(np.linalg.norm(q1v, axis=1).mean()),
        "q2_norm_mean": float(np.linalg.norm(q2v, axis=1).mean()),
        "q3_norm_mean": float(np.linalg.norm(q3v, axis=1).mean()),
        "cosine_full_target": float(cosine_rows(pv, tv).mean()),
        "cosine_level1_target": float(cosine_rows(p1v, tv).mean()),
        "cosine_residual_target_residual": float(cosine_rows(prv, tres).mean()),
        "cosine_residual_target": float(cosine_rows(prv, tv).mean()),
        "head_singular_values": [float(x) for x in sv],
        "head_effective_rank": eff_rank,
        "head_bias_norm": float(np.linalg.norm(model_data["head_bias"])),
        "codebook_used": [int(len(np.unique(tok[:, i]))) for i in range(3)],
        "codebook_max_bucket": [int(np.bincount(tok[:, i], minlength=256).max()) for i in range(3)],
        "distinct_l2_prefixes": int(len(np.unique(tok[:, :2], axis=0))),
        "distinct_l3_triples": int(len(np.unique(tok, axis=0))),
        "neighbor_consistency": {},
    }
    for k in K_NEIGHBORS:
        nn = nbr[:, :k]
        nbr_tres = tres[nn]
        rbar = nbr_tres.mean(axis=1)
        nbr_t = tv[nn].mean(axis=1)
        delta = tv - nbr_t
        p0 = prv[nn[:, 0]]
        prest = prv[nn[:, 1:]]
        p0_rep = np.repeat(p0[:, None, :], k - 1, axis=1).reshape(-1, 32)
        c_pres_nbr = float(
            cosine_rows(p0_rep, prest.reshape(-1, 32)).reshape(len(idx_valid), k - 1).mean()
        )
        r0 = tres[nn[:, 0]]
        rrest = tres[nn[:, 1:]]
        r0_rep = np.repeat(r0[:, None, :], k - 1, axis=1).reshape(-1, 32)
        c_res_nbr = float(
            cosine_rows(r0_rep, rrest.reshape(-1, 32)).reshape(len(idx_valid), k - 1).mean()
        )
        t0 = tv[nn[:, 0]]
        trest = tv[nn[:, 1:]]
        c_t_nbr = float(
            (np.repeat(t0[:, None, :], k - 1, axis=1).reshape(-1, 32) * trest.reshape(-1, 32))
            .sum(axis=1)
            .reshape(len(idx_valid), k - 1)
            .mean()
        )
        out["neighbor_consistency"][str(k)] = {
            "cosine_prediction_residual_neighbor_residual_mean": float(
                cosine_rows(prv, rbar).mean()
            ),
            "cosine_target_residual_neighbor_residual_mean": float(
                cosine_rows(tres, rbar).mean()
            ),
            "cosine_prediction_residual_local_contrast": float(
                cosine_rows(prv, delta).mean()
            ),
            "cosine_target_residual_local_contrast": float(
                cosine_rows(tres, delta).mean()
            ),
            "cosine_prediction_residual_neighbor_pairs": c_pres_nbr,
            "cosine_target_residual_neighbor_pairs": c_res_nbr,
            "cosine_target_neighbor_pairs": c_t_nbr,
        }
    return out


def reference_hierarchy(
    cands: dict,
    target_valid: np.ndarray,
    idx_valid: np.ndarray,
    nbr: np.ndarray,
) -> dict:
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
        labels = {
            f"L{lvl}": V49.factorize_prefix_sid(common_indices, sid, lvl)
            for lvl in (1, 2, 3)
        }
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


def main() -> None:
    root = V46.repo_root()
    V46.self_test()
    V49.self_test()
    target_data = np.load(
        root / "results" / "research" / "motifgraphsid" / "motifgraphsid_target_v53_hyperbolic.npz",
        allow_pickle=True,
    )
    target = np.asarray(target_data["coords"], dtype=np.float32)
    valid = np.asarray(target_data["valid"], dtype=bool).reshape(-1)
    idx_valid, nbr = target_knn(target, valid)
    cands = {key: load_candidate(root, key) for key in CANDIDATES}
    target_hashes = {key: sha256_file(c["target_path"]) for key, c in cands.items()}
    if len(set(target_hashes.values())) != 1:
        raise ValueError("diagnostic expects identical target copies: " + repr(target_hashes))
    T, RQVAE, x_tensor, in_dim = prepare_model_runner(root)
    outputs = {}
    for key, cand in cands.items():
        model_data = run_candidate_model(cand, T, RQVAE, x_tensor, in_dim, target)
        outputs[key] = {
            "arm": cand["arm"],
            "result_json": str(cand["result_path"].relative_to(root)),
            "result_json_sha256": sha256_file(cand["result_path"]),
            "sid_path": str(cand["sid_path"]),
            "sid_sha256": cand["sid_sha256"],
            "export_token_mismatch_rows": model_data["export_token_mismatch_rows"],
            "residual_geometry": residual_geometry(model_data, target, valid, idx_valid, nbr),
            "stage3_metrics": cand["result"]["stage3_run"]["metrics"],
            "stage3_layer_hits": cand["result"]["stage3_run"].get("layer_hits", {}),
        }
    ref = reference_hierarchy(cands, valid, idx_valid, nbr)
    payload = {
        "schema": "genrec.motifgraphsid.v54_residual_geometry_diagnostic/1",
        "scope": "diagnostic_only",
        "independence_and_leakage_boundary": {
            "test_parquet_used": False,
            "training_fusion_events_used_for_reference": False,
            "reference_source": "results/stage0_build_parquet_2018/valid.parquet",
            "target_path": "results/research/motifgraphsid/motifgraphsid_target_v53_hyperbolic.npz",
            "target_sha256": next(iter(target_hashes.values())),
            "valid_target_items": int(valid.sum()),
        },
        "target_geometry": {
            "effective_rank": float(
                (np.linalg.svd(target[valid], compute_uv=False) ** 2).sum()
                ** 2
                / (np.linalg.svd(target[valid], compute_uv=False) ** 4).sum()
            ),
            "norm_mean": float(np.linalg.norm(target[valid], axis=1).mean()),
            "mean_pairwise_cos": float(
                ((target[valid].sum(axis=0) @ target[valid].sum(axis=0))
                 - (target[valid] * target[valid]).sum())
                / (valid.sum() * (valid.sum() - 1))
            ),
        },
        "candidates": outputs,
        "reference_hierarchy": ref,
    }
    out_path = HERE / "V54_DIAGNOSTIC_RESIDUAL_GEOMETRY.json"
    out_path.write_text(json.dumps(to_py(payload), indent=2) + "\n", encoding="utf-8")
    print(out_path)
    print("sha256", sha256_file(out_path))
    for key, item in outputs.items():
        rg = item["residual_geometry"]
        print(
            key,
            "huber", round(rg["full_huber"], 6),
            "res_huber", round(rg["residual_huber"], 6),
            "dH_res", round(rg["residual_hyperbolic_distance"], 4),
            "norms", round(rg["prediction_residual_norm_mean"], 4), round(rg["target_residual_norm_mean"], 4),
            "cos_res", round(rg["cosine_residual_target_residual"], 4),
            "L1", rg["codebook_used"][0], "pairs", rg["distinct_l2_prefixes"], "triples", rg["distinct_l3_triples"],
            "k10_pres_rbar", round(rg["neighbor_consistency"]["10"]["cosine_prediction_residual_neighbor_residual_mean"], 4),
            "k10_pres_nbr", round(rg["neighbor_consistency"]["10"]["cosine_prediction_residual_neighbor_pairs"], 4),
        )


if __name__ == "__main__":
    main()
