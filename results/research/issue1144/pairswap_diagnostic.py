"""Issue #1144: v59c aligned signed exact pair-swap pre-check (no training)."""
from __future__ import annotations

import glob
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "stage2_RQ-VAE").is_dir() and (p / "results").is_dir())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v59c_alignswap_rq"
sys.path.insert(0, str(TREE))
import pairswap as PS  # noqa: E402
from model import RQVAE  # noqa: E402

OUT = Path(__file__).resolve().parent
BASE_SID = ROOT / "results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json"
TARGET = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
EMB = ROOT / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
TRAIN = ROOT / "results/stage0_build_parquet_2018/train.parquet"
CHECKPOINTS = sorted(glob.glob(str(ROOT / "results/stage2_RQ-VAE/_runs/*/TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth")))
PROTOCOL = OUT / "PREREGISTRATION.md"
SEEDS = (42, 43, 44)
PERMUTATIONS = 200


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def config():
    return SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3,
                           codebook_size=(256, 256, 256), codebook_dim=32,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def load_phase1(base_l1):
    import torch
    emb = np.load(EMB, allow_pickle=False).astype(np.float32)
    for path in CHECKPOINTS:
        state = torch.load(path, map_location="cpu", weights_only=False)
        model = RQVAE(config(), in_dim=emb.shape[1])
        model.load_state_dict(state["state_dict"]); model.eval()
        with torch.no_grad():
            tokens = model.get_indices(torch.from_numpy(emb), infer_use_sk=False).numpy()
            encoded = model.encoder(torch.from_numpy(emb)).numpy().astype(np.float64)
        if np.array_equal(tokens[:, 0], base_l1):
            phase_centers = model.rq.vq_layers[0].get_code_embs().detach().cpu().numpy().astype(np.float64)
            return path, state, model, encoded, tokens, phase_centers
    raise SystemExit("no Phase 1 checkpoint reproduces the base L1 column")


def moved_set(labels, base, mask):
    return set(np.flatnonzero((labels != base) & mask).tolist())


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def control_cut(edges, scheme, rng):
    cut = np.asarray(edges["cut_cost"], dtype=np.float64)
    if scheme == "global":
        return cut[rng.permutation(len(cut))]
    out = cut.copy()
    _, inv = np.unique(edges["strata"], axis=0, return_inverse=True)
    for stratum in np.unique(inv):
        idx = np.flatnonzero(inv == stratum)
        out[idx] = cut[rng.permutation(idx)]
    return out


def main():
    t0 = time.time()
    required = [BASE_SID, TARGET, EMB, TRAIN, ROOT.joinpath(*PS.GRAPH_REL), PROTOCOL]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise SystemExit("missing host assets: " + ", ".join(missing))
    payload = json.loads(BASE_SID.read_text())
    base_full = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    base_l1 = base_full[:, 0]
    graph = PS.load_reciprocal_graph(ROOT)
    edges = PS.forman_edges(graph)
    valid = np.asarray(graph.sum(axis=1)).ravel() > 0
    import pandas as pd
    frame = pd.read_parquet(TRAIN, columns=["seen_history", "target"])
    first_seen = PS.first_seen_from_frame(frame, len(base_l1))
    fit, evaluate, split_sha = PS.early_split(first_seen, valid)
    checkpoint, state, model, encoded, tokens, phase_centers = load_phase1(base_l1)
    centers = PS.fit_centers(encoded, fit)
    aligned, alignment = PS.align_centers(centers, phase_centers)
    cost = PS.pairwise_sq_distances(encoded, aligned)
    eta, eta_info = PS.derive_eta(cost, base_l1, edges, evaluate)
    PS.assert_degree_orthogonal(edges)
    fit_nearest = np.argmin(PS.pairwise_sq_distances(encoded[fit], aligned), axis=1)
    nn_agreement = float(np.mean(fit_nearest == base_l1[fit]))
    observed = PS.pair_swap(cost, base_l1, edges, eta=eta, eval_mask=evaluate, gate=False)
    observed_moved = moved_set(observed["labels"], base_l1, evaluate)
    observed_cut = float(observed["cut_reduction"])
    base_cut = PS.cut_value(base_l1, edges)
    control = {scheme: {"cut": [], "original": [], "moved": []} for scheme in ("global", "degree")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for scheme in ("global", "degree"):
            for _ in range(PERMUTATIONS):
                permuted = dict(edges)
                permuted["cut_cost"] = control_cut(edges, scheme, rng)
                result = PS.pair_swap(cost, base_l1, permuted, eta=eta, eval_mask=evaluate, gate=False)
                control[scheme]["cut"].append(float(result["cut_reduction"]))
                control[scheme]["original"].append(
                    float((base_cut - PS.cut_value(result["labels"], edges)) / base_cut) if base_cut > 0 else 0.0)
                control[scheme]["moved"].append(moved_set(result["labels"], base_l1, evaluate))
    pooled = control["global"]["cut"] + control["degree"]["cut"]
    degree_sets = {frozenset(m) for m in control["degree"]["moved"]}
    degree_nondegenerate = len(degree_sets) > 1
    p_global = (1 + sum(x >= observed_cut for x in control["global"]["cut"])) / (1 + len(control["global"]["cut"]))
    p_degree = (1 + sum(x >= observed_cut for x in control["degree"]["cut"])) / (1 + len(control["degree"]["cut"]))
    p_pooled = (1 + sum(x >= observed_cut for x in pooled)) / (1 + len(pooled))
    max_control = max(pooled)
    advantage = observed_cut - max_control
    jacc_global = max(jaccard(observed_moved, m) for m in control["global"]["moved"])
    jacc_degree = max(jaccard(observed_moved, m) for m in control["degree"]["moved"])
    reassigned = float(observed["reassigned_fraction"])
    gates = {
        "reassigned_in_window": 0.03 <= reassigned <= 0.10,
        "advantage_ge_0.02": advantage >= 0.02,
        "p_lt_0.05": p_pooled < 0.05,
        "degree_jaccard_le_0.80": jacc_degree <= 0.80,
        "degree_controls_nondegenerate": degree_nondegenerate,
    }
    passed = all(gates.values())
    result = {
        "schema": "genrec.issue1143.pairswap/1",
        "issue": 1143,
        "protocol_sha256": sha256(PROTOCOL),
        "inputs": {
            "base_sid": {"path": str(BASE_SID.relative_to(ROOT)), "sha256": sha256(BASE_SID)},
            "target": {"path": str(TARGET.relative_to(ROOT)), "sha256": sha256(TARGET)},
            "embeddings": {"path": str(EMB.relative_to(ROOT)), "sha256": sha256(EMB)},
            "train": {"path": str(TRAIN.relative_to(ROOT)), "sha256": sha256(TRAIN)},
            "graph": {"path": "/".join(PS.GRAPH_REL), "sha256": PS.GRAPH_SHA256},
            "checkpoint": {"path": str(Path(checkpoint).relative_to(ROOT)), "sha256": sha256(Path(checkpoint))},
        },
        "split": {
            "scheme": "first-half valid items by first train occurrence; ties by item id",
            "fit_items": int(fit.sum()), "eval_items": int(evaluate.sum()),
            "disjoint": bool(not np.any(fit & evaluate)), "sha256": split_sha,
        },
        "independent_cost_model": {
            "k": 256, "seed": 42, "n_init": 1, "max_iter": 300,
            "centers_sha256": hashlib.sha256(np.asarray(centers, dtype=np.float64).tobytes()).hexdigest(),
            "aligned_centers_sha256": hashlib.sha256(np.asarray(aligned, dtype=np.float64).tobytes()).hexdigest(),
            "phase_centers_sha256": hashlib.sha256(np.asarray(phase_centers, dtype=np.float64).tobytes()).hexdigest(),
            "alignment": alignment,
            "fit_nearest_agreement": nn_agreement,
            "phase1_encoder_frozen": True,
            "limitation": "the Phase 1 encoder itself was trained on all items",
        },
        "graph": {
            "edges": int(edges["n_edges"]), "nodes": int(valid.sum()),
            "scale": float(edges["scale"]), "rho_cut_degree": edges["rho_cut_degree"],
            "clip_fraction": float(edges["clip_fraction"]),
            "uniform_curvature": bool(edges["uniform_curvature"]),
        },
        "eta": float(eta),
        "eta_info": eta_info,
        "observed": {
            "cut_before": float(observed["cut_before"]),
            "cut_after": float(observed["cut_after"]),
            "cut_reduction": observed_cut,
            "reassigned_items": int(observed["reassigned_items"]),
            "reassigned_fraction": reassigned,
            "passes": int(observed["passes"]),
            "fallback": observed["fallback"],
        },
        "controls": {
            "seeds": list(SEEDS), "permutations_per_scheme_per_seed": PERMUTATIONS,
            "global": {
                "cut_mean": float(np.mean(control["global"]["cut"])),
                "cut_max": float(np.max(control["global"]["cut"])),
                "cut_p95": float(np.quantile(control["global"]["cut"], 0.95)),
                "original_mean": float(np.mean(control["global"]["original"])),
                "moved_mean": float(np.mean([len(x) for x in control["global"]["moved"]])),
                "jaccard_max": jacc_global,
                "p": p_global,
            },
            "degree": {
                "cut_mean": float(np.mean(control["degree"]["cut"])),
                "cut_max": float(np.max(control["degree"]["cut"])),
                "cut_p95": float(np.quantile(control["degree"]["cut"], 0.95)),
                "original_mean": float(np.mean(control["degree"]["original"])),
                "moved_mean": float(np.mean([len(x) for x in control["degree"]["moved"]])),
                "jaccard_max": jacc_degree,
                "p": p_degree,
                "distinct_moved_sets": len(degree_sets),
                "nondegenerate": bool(degree_nondegenerate),
            },
        },
        "p_pooled": p_pooled,
        "advantage": advantage,
        "gates": gates,
        "conclusion": "PASS_PAIRSWAP" if passed else "PREFIX_CHANNEL_CLOSED",
        "wall_seconds": time.time() - t0,
    }
    (OUT / "PAIRSWAP_PRIOR.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# Issue #1144 v59c aligned signed pair-swap pre-check", "",
        f"Protocol `{result['protocol_sha256']}`; no training.", "",
        f"- graph: {result['graph']['edges']} edges, {result['graph']['nodes']} nodes; `rho(c,degree)={result['graph']['rho_cut_degree']:.6f}`.",
        f"- split: fit {result['split']['fit_items']}, eval {result['split']['eval_items']}; eta `{eta:.6f}`.",
        f"- observed: cut {observed['cut_before']:.6f} -> {observed['cut_after']:.6f} ({observed_cut:.6f}); reassigned {observed['reassigned_items']} ({reassigned:.6f}).",
        f"- controls: global max `{np.max(control['global']['cut']):.6f}`, degree max `{np.max(control['degree']['cut']):.6f}`; advantage `{advantage:.6f}`.",
        f"- p pooled `{p_pooled:.6f}` (global `{p_global:.6f}`, degree `{p_degree:.6f}`); degree distinct moved sets `{len(degree_sets)}`.",
        f"- Jaccard moved: global `{jacc_global:.6f}`, degree `{jacc_degree:.6f}`.",
        "",
        '| gate | value | pass |', '|---|---:|---|',
    ]
    values = {"reassigned_in_window": f"{reassigned:.6f}",
              "advantage_ge_0.02": f"{advantage:.6f}",
              "p_lt_0.05": f"{p_pooled:.6f}",
              "degree_jaccard_le_0.80": f"{jacc_degree:.6f}",
              "degree_controls_nondegenerate": f"{len(degree_sets)} sets"}
    for name, ok in gates.items():
        lines.append(f"| {name} | {values.get(name, '')} | {'yes' if ok else 'no'} |")
    lines += ["", f"**{result['conclusion']}**"]
    (OUT / "PAIRSWAP_PRIOR.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: result[k] for k in ("split", "eta", "observed", "controls", "p_pooled", "advantage", "gates", "conclusion", "wall_seconds")}, indent=2))


if __name__ == "__main__":
    main()
