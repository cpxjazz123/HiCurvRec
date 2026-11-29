"""Issue #294: pre-training calibration, frozen from the training distribution only.

Loads the frozen `TIGER_2018_beh_rq` checkpoint and one real 2,048-pair batch:
* the L1 soft-assignment temperature T = the median over rows of the nearest-code squared distance;
* the tolerance range [b_lo, b_hi] = the 25th/75th percentiles of the pair JS divergence at T
  (computed on the pairs with a defined curvature percentile);
* the auxiliary coefficient lambda from the per-parameterised gradient budget: the encoder gradient
  of the auxiliary term is set to 2 % of the encoder gradient of (reconstruction + behaviour).
Also builds the per-pair percentile table for the three signals:
`p_curv` (the #291 conditional BFS percentile), `p_cooc` (the within-cell percentile of the pair's
co-occurrence multiplicity in the training stream), `p_shuffled` (the within-cell permutation of
`p_curv`, seed 42).

Writes `CALIBRATION_294.json` and `aux_percentiles.npz`.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result"
N_ITEMS = 9922
SEED = 42
BATCH = 2048
GAP_BUDGET = 0.02
WEIGHTS = REPO / "results/research/issue291/weights_2018.npz"


def _load_tree():
    sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r294_train", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r294_train"] = module
    spec.loader.exec_module(module)
    return module


def _percentile_tables():
    table = np.load(WEIGHTS)
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    weights = table["weight"][order]
    cell = table["cell"][order]
    p_curv = 2.0 * (weights - 0.75)
    rng = np.random.default_rng(SEED)
    p_shuffled = p_curv.copy()
    for cell_id in np.unique(cell, axis=0):
        members = np.flatnonzero(np.all(cell == cell_id, axis=1))
        if len(members) > 1:
            p_shuffled[members] = p_curv[members][rng.permutation(len(members))]
    return keys, cell, p_curv, p_shuffled


def main() -> int:
    module = _load_tree()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE), module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    frame = pd.read_parquet(module.TRAIN_FILE)
    pair_dataset, _ = module.curvature_guided_pairs(frame, 0.0,
                                                    cache_dir=REPO / "results/research/issue290/selection_cache")
    pairs = pair_dataset.numpy() if hasattr(pair_dataset, "numpy") else pair_dataset.pairs.numpy()
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(pairs), size=BATCH, replace=False)
    source_ids = torch.from_numpy(pairs[pick, 0])
    target_ids = torch.from_numpy(pairs[pick, 1])

    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    state = torch.load(RUN / "rqvae_best.pth", map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    raw = model
    pair_batch = all_emb[torch.cat((source_ids, target_ids))].to(device)

    # the L1 quantizer input for the pair endpoints (with the encoder graph intact)
    residuals = module._residuals_with_trace(raw, pair_batch)
    z = residuals[0]
    code = raw.rq.vq_layers[0].get_code_embs()

    def squared(dist_mat):
        return dist_mat.pow(2).sum(1, keepdim=True) - 2 * dist_mat @ code.t() + code.pow(2).sum(1, keepdim=True).t()

    d_s = squared(z[:BATCH])
    d_t = squared(z[BATCH:])
    nearest = torch.minimum(d_s.min(dim=1).values, d_t.min(dim=1).values)
    temperature = float(nearest.median())
    s = F.softmax(-d_s / temperature, dim=1)
    t = F.softmax(-d_t / temperature, dim=1)
    m = 0.5 * (s + t)
    js = 0.5 * ((s * (s.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(1)
                + (t * (t.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(1))

    keys, cell, p_curv, p_shuffled = _percentile_tables()
    lo = torch.minimum(source_ids, target_ids).numpy()
    hi = torch.maximum(source_ids, target_ids).numpy()
    key = lo * N_ITEMS + hi
    pos = np.searchsorted(keys, key)
    inside = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == key)
    p_values = np.full(len(key), np.nan)
    p_values[inside] = p_curv[pos[inside]]
    defined = torch.from_numpy(np.isfinite(p_values))
    js_np = js.detach().cpu().numpy()
    bound_values = js_np[defined.numpy()]
    b_lo = float(np.quantile(bound_values, 0.25))
    b_hi = float(np.quantile(bound_values, 0.75))

    # the gradient budget: the encoder gradient of the aux term vs of (recon + behaviour)
    def encoder_grad(loss):
        raw.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        grads = [p.grad.detach().reshape(-1) for p in raw.encoder.parameters() if p.grad is not None]
        return torch.cat(grads)

    bound = torch.full((BATCH,), b_hi, device=device, dtype=js.dtype)
    p_t = torch.where(defined.to(device), torch.from_numpy(np.nan_to_num(p_values, nan=0.0)).to(device).to(js.dtype),
                      torch.zeros(1, device=device, dtype=js.dtype))
    bound = b_hi - (b_hi - b_lo) * p_t
    excess = torch.relu(js - bound)[defined.to(device)]
    aux_loss = excess.mean()
    reconstruction, quant_loss, _, _ = model(pair_batch)
    main_loss, _ = raw.compute_loss(pair_batch, reconstruction, quant_loss)
    behavior = module.behavior_contrastive_loss(residuals, source_ids.to(device), target_ids.to(device))
    g_main = torch.linalg.vector_norm(encoder_grad(main_loss + 0.2 * behavior))
    g_aux = torch.linalg.vector_norm(encoder_grad(aux_loss))
    lam = float(GAP_BUDGET * g_main / g_aux) if float(g_aux) > 0 else 0.0

    # the co-occurrence multiplicity percentile within the same cells
    counter = {}
    for a, b in pairs:
        pair_key = int(min(a, b)) * N_ITEMS + int(max(a, b))
        counter[pair_key] = counter.get(pair_key, 0) + 1
    mult = np.array([counter.get(int(k), 0) for k in keys], dtype=np.float64)
    p_cooc = np.full(len(keys), np.nan)
    for cell_id in np.unique(cell, axis=0):
        members = np.flatnonzero(np.all(cell == cell_id, axis=1))
        values = mult[members]
        if len(values) > 1:
            order = np.argsort(values, kind="stable")
            ranks = np.empty(len(values))
            ranks[order] = np.arange(len(values))
            p_cooc[members] = ranks / (len(values) - 1)
        else:
            p_cooc[members] = 0.5

    np.savez_compressed(OUT / "aux_percentiles.npz", key=keys.astype(np.int64),
                        cell=cell.astype(np.int64), p_curv=p_curv.astype(np.float64),
                        p_cooc=p_cooc.astype(np.float64), p_shuffled=p_shuffled.astype(np.float64),
                        multiplicity=mult.astype(np.float64))
    stats = {
        "schema": "genrec.issue294.calibration/1",
        "checkpoint_sha256": __import__("hashlib").sha256((RUN / "rqvae_best.pth").read_bytes()).hexdigest(),
        "batch": BATCH, "seed": SEED,
        "temperature": temperature,
        "bound_lo": b_lo, "bound_hi": b_hi,
        "lambda": lam, "gradient_budget": GAP_BUDGET,
        "encoder_grad_main": float(g_main), "encoder_grad_aux": float(g_aux),
        "coverage": float(defined.float().mean()),
        "js_quantiles": {str(q): float(np.quantile(bound_values, q)) for q in (0.0, 0.25, 0.5, 0.75, 1.0)},
    }
    (OUT / "CALIBRATION_294.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
