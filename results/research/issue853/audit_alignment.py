"""Issue #853 (offline, no training): RQ-VAE alignment-side L1 audit.

For one frozen v23 motif checkpoint, measures on the frozen target:

  * graph Huber loss over every valid item (must match graphcoord_head.json)
  * target variance explained by each cumulative prefix q1, q1+q2, q1+q2+q3
    (closed-form linear readout per prefix -> R^2, the expressivity ceiling)
  * head weight norm per level slice (how much the trained readout uses each level)
  * gradient norms of the frozen reconstruction+quant loss vs the graph loss,
    per parameter group (encoder / each codebook / decoder / head), and their cosine
  * per-level code usage and occupancy

Usage: python3.9 results/research/issue853/audit_alignment.py <motif>
Writes results/research/issue853/audit_<motif>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
MOTIF = sys.argv[1] if len(sys.argv) > 1 else ""
TREES = {
    "wedge": ("TIGER_2018_graphwedge_geokernel_v22_rq", "stage2_78c61f22fc7b4f4cb5f905fdc5f305d6"),
    "m4": ("TIGER_2018_graphm4_geokernel_v20_rq", "stage2_0ea980d6231c447cbe76278d82c7367e"),
    "m3": ("TIGER_2018_graphm3_geokernel_v23_rq", "stage2_1b0ea505654247c9a775cc3b706c3112"),
    "recip": ("TIGER_2018_graphrecip_geokernel_v23_rq", "stage2_2a9c8e97e6b0424a886855bc812e6728"),
    "ffl": ("TIGER_2018_graphffl_geokernel_v23_rq", "stage2_bd6f081ec34c49bb968de9fcb4b30b71"),
}
if MOTIF not in TREES:
    raise SystemExit(f"unknown motif {MOTIF!r}")
TREE_NAME, RUN_ID = TREES[MOTIF]
TREE = REPO / "stage2_RQ-VAE" / TREE_NAME
RESULT = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / TREE_NAME / "result"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402


def grad_norm(loss, params, retain=False):
    grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    vecs = [g.reshape(-1) for g in grads if g is not None]
    if not vecs:
        return 0.0, torch.zeros(0)
    flat = torch.cat(vecs)
    return float(flat.norm()), flat


def r2_from_prefix(x, y):
    """Closed-form least-squares R^2 of target y (n,d) from prefix x (n,k)."""
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    x1 = torch.cat([x, torch.ones(x.shape[0], 1, dtype=torch.float64)], dim=1)
    beta, *_ = torch.linalg.lstsq(x1, y)
    resid = y - x1 @ beta
    ss_res = float((resid * resid).sum())
    ss_tot = float(((y - y.mean(dim=0)) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-30)


def main() -> None:
    torch.manual_seed(0)
    embeddings = T.maybe_apply_pca(T.load_embeddings(T.EMBEDDING_FILE), T.PCA_DIM, T.SEED)
    train_frame = T.pd.read_parquet(T.TRAIN_FILE)
    train_ids = np.unique(train_frame["target"].to_numpy(dtype=np.int64))
    all_emb = torch.from_numpy(embeddings)
    target = np.load(REPO.joinpath(*T.GK.TARGET_REL), allow_pickle=False)
    coords = torch.as_tensor(np.asarray(target["coords"], dtype=np.float32))
    valid = torch.as_tensor(np.asarray(target["valid"], dtype=bool))

    ckpt = torch.load(RESULT / "rqvae_best.pth", map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    config = T._tokenizer_config()
    model = T.RQVAE(config, in_dim=embeddings.shape[1])
    model.load_state_dict(state)
    model.eval()
    head = T.build_readout(T.CODEBOOK_DIM, T.GRAPH_COORD_DIM)
    head_state = torch.load(RESULT / "graphcoord_head.pth", map_location="cpu")
    head.load_state_dict(head_state.get("state_dict", head_state))
    head.eval()

    # Full-coverage audit loss, matching the trainer's graph_coordinate_loss.
    with torch.no_grad():
        _, _, _, tokens = model(all_emb)
        q_levels = []
        q = torch.zeros(all_emb.shape[0], T.CODEBOOK_DIM)
        for level in range(T.CODEBOOK_NUM):
            emb = model.rq.vq_layers[level].embed.weight.detach()
            qk = emb[tokens[:, level]]
            q_levels.append(qk)
            q = q + qk
        pred = head(q)
        diff = (pred[valid] - coords[valid]).abs()
        huber = torch.where(diff <= T.GRAPH_HUBER_DELTA, 0.5 * diff * diff,
                            diff - 0.5 * T.GRAPH_HUBER_DELTA)
        audit_loss = float(huber.mean())

        prefixes = []
        acc = torch.zeros_like(q)
        prefix_r2 = {}
        for level in range(T.CODEBOOK_NUM):
            acc = acc + q_levels[level]
            prefixes.append(acc.clone())
            prefix_r2[f"prefix_L{level+1}"] = r2_from_prefix(acc, coords)
        full_r2 = r2_from_prefix(q, coords)
        level_r2 = {f"level_{k+1}": r2_from_prefix(q_levels[k], coords) for k in range(T.CODEBOOK_NUM)}
        occupancy = [int(torch.unique(tokens[:, k]).numel()) for k in range(T.CODEBOOK_NUM)]
        head_norm = float(head.weight.norm())
        head_input_dim = int(head.in_features)

    # Gradient split on a deterministic sample of valid training items.
    rng = np.random.default_rng(T.SEED)
    valid_ids = train_ids[valid[train_ids].numpy()]
    sample = np.sort(rng.choice(valid_ids, size=min(2048, valid_ids.size), replace=False))
    idx = torch.from_numpy(sample.astype(np.int64))
    x = all_emb[idx]
    tgt = coords[idx]
    vmask = valid[idx]

    model.train(False)
    reconstructed, quant_loss, _, tokens_b, quantized = model(x, return_quantized=True)
    rec = torch.nn.functional.mse_loss(reconstructed, x)
    loss_rec = rec + quant_loss
    aux = T.graph_coordinate_loss(head, quantized, tgt, vmask, weight=1.0, delta=T.GRAPH_HUBER_DELTA)

    groups = {
        "encoder": list(model.encoder.parameters()),
        "codebook_L1": list(model.rq.vq_layers[0].parameters()),
        "codebook_L2": list(model.rq.vq_layers[1].parameters()),
        "codebook_L3": list(model.rq.vq_layers[2].parameters()),
        "decoder": list(model.decoder.parameters()),
        "head": list(head.parameters()),
    }
    rec_norms = {}
    aux_norms = {}
    rec_flat = {}
    aux_flat = {}
    for name, params in groups.items():
        model.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        n_rec, f_rec = grad_norm(loss_rec, params, retain=True)
        rec_norms[name] = n_rec
        rec_flat[name] = f_rec
        n_aux, f_aux = grad_norm(aux, params, retain=True)
        aux_norms[name] = n_aux
        aux_flat[name] = f_aux

    enc_cos = float(torch.dot(rec_flat["encoder"], aux_flat["encoder"]) /
                    (rec_flat["encoder"].norm() * aux_flat["encoder"].norm() + 1e-30))

    # Prefix-resolved counterfactual: the same head applied to each cumulative prefix.
    # Measures what the equal-prefix alignment would put on the L1 gradient.
    prefix_losses = {}
    prefix_grads = {}
    acc_q = torch.zeros(x.shape[0], T.CODEBOOK_DIM)
    for level in range(T.CODEBOOK_NUM):
        acc_q = acc_q + model.rq.vq_layers[level].embed.weight[tokens_b[:, level]]
        prefix_losses[f"L{level+1}"] = T.graph_coordinate_loss(
            head, acc_q, tgt, vmask, weight=1.0, delta=T.GRAPH_HUBER_DELTA
        )
    for level in range(T.CODEBOOK_NUM):
        n, _ = grad_norm(prefix_losses[f"L{level+1}"], groups["encoder"], retain=True)
        prefix_grads[f"encoder_from_prefix_L{level+1}"] = n

    out = {
        "schema": "genrec.issue853.alignment_audit/1",
        "motif": MOTIF,
        "tree": TREE_NAME,
        "run_id": RUN_ID,
        "head": {
            "input_dim": head_input_dim,
            "consumes": "cumulative quantized vector (32), not level slices",
            "total_norm": head_norm,
        },
        "ste_fact": {
            "model_forward": "x_q = x + (x_q - x).detach()",
            "graph_grad_to_codebooks": "exactly zero (measured below)",
            "graph_grad_path": "STE -> encoder residual input only",
            "prefix_loss_encoder_path": "post-hoc codebook lookup has no STE to the encoder",
        },
        "audit_loss_all_valid": audit_loss,
        "prefix_r2": prefix_r2,
        "full_r2": full_r2,
        "level_r2": level_r2,
        "occupancy": occupancy,
        "sample_size": int(len(sample)),
        "losses": {"recon": float(rec), "quant": float(quant_loss), "graph": float(aux)},
        "grad_norms_rec": rec_norms,
        "grad_norms_graph": aux_norms,
        "graph_to_rec_ratio_encoder": aux_norms["encoder"] / max(rec_norms["encoder"], 1e-30),
        "cosine_encoder_rec_graph": enc_cos,
        "prefix_graph_losses": {k: float(v) for k, v in prefix_losses.items()},
        "prefix_encoder_grad": prefix_grads,
    }
    path = REPO / "results/research/issue853" / f"audit_{MOTIF}.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
