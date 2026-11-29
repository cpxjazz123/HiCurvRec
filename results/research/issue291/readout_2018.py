"""Issue #291 C1/C2/C3 on real data: code path, shapes, fallback, gradients, encoder update.

Read-only diagnostics on the real 2023 training batch (no training): the pair census, the weight
distribution of a real pair batch, the unit-weight identity against the control tree, the directed
response, the behaviour gradient routing and the one-step encoder movement.
Writes C1_readout.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
CTL = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"
WT = REPO / "stage2_RQ-VAE" / "TIGER_2018_kwt_rq"
OUT = Path(__file__).resolve().parent / "C1_readout_2018.json"
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _load(name: str, tree: Path):
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location(name, tree / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> dict:
    wt = _load("k291_wt_readout", WT)
    emb = wt.maybe_apply_pca(wt.load_embeddings(wt.EMBEDDING_FILE), wt.PCA_DIM, wt.SEED)
    frame = pd.read_parquet(wt.TRAIN_FILE)
    pairs = wt.TransitionPairs(frame).pairs.numpy()
    src, tgt = pairs[:, 0], pairs[:, 1]
    census = {
        "train_rows": int(len(frame)),
        "pairs": int(len(pairs)),
        "source_equals_target": int((src == tgt).sum()),
        "distinct_pairs": int(len(np.unique(pairs, axis=0))),
    }
    rng = np.random.default_rng(wt.SEED)
    pick = rng.choice(len(pairs), size=wt.PAIR_BATCH_SIZE_PER_RANK, replace=False)
    source_ids = torch.from_numpy(src[pick])
    target_ids = torch.from_numpy(tgt[pick])
    raw_weights = wt.pair_weights_for(source_ids, target_ids)
    fallback = torch.isnan(raw_weights)
    defined = raw_weights[~fallback]
    weights = {
        "batch": int(len(raw_weights)),
        "fallback_share": float(fallback.float().mean()),
        "defined_share": float((~fallback).float().mean()),
        "defined_mean": float(defined.mean()) if len(defined) else None,
        "defined_min": float(defined.min()) if len(defined) else None,
        "defined_max": float(defined.max()) if len(defined) else None,
    }

    config = wt._tokenizer_config()
    model = wt.RQVAE(config, in_dim=emb.shape[1]).to(device)
    if wt.XAVIER_INIT:
        wt.initialize_tiger_weights(model)
    raw = model
    all_emb = torch.from_numpy(emb)
    pair_batch = all_emb[torch.cat((source_ids, target_ids))].to(device)
    residuals = wt._residuals_with_trace(raw, pair_batch)
    residual_shape = list(residuals.shape)

    def loss_of(module, pair_weights):
        return module.behavior_contrastive_loss(residuals, source_ids.to(device),
                                                target_ids.to(device), pair_weights=pair_weights)

    # C2: unit weights versus the control tree on the same residuals
    ctl = _load("k291_ctl_readout", CTL)
    base = ctl.behavior_contrastive_loss(residuals, source_ids.to(device), target_ids.to(device))
    ones = torch.ones(len(source_ids), device=device)
    unit = loss_of(wt, ones)
    identity = {"control": float(base.detach()), "unit": float(unit.detach()),
                "abs_diff": abs(float(base.detach()) - float(unit.detach()))}

    # the candidate's real (raw) weights, and a directed swap of two defined pairs
    real = loss_of(wt, raw_weights.to(device))
    swap_ids = torch.nonzero(~fallback, as_tuple=False).flatten()[:2]
    swapped = raw_weights.clone()
    if len(swap_ids) == 2:
        a, b = int(swap_ids[0]), int(swap_ids[1])
        swapped[a], swapped[b] = raw_weights[b], raw_weights[a]
    swapped_loss = loss_of(wt, swapped.to(device)) if len(swap_ids) == 2 else None
    intervention = {
        "real_loss": float(real.detach()),
        "swapped_loss": float(swapped_loss.detach()) if swapped_loss is not None else None,
        "abs_diff": abs(float(real.detach()) - float(swapped_loss.detach())) if swapped_loss is not None else None,
    }

    # gradient routing: the behaviour loss reaches the encoder, not the codebooks
    model.zero_grad(set_to_none=True)
    routing_residuals = wt._residuals_with_trace(raw, pair_batch)
    routing_loss = wt.behavior_contrastive_loss(routing_residuals, source_ids.to(device),
                                                target_ids.to(device),
                                                pair_weights=raw_weights.to(device))
    routing_loss.backward()
    enc_grads = torch.cat([p.grad.reshape(-1) for p in raw.encoder.parameters() if p.grad is not None])
    codebook_norms = [None if layer.embed.weight.grad is None
                      else float(torch.linalg.vector_norm(layer.embed.weight.grad))
                      for layer in raw.rq.vq_layers]
    routing = {"encoder_grad_norm": float(torch.linalg.vector_norm(enc_grads)),
               "codebook_grad_norms": codebook_norms}

    # one-step movement with the behaviour weight at the end of training (0.2) versus recon-only
    optimizer = torch.optim.AdamW(model.parameters(), lr=wt.LR, weight_decay=wt.WEIGHT_DECAY)

    def step_move(behaviour: bool):
        model.zero_grad(set_to_none=True)
        model.train()
        batch = all_emb[torch.from_numpy(pairs[pick][:, 0])].to(device)
        reconstructed, quant_loss, _, _ = model(batch)
        loss, _ = raw.compute_loss(batch, reconstructed, quant_loss)
        if behaviour:
            move_residuals = wt._residuals_with_trace(raw, pair_batch)
            loss = loss + 0.2 * wt.behavior_contrastive_loss(
                move_residuals, source_ids.to(device), target_ids.to(device),
                pair_weights=raw_weights.to(device))
        loss.backward()
        before = torch.cat([p.detach().reshape(-1) for p in raw.encoder.parameters()])
        optimizer.step()
        after = torch.cat([p.detach().reshape(-1) for p in raw.encoder.parameters()])
        return float(torch.linalg.vector_norm(after - before))

    msd = {"encoder_move_recon_only": step_move(False), "encoder_move_with_behaviour": step_move(True)}

    readout = {
        "schema": "genrec.issue291.c1_readout/1",
        "candidate_tree": str(WT), "control_tree": str(CTL),
        "config": {"EPOCHS": wt.EPOCHS, "BATCH_SIZE_PER_RANK": wt.BATCH_SIZE_PER_RANK,
                   "PAIR_BATCH_SIZE_PER_RANK": wt.PAIR_BATCH_SIZE_PER_RANK,
                   "POSITIVE_CURVATURE_RATIO": wt.POSITIVE_CURVATURE_RATIO,
                   "WARMUP_EPOCHS": wt.WARMUP_EPOCHS, "LR": wt.LR, "SEED": wt.SEED,
                   "GEOMETRY_OFF": __import__("model.r48k_geometry", fromlist=["x"]).GEOMETRY_OFF,
                   "CURVATURE_WEIGHTS": str(wt.CURVATURE_WEIGHTS)},
        "census": census, "weights": weights, "residual_shape": residual_shape,
        "identity": identity, "intervention": intervention, "routing": routing, "movement": msd,
        "device": str(device),
    }
    OUT.write_text(json.dumps(readout, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: readout[k] for k in ("identity", "intervention", "routing", "movement")}, indent=1))
    return readout


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
