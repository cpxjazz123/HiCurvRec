"""Issue #291 C4/C5/C6: post-training checkpoint audit.

Reloads the *saved* candidate checkpoint, re-runs the unit-weight identity and the directed-swap
response on the reloaded weights, recomputes the weight distribution and coverage over the full
native positive set, and records the checkpoint/SID identities.
Writes C4_C6_audit.json.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
WT = REPO / "stage2_RQ-VAE" / "TIGER_2018_kwt_rq"
CTL = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"
OUT = Path(__file__).resolve().parent / "C4_C6_audit_2018.json"
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(name: str, tree: Path):
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location(name, tree / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    candidate_sid = Path(sys.argv[1])
    checkpoint = Path(sys.argv[2])
    wt = load_module("k291_wt_audit", WT)
    ctl = load_module("k291_ctl_audit", CTL)
    table = np.load(wt.CURVATURE_WEIGHTS)
    weight = table["weight"]
    defined = ~np.isnan(weight)
    weights = {
        "pairs": int(len(weight)), "defined": int(defined.sum()),
        "coverage": float(defined.mean()),
        "quantiles": {str(q): float(np.nanquantile(weight, q)) for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)},
        "npz_sha256": sha(wt.CURVATURE_WEIGHTS),
    }

    emb = wt.maybe_apply_pca(wt.load_embeddings(wt.EMBEDDING_FILE), wt.PCA_DIM, wt.SEED)
    frame = pd.read_parquet(wt.TRAIN_FILE)
    pairs = wt.TransitionPairs(frame).pairs.numpy()
    rng = np.random.default_rng(wt.SEED)
    pick = rng.choice(len(pairs), size=wt.PAIR_BATCH_SIZE_PER_RANK, replace=False)
    source_ids = torch.from_numpy(pairs[pick, 0]).to(device)
    target_ids = torch.from_numpy(pairs[pick, 1]).to(device)
    raw_weights = wt.pair_weights_for(source_ids.cpu(), target_ids.cpu()).to(device)
    fallback = torch.isnan(raw_weights)
    batch_stats = {
        "fallback_share": float(fallback.float().mean()),
        "defined_mean": float(raw_weights[~fallback].mean()) if bool((~fallback).any()) else None,
        "defined_min": float(raw_weights[~fallback].min()) if bool((~fallback).any()) else None,
        "defined_max": float(raw_weights[~fallback].max()) if bool((~fallback).any()) else None,
    }

    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model = wt.RQVAE(wt._tokenizer_config(), in_dim=emb.shape[1]).to(device)
    missing = model.load_state_dict(state)
    model.eval()
    raw = model
    all_emb = torch.from_numpy(emb)
    pair_batch = all_emb[torch.cat((source_ids.cpu(), target_ids.cpu()))].to(device)

    def loss(module, weights_tensor):
        residuals = wt._residuals_with_trace(raw, pair_batch)
        return module.behavior_contrastive_loss(residuals, source_ids, target_ids,
                                                pair_weights=weights_tensor)

    ones = torch.ones(len(source_ids), device=device)
    base = ctl.behavior_contrastive_loss(
        wt._residuals_with_trace(raw, pair_batch), source_ids, target_ids)
    unit = loss(wt, ones)
    real = loss(wt, raw_weights)
    swap_ids = torch.nonzero(~fallback, as_tuple=False).flatten()[:2]
    swapped = raw_weights.clone()
    if len(swap_ids) == 2:
        a, b = int(swap_ids[0]), int(swap_ids[1])
        swapped[a], swapped[b] = raw_weights[b], raw_weights[a]
    swapped_loss = loss(wt, swapped) if len(swap_ids) == 2 else None
    audit = {
        "schema": "genrec.issue291.c4c6/1",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint),
        "sid": str(candidate_sid), "sid_sha256": sha(candidate_sid),
        "load_state_dict": {"missing_keys": list(missing.missing_keys),
                            "unexpected_keys": list(missing.unexpected_keys)},
        "weights": weights, "batch": batch_stats,
        "identity": {"control": float(base.detach()), "unit": float(unit.detach()),
                     "abs_diff": abs(float(base.detach()) - float(unit.detach()))},
        "intervention": {"real": float(real.detach()),
                         "swapped": float(swapped_loss.detach()) if swapped_loss is not None else None,
                         "abs_diff": abs(float(real.detach()) - float(swapped_loss.detach()))
                         if swapped_loss is not None else None},
        "device": str(device),
    }
    OUT.write_text(json.dumps(audit, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: audit[k] for k in ("checkpoint_sha256", "sid_sha256", "identity",
                                            "intervention")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
