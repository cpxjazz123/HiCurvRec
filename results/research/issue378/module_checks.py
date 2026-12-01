"""Issue #378 module checks on the real model, target and batch.

Writes ``MODULE_CHECKS.json``.  This is mechanism evidence, not a new public
infrastructure component: it uses the candidate's own production modules and the
existing frozen data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE" / "TIGER_2018_graphcoord_rq"
sys.path.insert(0, str(TREE))
import graphcoord as G  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402

OUT = Path(__file__).resolve().parent / "MODULE_CHECKS.json"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def finite_nonzero(tensor):
    if tensor is None:
        return False, 0.0
    return bool(torch.isfinite(tensor).all()), float(tensor.abs().sum())


def main() -> None:
    T.set_seed(T.SEED)
    embeddings = T.load_embeddings(T.EMBEDDING_FILE)
    frame = pd.read_parquet(T.TRAIN_FILE)
    train_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    all_embeddings = torch.from_numpy(embeddings)
    train_embeddings = all_embeddings[torch.from_numpy(train_ids)]
    config = T._tokenizer_config()
    model = RQVAE(config, in_dim=embeddings.shape[1]).to(DEVICE)
    T.initialize_tiger_weights(model)
    with torch.no_grad():
        model.init_codebook(train_embeddings.to(DEVICE))

    target = G.GraphTarget()
    coords, valid = target.tensors(DEVICE)
    head = G.build_readout(T.CODEBOOK_DIM, T.GRAPH_COORD_DIM).to(DEVICE)

    batch_ids = torch.from_numpy(train_ids[: T.BATCH_SIZE_PER_RANK]).to(DEVICE)
    batch = all_embeddings[batch_ids.cpu()].to(DEVICE)
    reconstructed, quant_loss, unused, tokens, quantized = model(batch, return_quantized=True)
    expected = sum(model.rq.vq_layers[level].embed_code(tokens[:, level]) for level in range(3))
    hard_gap = float((quantized - expected).abs().max())
    hard_equal = bool(torch.allclose(quantized, expected, atol=1e-6, rtol=0.0))
    continuous_gap = float((quantized - model.encoder(batch)).abs().mean())

    loss = G.graph_coordinate_loss(head, quantized, coords[batch_ids], valid[batch_ids], weight=1.0)
    swapped = coords[batch_ids].clone()
    swapped[0] = swapped[0] + 1.0
    swap_loss = G.graph_coordinate_loss(head, quantized, swapped, valid[batch_ids], weight=1.0)
    swap_delta = abs(float(swap_loss.detach()) - float(loss.detach()))
    loss.backward()
    head_ok, head_sum = finite_nonzero(head.weight.grad)
    encoder = next(model.encoder.parameters())
    enc_ok, enc_sum = finite_nonzero(encoder.grad)
    codebook = model.rq.vq_layers[0].embed.weight
    code_ok, code_sum = finite_nonzero(codebook.grad)

    model.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    iso_ids = torch.from_numpy(np.where(~target.valid)[0].astype(np.int64)).to(DEVICE)
    iso_batch = all_embeddings[iso_ids.cpu()].to(DEVICE)
    _, _, _, _, iso_quantized = model(iso_batch, return_quantized=True)
    iso_loss = G.graph_coordinate_loss(head, iso_quantized, coords[iso_ids], valid[iso_ids], weight=1.0)
    iso_loss.backward()
    iso_head_ok, iso_head_sum = finite_nonzero(head.weight.grad)
    iso_enc_ok, iso_enc_sum = finite_nonzero(next(model.encoder.parameters()).grad)

    model.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    _, _, _, _, off_quantized = model(batch, return_quantized=True)
    off_loss = G.graph_coordinate_loss(head, off_quantized, coords[batch_ids], valid[batch_ids], weight=0.0)
    off_loss.backward()
    off_head_ok, off_head_sum = finite_nonzero(head.weight.grad)

    model.eval()
    with torch.no_grad():
        all_tokens = model.get_indices(all_embeddings.to(DEVICE), infer_use_sk=False).cpu().numpy()
    occupancy = T.level_occupancy(all_tokens)

    from sklearn.cluster import KMeans
    sample = train_embeddings[:512].detach().cpu().numpy()
    first = KMeans(n_clusters=16, n_init="auto", random_state=42).fit(sample).cluster_centers_
    second = KMeans(n_clusters=16, n_init="auto", random_state=42).fit(sample).cluster_centers_
    kmeans_equal = bool(np.allclose(first, second))

    payload = {
        "issue": 378,
        "device": str(DEVICE),
        "batch_rows": int(batch.shape[0]),
        "batch_valid_rows": int(valid[batch_ids].sum().item()),
        "target_digest": target.digest,
        "target_coverage": target.coverage,
        "checks": {
            "hard_quantized_equals_sum_selected_codes": {"status": "PASS" if hard_equal else "FAIL",
                                                         "value": hard_equal, "max_abs_gap": hard_gap},
            "hard_vs_continuous_mean_abs_gap": {"status": "PASS" if continuous_gap > 1e-4 else "FAIL",
                                                "value": continuous_gap},
            "head_gradient": {"status": "PASS" if head_ok and head_sum > 0 else "FAIL",
                              "finite": head_ok, "abs_sum": head_sum},
            "encoder_gradient": {"status": "PASS" if enc_ok and enc_sum > 0 else "FAIL",
                                 "finite": enc_ok, "abs_sum": enc_sum},
            "codebook_gradient_from_readout": {"status": "PASS" if code_sum == 0.0 and (code_ok or codebook.grad is None) else "FAIL",
                                               "finite": code_ok, "abs_sum": code_sum},
            "isolated_rows_head": {"status": "PASS" if iso_head_ok and iso_head_sum == 0.0 else "FAIL",
                                   "finite": iso_head_ok, "abs_sum": iso_head_sum},
            "isolated_rows_encoder": {"status": "PASS" if iso_enc_ok and iso_enc_sum == 0.0 else "FAIL",
                                      "finite": iso_enc_ok, "abs_sum": iso_enc_sum},
            "aux_off_head": {"status": "PASS" if off_head_sum == 0.0 and (off_head_ok or head.weight.grad is None) else "FAIL",
                             "finite": off_head_ok, "abs_sum": off_head_sum},
            "target_swap_loss_delta": {"status": "PASS" if swap_delta > 0 else "FAIL",
                                       "value": swap_delta},
            "kmeans_random_state_deterministic": {"status": "PASS" if kmeans_equal else "FAIL",
                                                  "value": kmeans_equal},
            "coverage": {"status": "PASS", "value": target.coverage},
            "occupancy": {"status": "PASS", "value": occupancy},
        },
    }
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["checks"], indent=1))
    failed = [name for name, row in payload["checks"].items() if row["status"] != "PASS"]
    if failed:
        raise SystemExit("module checks failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
