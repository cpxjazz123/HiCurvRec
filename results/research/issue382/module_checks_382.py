"""Issue #382 real-data module checks for the two heads."""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np, pandas as pd, torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_graphcoord2_rq"
sys.path.insert(0, str(TREE))
import graphcoord as G  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402

OUT = Path(__file__).resolve().parent / "MODULE_CHECKS.json"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def nz(t):
    if t is None:
        return False, 0.0
    return bool(torch.isfinite(t).all()), float(t.abs().sum())


def main():
    T.set_seed(T.SEED)
    emb = T.load_embeddings(T.EMBEDDING_FILE)
    ids = np.unique(pd.read_parquet(T.TRAIN_FILE)["target"].to_numpy(dtype=np.int64))
    all_emb = torch.from_numpy(emb)
    model = RQVAE(T._tokenizer_config(), in_dim=emb.shape[1]).to(DEVICE)
    T.initialize_tiger_weights(model)
    with torch.no_grad():
        model.init_codebook(all_emb[torch.from_numpy(ids)].to(DEVICE))
    target = G.GraphTarget()
    coords, valid = target.tensors(DEVICE)
    final_head = G.build_readout(T.CODEBOOK_DIM, T.GRAPH_COORD_DIM).to(DEVICE)
    inter_head = G.build_readout(T.CODEBOOK_DIM, T.INTER_COORD_DIM).to(DEVICE)
    batch_ids = torch.from_numpy(ids[: T.BATCH_SIZE_PER_RANK]).to(DEVICE)
    batch = all_emb[batch_ids.cpu()].to(DEVICE)
    _, _, _, tokens, quantized = model(batch, return_quantized=True)
    z = model.encoder(batch)
    q1 = model.rq.vq_layers[0].embed_code(tokens[:, 0])
    q2 = model.rq.vq_layers[1].embed_code(tokens[:, 1])
    intermediate = z + (q1 + q2 - z).detach()
    sum_gap = float((intermediate - (q1 + q2)).abs().max())
    f_loss = G.graph_coordinate_loss(final_head, quantized, coords[batch_ids], valid[batch_ids])
    i_loss = G.graph_coordinate_loss(inter_head, intermediate, coords[batch_ids, : T.INTER_COORD_DIM], valid[batch_ids])
    (f_loss + i_loss).backward()
    f_ok, f_sum = nz(final_head.weight.grad)
    i_ok, i_sum = nz(inter_head.weight.grad)
    e_ok, e_sum = nz(next(model.encoder.parameters()).grad)
    # Target-swap isolation.
    swapped = coords[batch_ids, : T.INTER_COORD_DIM].clone(); swapped[0] += 1.0
    f_before = G.graph_coordinate_loss(final_head, quantized, coords[batch_ids], valid[batch_ids])
    i_after = G.graph_coordinate_loss(inter_head, intermediate, swapped, valid[batch_ids])
    f_after = G.graph_coordinate_loss(final_head, quantized, coords[batch_ids], valid[batch_ids])
    swap_isolated = bool(torch.equal(f_before, f_after)) and not torch.equal(i_loss, i_after)
    # Isolated rows.
    model.zero_grad(set_to_none=True); final_head.zero_grad(set_to_none=True); inter_head.zero_grad(set_to_none=True)
    iso = torch.from_numpy(np.where(~target.valid)[0].astype(np.int64)).to(DEVICE)
    _, _, _, _, iso_q = model(all_emb[iso.cpu()].to(DEVICE), return_quantized=True)
    iso_z = model.encoder(all_emb[iso.cpu()].to(DEVICE))
    iso_loss = G.graph_coordinate_loss(final_head, iso_q, coords[iso], valid[iso])
    iso_loss.backward()
    iso_ok, iso_sum = nz(next(model.encoder.parameters()).grad)
    model.eval()
    with torch.no_grad():
        all_tokens = model.get_indices(all_emb.to(DEVICE), infer_use_sk=False).cpu().numpy()
    occ = T.level_occupancy(all_tokens)
    payload = {
        "issue": 382, "target_digest": target.digest, "coverage": target.coverage,
        "intermediate_equals_code_sum_max_gap": sum_gap,
        "final_head_grad": {"ok": f_ok, "abs_sum": f_sum},
        "inter_head_grad": {"ok": i_ok, "abs_sum": i_sum},
        "encoder_grad": {"ok": e_ok, "abs_sum": e_sum},
        "intermediate_swap_isolated": swap_isolated,
        "isolated_encoder_zero": {"ok": iso_ok, "abs_sum": iso_sum},
        "occupancy": occ,
        "checks": {
            "intermediate_sum": "PASS" if sum_gap < 1e-6 else "FAIL",
            "final_head_grad": "PASS" if f_ok and f_sum > 0 else "FAIL",
            "inter_head_grad": "PASS" if i_ok and i_sum > 0 else "FAIL",
            "encoder_grad": "PASS" if e_ok and e_sum > 0 else "FAIL",
            "swap_isolated": "PASS" if swap_isolated else "FAIL",
            "isolated_zero": "PASS" if iso_ok and iso_sum == 0 else "FAIL",
        },
    }
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(json.dumps(payload["checks"], indent=1))
    if any(v != "PASS" for v in payload["checks"].values()):
        raise SystemExit("module checks failed")


if __name__ == "__main__":
    main()
