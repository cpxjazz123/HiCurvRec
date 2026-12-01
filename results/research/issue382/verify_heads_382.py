"""Freshly verify both issue #382 heads from a finished Stage2 result."""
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


def main():
    result = Path(sys.argv[1] if len(sys.argv) > 1 else sys.exit("result dir required"))
    meta = json.loads((result / "graphcoord_heads.json").read_text())
    for key in ("final", "intermediate"):
        if meta[key]["sha256"] != T._sha256_file(result / Path(meta[key]["path"]).name):
            raise SystemExit(key + " head hash mismatch")
    target = G.GraphTarget(meta["target_path"])
    if target.digest != meta["target_digest"] or T._sha256_file(target.path) != meta["target_sha256"]:
        raise SystemExit("target binding mismatch")
    payload = torch.load(result / "rqvae_best.pth", map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    if T._state_dict_sha256(state) != meta["rqvae_state_dict_sha256"]:
        raise SystemExit("checkpoint state hash mismatch")
    emb = T.load_embeddings(T.EMBEDDING_FILE)
    ids = np.unique(pd.read_parquet(T.TRAIN_FILE)["target"].to_numpy(dtype=np.int64))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(T._tokenizer_config(), in_dim=emb.shape[1]).to(device)
    model.load_state_dict(state); model.eval()
    heads = {}
    for key, out_dim in (("final", T.GRAPH_COORD_DIM), ("intermediate", T.INTER_COORD_DIM)):
        heads[key] = G.build_readout(T.CODEBOOK_DIM, out_dim).to(device)
        heads[key].load_state_dict(torch.load(result / Path(meta[key]["path"]).name,
                                              map_location="cpu", weights_only=False)["state_dict"])
        heads[key].eval()
    all_emb = torch.from_numpy(emb); ids_t = torch.from_numpy(ids.astype(np.int64)).to(device)
    coords, valid = target.tensors(device)
    batch = all_emb[ids_t.cpu()].to(device)
    with torch.no_grad():
        _, _, _, tokens, quantized = model(batch, return_quantized=True)
        z = model.encoder(batch)
        q1 = model.rq.vq_layers[0].embed_code(tokens[:, 0])
        q2 = model.rq.vq_layers[1].embed_code(tokens[:, 1])
        inter = z + (q1 + q2 - z).detach()
        f_loss = G.graph_coordinate_loss(heads["final"], quantized, coords[ids_t], valid[ids_t])
        i_loss = G.graph_coordinate_loss(heads["intermediate"], inter, coords[ids_t, :T.INTER_COORD_DIM], valid[ids_t])
        swapped_i = coords[ids_t, :T.INTER_COORD_DIM].clone(); swapped_i[0] += 1.0
        i_swap = G.graph_coordinate_loss(heads["intermediate"], inter, swapped_i, valid[ids_t])
        swapped_f = coords[ids_t].clone(); swapped_f[0] += 1.0
        f_swap = G.graph_coordinate_loss(heads["final"], quantized, swapped_f, valid[ids_t])
    report = {
        "schema": "genrec.issue382.heads_verify/1",
        "result": str(result),
        "final_head_sha256": meta["final"]["sha256"],
        "inter_head_sha256": meta["intermediate"]["sha256"],
        "rqvae_state_dict_sha256": meta["rqvae_state_dict_sha256"],
        "target_digest": target.digest,
        "audit_rows": int(ids_t.numel()),
        "recorded": {"audit_final_loss": meta["audit_final_loss"],
                     "audit_inter_loss": meta["audit_inter_loss"],
                     "audit_final_swap_delta": meta["audit_final_swap_delta"],
                     "audit_inter_swap_delta": meta["audit_inter_swap_delta"]},
        "recomputed": {"audit_final_loss": float(f_loss), "audit_inter_loss": float(i_loss),
                       "audit_final_swap_delta": float(f_swap - f_loss),
                       "audit_inter_swap_delta": float(i_swap - i_loss)},
    }
    report["abs_diff"] = {k: abs(report["recomputed"][k] - report["recorded"][k]) for k in report["recorded"]}
    report["status"] = "PASS" if max(report["abs_diff"].values()) <= 1e-5 else "FAIL"
    out = Path(__file__).resolve().parent / "HEADS_VERIFY.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    if report["status"] != "PASS":
        raise SystemExit("heads verification failed")


if __name__ == "__main__":
    main()
