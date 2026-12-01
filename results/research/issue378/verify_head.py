"""Freshly verify the Stage2 checkpoint + graph-coordinate readout (issue #379).

Reloads the saved RQ-VAE checkpoint and the Stage2-only head sidecar, recomputes
the audit Huber loss and the target-swap delta on the same fixed training rows,
and compares them with the recorded sidecar metadata.

    python3 results/research/issue378/verify_head.py <result_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_graphcoord_rq"
sys.path.insert(0, str(TREE))
import graphcoord as G  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    result = Path(sys.argv[1] if len(sys.argv) > 1 else
                  REPO / "results/stage2_RQ-VAE/_runs/stage2_bb6510c338e84c0188dbbda3d1a5124c/TIGER_2018_graphcoord_rq/result")
    checkpoint = result / "rqvae_best.pth"
    head_path = result / "graphcoord_head.pth"
    meta_path = result / "graphcoord_head.json"
    for path in (checkpoint, head_path, meta_path):
        if not path.is_file():
            raise SystemExit("missing " + str(path))
    meta = json.loads(meta_path.read_text())
    if meta["head_sha256"] != T._sha256_file(head_path):
        raise SystemExit("head sidecar hash mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    state_sha = T._state_dict_sha256(state)
    recorded_state_sha = meta.get("rqvae_state_dict_sha256")
    if recorded_state_sha and recorded_state_sha != state_sha:
        raise SystemExit("checkpoint state-dict hash mismatch")
    target = G.GraphTarget(meta["target_path"])
    if meta["target_digest"] != target.digest or meta["target_sha256"] != T._sha256_file(target.path):
        raise SystemExit("target binding mismatch")

    embeddings = T.load_embeddings(T.EMBEDDING_FILE)
    train_ids = np.unique(pd.read_parquet(T.TRAIN_FILE)["target"].to_numpy(dtype=np.int64))
    all_embeddings = torch.from_numpy(embeddings)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    model.load_state_dict(state)
    model.eval()
    head_payload = torch.load(head_path, map_location="cpu", weights_only=False)
    head = G.build_readout(meta["input_dim"], meta["output_dim"]).to(device)
    head.load_state_dict(head_payload["state_dict"])
    head.eval()

    ids = torch.from_numpy(train_ids.astype(np.int64)).to(device)
    coords, valid = target.tensors(device)
    with torch.no_grad():
        _, _, _, _, quantized = model(all_embeddings[ids.cpu()].to(device), return_quantized=True)
        loss = G.graph_coordinate_loss(head, quantized, coords[ids], valid[ids])
        swapped = coords[ids].clone()
        valid_rows = torch.where(valid[ids])[0]
        swapped[int(valid_rows[0])] += 1.0
        swap_loss = G.graph_coordinate_loss(head, quantized, swapped, valid[ids])
    actual = {"audit_loss": float(loss.detach()),
              "audit_swap_delta": float((swap_loss - loss).detach())}
    diff = {key: abs(actual[key] - float(meta[key])) for key in actual}
    report = {
        "schema": "genrec.issue378.head_verify/1",
        "result": str(result),
        "head_sha256": meta["head_sha256"],
        "rqvae_checkpoint_sha256": meta["rqvae_checkpoint_sha256"],
        "rqvae_state_dict_sha256": state_sha,
        "target_digest": target.digest,
        "audit_rows": int(ids.numel()),
        "recorded": {key: float(meta[key]) for key in actual},
        "recomputed": actual,
        "abs_diff": diff,
        "checkpoint_file_hash_now": T._sha256_file(checkpoint),
        "status": "PASS" if max(diff.values()) <= 1e-5 else "FAIL",
    }
    out = REPO / "results/research/issue378/HEAD_VERIFY.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    if report["status"] != "PASS":
        raise SystemExit("head verification failed")


if __name__ == "__main__":
    main()
