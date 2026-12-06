#!/usr/bin/env python3
"""Issue #782: real one-epoch HyperVQ smoke, checkpoint re-export and reload.

Writes ``SMOKE.json`` next to this script.  No formal Stage2/Stage3 is started:
``check_entry`` sets ``EPOCHS=1`` and writes only its conformance scratch.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq"
SCRATCH = REPO / "results/stage2_RQ-VAE/_conformance/TIGER_2018_hypervq_rq"
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(REPO))

from model import RQVAE  # noqa: E402
from distances import build_distance  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from tools.research.stage2 import export_check  # noqa: E402
from tools.research.stage2.checks import check_entry  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    (SCRATCH / "item_sids.trainer.json").unlink(missing_ok=True)
    entry = check_entry(TREE)
    sid = SCRATCH / "item_sids.json"
    checkpoint = SCRATCH / "rqvae_best.pth"
    manifest = export_check.check(TREE, checkpoint, sid, rewrite=True)
    export_check.write_manifest(manifest, SCRATCH / "export_manifest.json")

    # A fresh model, loaded only from the checkpoint, must reproduce the table
    # the official re-export wrote.
    config = trainer._tokenizer_config()
    embeddings = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32")
    model = RQVAE(config, in_dim=embeddings.shape[1], distance=build_distance(config))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    with torch.no_grad():
        tokens = model.get_indices(torch.as_tensor(embeddings)).cpu().numpy()
    exported = json.loads(sid.read_text(encoding="utf-8"))
    expected = np.asarray([[exported[str(i)][k] for k in range(3)]
                           for i in range(len(exported))], dtype=np.int64)
    reload_differing = int((tokens[:, :3] != expected).any(axis=1).sum())
    trainer_sid = SCRATCH / "item_sids.trainer.json"
    original_differing = int(manifest["original_differing_items"])

    metrics = [json.loads(line) for line in
               (SCRATCH / "logs/training_metrics.jsonl").read_text().splitlines()
               if line.strip()]
    train_end = next(row for row in reversed(metrics) if row.get("event") == "train_end")
    last_train = next(row for row in reversed(metrics) if row.get("event") == "train")
    payload_sid = json.loads(sid.read_text())
    triples = {tuple(row[:3]) for row in payload_sid.values()}
    occupancy = [len({row[level] for row in payload_sid.values()}) for level in range(3)]
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    smoke = {
        "entry": entry,
        "tree": str(TREE.relative_to(REPO)),
        "config_sha256": sha(TREE / "config/train_config.json"),
        "checkpoint_sha256": sha(checkpoint),
        "sid_sha256": sha(sid),
        "trainer_sid_sha256": sha(trainer_sid),
        "export_manifest": manifest,
        "reload": {
            "differing_items": reload_differing,
            "original_differing_items": original_differing,
            "rewritten_vs_trainer": original_differing,
        },
        "occupancy": {"l1": occupancy[0], "l2": occupancy[1], "l3": occupancy[2]},
        "collision": 1.0 - len(triples) / len(payload_sid),
        "last_train": last_train,
        "train_end": train_end,
        "hyperplanes": {
            f"level_{index}": {
                "a_finite": bool(torch.isfinite(state[f"rq.vq_layers.{index}.a"]).all()),
                "r_finite": bool(torch.isfinite(state[f"rq.vq_layers.{index}.r"]).all()),
                "r_abs_mean": float(state[f"rq.vq_layers.{index}.r"].abs().mean()),
            }
            for index in range(3)
        },
    }
    (REPO / "results/research/issue782/SMOKE.json").write_text(
        json.dumps(smoke, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "entry": entry["status"],
        "reload_differing": reload_differing,
        "original_differing": original_differing,
        "differing_items": manifest["differing_items"],
        "collision": smoke["collision"],
        "occupancy": smoke["occupancy"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
