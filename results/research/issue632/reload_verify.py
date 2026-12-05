"""Issue #632 real-path evidence: reload the saved checkpoint and re-export SIDs.

Loads ``rqvae_best.pth`` from the formal Stage2 run, rebuilds the model from the
tree, re-exports the per-item codes over the frozen item embedding table and
compares them item by item with the exported ``item_sids.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

RUN = Path("results/stage2_RQ-VAE/_runs/stage2_5a7e66398f554540b323ecbac507ceea/TIGER_2018_rot2_rq/result")
TREE = Path("stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq")
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
import train_rqvae as entry  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    out = Path(sys.argv[1])
    ckpt = torch.load(RUN / "rqvae_best.pth", map_location="cpu")
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    emb = np.load("stage1_GeneEmbedding/output_2018/sentence_t5.npy")
    with torch.no_grad():
        tokens = model.get_indices(torch.from_numpy(emb).float()).cpu().numpy()

    sid = json.loads((RUN / "item_sids.json").read_text())
    mismatches = []
    for item_id, row in sid.items():
        i = int(item_id)
        expected = [int(v) for v in row[:3]]
        got = [int(v) for v in tokens[i][:3]]
        if expected != got:
            mismatches.append((i, expected, got))

    lines = [
        "# Issue #632 real path: checkpoint reload re-export",
        "",
        f"- stage2 run: {ckpt.get('run_id')} epoch={ckpt.get('epoch')} collision={ckpt.get('collision')}",
        f"- checkpoint sha256: {sha256(RUN / 'rqvae_best.pth')}",
        f"- sid sha256: {sha256(RUN / 'item_sids.json')}",
        f"- items compared: {len(sid)}",
        f"- mismatches: {len(mismatches)}",
        f"- first mismatch: {mismatches[0] if mismatches else 'none'}",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
