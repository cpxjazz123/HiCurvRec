"""Issue #842: verify the GAOQ checkpoint reproduces the exported SID."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq"
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_9da6884491a44f538ec2f9cec28a1276/TIGER_2018_resid_rq/result"
sys.path.insert(0, str(REPO / "results/stage2_RQ-VAE/_runs/stage2_9da6884491a44f538ec2f9cec28a1276/TIGER_2018_resid_rq/src"))

from model import RQVAE  # noqa: E402

checkpoint = torch.load(RUN / "rqvae_best.pth", map_location="cpu")
model = RQVAE(None, in_dim=768)
model.load_state_dict(checkpoint["state_dict"])
tokens = model.get_indices(torch.zeros(len(checkpoint["state_dict"]["tokens"]), 768)).numpy()
exported = np.load(RUN / "sids_for_hgrec.npy").astype(np.int64)[:, :3]
payload = json.loads((RUN / "item_sids.json").read_text())
final = np.array([payload[str(i)][:3] for i in sorted(map(int, payload))], dtype=np.int64)
result = {
    "items": int(len(exported)),
    "differing_items_vs_export": int((tokens != exported).any(axis=1).sum()),
    "differing_items_vs_json": int((tokens != final).any(axis=1).sum()),
    "raw_collision": float(1.0 - len(np.unique(tokens, axis=0)) / len(tokens)),
    "reported_collision": checkpoint.get("collision"),
    "b3": checkpoint.get("b3"),
    "diagnostics": checkpoint.get("diagnostics"),
}
(REPO / "results/research/issue845/reload.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps({key: result[key] for key in
                  ("items", "differing_items_vs_export", "differing_items_vs_json",
                   "raw_collision", "reported_collision", "b3")}, indent=1))
if result["differing_items_vs_export"]:
    raise SystemExit("checkpoint reload changed the exported SID")
