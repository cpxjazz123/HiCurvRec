"""Issue #349 activation probe: one auxiliary step on the final checkpoint + held-out alignment."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_a4685fa0e31e4cfd97d70759cb1cde12/TIGER_2018_midgate_rq"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN / "src"))
import train_rqvae as t  # noqa: E402
from model import RQVAE  # noqa: E402
from midgate import MidpointAux, AUX_COEFF, midpoint_deviation  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    data = np.load(OUT / "midgate_349.npz")
    cfg = t._tokenizer_config()
    emb = torch.from_numpy(np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype(np.float32))
    model = RQVAE(cfg, in_dim=emb.shape[1])
    ck = torch.load(RUN / "result/rqvae_best.pth", map_location="cpu", weights_only=False)
    state = ck["state_dict"] if "state_dict" in ck else ck
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit("checkpoint mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    aux = MidpointAux(REPO, "TIGER_2018_midgate_rq", emb, device, 1, 0, coeff=AUX_COEFF)
    # a native gradient to compare the cap against (the trainer's native path)
    model.train()
    batch = emb.to(device)[:512]
    out = model.encoder(batch)
    loss = out.pow(2).mean()
    loss.backward()
    stats = aux.step(model)
    # held-out alignment on the final encoder: the standardized target vs the encoder delta
    model.eval()
    hq = torch.from_numpy(data["heldout_quad"].astype(np.int64)).to(device)
    with torch.no_grad():
        enc = model.encoder(emb.to(device)[hq.reshape(-1)]).view(len(hq), 4, -1)
        delta = midpoint_deviation(enc).cpu().numpy()
    mu_g, sd_g, mu_e, sd_e = (float(x) for x in data["mu_sd"])
    z_e = (delta - mu_e) / sd_e
    target = data["heldout_delta_graph"]
    tz = (target - mu_g) / sd_g
    corr = float(np.corrcoef(z_e, tz)[0, 1])
    record = {
        "schema": "genrec.issue349.activation/1",
        "run_id": "stage2_a4685fa0e31e4cfd97d70759cb1cde12",
        "checkpoint_sha256": sha(RUN / "result/rqvae_best.pth"),
        "sid_sha256": sha(RUN / "result/item_sids.json"),
        "gate": {"anchors": int(len(np.unique(data["quad"][:, 1] * 100000 + data["quad"][:, 2]))),
                 "quads": int(len(data["quad"])), "cn_min": int(data["cn"].min()),
                 "cn_median": float(np.median(data["cn"])), "cn_max": int(data["cn"].max()),
                 "heldout": int(len(hq))},
        "aux_step": {"aux_loss": stats["aux_loss"], "scale": stats["scale"],
                     "aux_grad": stats["aux_grad"], "native_grad": stats["native_grad"],
                     "shifted": stats["shifted"],
                     "ratio": (stats["aux_grad"] / stats["native_grad"]) if stats["native_grad"] else None},
        "heldout_alignment": {"pearson_standardized": corr,
                              "z_e_mean": float(z_e.mean()), "z_e_std": float(z_e.std()),
                              "target_mean": float(tz.mean()), "target_std": float(tz.std())},
    }
    (OUT / "ACTIVATION_349.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
