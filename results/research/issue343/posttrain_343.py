"""Issue #342 C6: reload, activation, held-out alignment error (pre/post quantization), retention."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TREE = REPO / "stage2_RQ-VAE"
sys.path.insert(0, str(TREE / "TIGER_2018_midpt75_rq"))
from model import RQVAE  # noqa: E402

CFG = SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3, codebook_size=(256, 256, 256),
                      codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                      fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
ARMS = {
    "baseline_beh": REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/rqvae_best.pth",
    "midpt75": REPO / "results/stage2_RQ-VAE/_runs/stage2_f49363de11b642d1b0740eaaa623deb6/TIGER_2018_midpt75_rq/result/rqvae_best.pth",
    "midpoint_342": REPO / "results/stage2_RQ-VAE/_runs/stage2_2a20131802a04fae9ac1a0df447ec23f/TIGER_2018_midpoint_rq/result/rqvae_best.pth",
}
N = 9922


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    data = np.load(REPO / "results" / "research" / "issue342" / "midpoint_342.npz")
    q = data["heldout_quad"].astype(np.int64)
    dg = data["heldout_delta_graph"].astype(np.float64)
    mu_g, sd_g, mu_e, sd_e = (float(x) for x in data["mu_sd"])
    emb = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype("float32")
    x_all = torch.from_numpy(emb)

    def delta_enc(lat: np.ndarray) -> np.ndarray:
        a, m, b, c = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        def sq2(i, j):
            return ((lat[i] - lat[j]) ** 2).sum(axis=1)
        return sq2(a, m) + sq2(b, c) / 4.0 - (sq2(a, b) + sq2(a, c)) / 2.0

    report = {"schema": "genrec.issue343.posttrain/1", "heldout_rows": int(len(q)), "arms": {}}
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    pairs = np.asarray([(int(r["seen_history"][-1]), int(r["target"])) for r in train
                        if r["seen_history"] and r["target"] is not None], dtype=np.int64)
    sid = {}
    for arm, ckpt in ARMS.items():
        model = RQVAE(CFG, in_dim=emb.shape[1])
        state = torch.load(ckpt, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        model.eval()
        with torch.no_grad():
            lat = model.encoder(x_all).numpy()
            quant, _, _, tokens = model.rq(model.encoder(x_all))
            lat_q = quant.numpy()
        de_pre = delta_enc(lat.astype(np.float64))
        de_post = delta_enc(lat_q.astype(np.float64))
        z_pre = (de_pre - mu_e) / sd_e
        z_post = (de_post - mu_e) / sd_e
        z_g = (dg - mu_g) / sd_g
        report["arms"][arm] = {
            "checkpoint": str(ckpt.relative_to(REPO)), "checkpoint_sha256": sha(ckpt),
            "mae_pre": float(np.abs(z_pre - z_g).mean()),
            "mae_post": float(np.abs(z_post - z_g).mean()),
            "rmse_raw_pre": float(np.sqrt(((de_pre - dg) ** 2).mean())),
            "rmse_raw_post": float(np.sqrt(((de_post - dg) ** 2).mean())),
            "corr_pre": float(np.corrcoef(z_pre, z_g)[0, 1]),
            "corr_post": float(np.corrcoef(z_post, z_g)[0, 1]),
            "encoder_param_delta_vs_baseline": None,
            "sid_path": None,
        }
        if arm == "midpt75":
            base_state = torch.load(ARMS["baseline_beh"], map_location="cpu")
            if isinstance(base_state, dict) and "state_dict" in base_state:
                base_state = base_state["state_dict"]
            diffs = []
            for k, v in state.items():
                if k.startswith("encoder.") and k in base_state:
                    diffs.append(float((v - base_state[k]).abs().mean()))
            report["arms"][arm]["encoder_param_delta_vs_baseline"] = float(np.mean(diffs))
    # the same-SID per-layer retention (the #277 reading: P = L1, N = L1L2, C = full code)
    sid_paths = {
        "midpt75": REPO / "results/stage2_RQ-VAE/_runs/stage2_f49363de11b642d1b0740eaaa623deb6/TIGER_2018_midpt75_rq/result/item_sids.json",
        "midpoint_342": REPO / "results/stage2_RQ-VAE/_runs/stage2_2a20131802a04fae9ac1a0df447ec23f/TIGER_2018_midpoint_rq/result/item_sids.json",
        "baseline_beh": REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json",
    }
    for arm, p in sid_paths.items():
        d = json.loads(p.read_text())
        s = np.array([[int(d[str(i)][j]) for j in range(4)] for i in range(N)], dtype=np.int64)
        al = s[pairs[:, 0]]; tl = s[pairs[:, 1]]
        report["arms"][arm]["retention"] = {
            "P_L1": float((al[:, 0] == tl[:, 0]).mean()),
            "N_L1L2": float(((al[:, :2] == tl[:, :2]).all(axis=1)).mean()),
            "C_full": float(((al == tl).all(axis=1)).mean()),
            "sid_sha256": sha(p),
        }
    (OUT / "POSTTRAIN_343.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
