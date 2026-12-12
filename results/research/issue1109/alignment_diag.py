from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v43_mixedselect_rq"
CKPT = ROOT / "results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth"
TARGET = ROOT / "results/research/issue1109/calibration/motif_recip_mixed_coords.npz"
EMBED = ROOT / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
OUT = ROOT / "results/research/issue1109/alignment.json"
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(
        hidden_sizes=(512, 256, 128), codebook_num=3,
        codebook_size=(256, 256, 256), codebook_dim=32, dropout=0.0,
        beta=0.25, vq_type="vq", ema_decay=0.99, fix_code_embs=False,
        sk_epsilon=0.003, sk_iters=50,
    )


def _stats(x: np.ndarray) -> dict:
    norms = np.linalg.norm(x, axis=1)
    xc = x - x.mean(0, keepdims=True)
    cov = xc.T @ xc / max(len(x) - 1, 1)
    eig = np.linalg.eigvalsh(cov)
    eig = np.clip(eig, 0, None)
    s = eig.sum()
    return {
        "mean_norm": float(norms.mean()),
        "std_norm": float(norms.std()),
        "mean_variance": float(cov.diagonal().mean()),
        "effective_rank": float((s * s) / max((eig * eig).sum(), 1e-30)),
    }


def _subspace(x: np.ndarray, q: int) -> np.ndarray:
    xc = x - x.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return vt[:q].T


def _angles(a: np.ndarray, b: np.ndarray, q: int = 4) -> dict:
    qa = _subspace(a, q)
    qb = _subspace(b, q)
    cos = np.linalg.svd(qa.T @ qb, compute_uv=False)
    cos = np.clip(cos, -1.0, 1.0)
    angles = np.degrees(np.arccos(cos))
    return {"cosines": cos.tolist(), "angles_deg": angles.tolist(),
            "mean_angle_deg": float(angles.mean()), "max_angle_deg": float(angles.max())}


def main() -> None:
    target = np.load(TARGET, allow_pickle=False)
    coords = np.asarray(target["coords"], dtype=np.float64)
    valid = np.asarray(target["valid"], dtype=bool)
    curvatures = np.asarray(target["curvatures"], dtype=np.float64)
    scales = np.asarray(target["block_scales"], dtype=np.float64)
    embeddings = np.asarray(np.load(EMBED, allow_pickle=False), dtype=np.float32)
    device = torch.device("cuda:0")
    model = RQVAE(_cfg(), in_dim=embeddings.shape[1]).to(device)
    ckpt = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    l3_residuals = []
    with torch.no_grad():
        for start in range(0, len(embeddings), 1024):
            x = torch.from_numpy(embeddings[start:start + 1024]).to(device)
            residual = model.encoder(x)
            for layer in model.rq.vq_layers:
                if layer.level == 3:
                    l3_residuals.append(residual.detach().cpu().numpy().copy())
                quant, _, _, _ = layer(residual)
                residual = residual - quant
    residual = np.concatenate(l3_residuals, axis=0).astype(np.float64)
    assert residual.shape == (len(embeddings), 32)

    r = residual[valid]
    t = coords[valid]
    rn = r.reshape(len(r), 4, 8)
    tn = t.reshape(len(t), 4, 8)
    r_norm = np.linalg.norm(rn, axis=2)
    t_norm = np.linalg.norm(tn, axis=2)
    norm_corr = np.corrcoef(r_norm.T, t_norm.T)[:4, 4:]
    diag = np.diag(norm_corr)
    best_row = np.argmax(np.abs(norm_corr), axis=1)
    best_col = np.argmax(np.abs(norm_corr), axis=0)
    stats = {
        "residual": [_stats(rn[:, k, :]) for k in range(4)],
        "target": [_stats(tn[:, k, :]) for k in range(4)],
    }
    angles = {}
    for k in range(4):
        for l in range(4):
            angles[f"r{k+1}_t{l+1}"] = _angles(rn[:, k, :], tn[:, l, :])
    diag_angles = [angles[f"r{k+1}_t{k+1}"]["mean_angle_deg"] for k in range(4)]
    gate = {
        "diagonal_norm_corr": diag.tolist(),
        "best_row": best_row.tolist(),
        "best_col": best_col.tolist(),
        "diagonal_is_row_max": bool(np.array_equal(best_row, np.arange(4))),
        "diagonal_is_col_max": bool(np.array_equal(best_col, np.arange(4))),
        "diagonal_norm_corr_positive": bool(np.all(diag > 0.05)),
        "diagonal_mean_angle_deg": diag_angles,
        "aligned": bool(
            np.array_equal(best_row, np.arange(4))
            and np.array_equal(best_col, np.arange(4))
            and np.all(diag > 0.05)
        ),
    }
    out = {
        "schema": "genrec.issue1109.four_block_alignment/1",
        "checkpoint": str(CKPT.relative_to(ROOT)),
        "checkpoint_run_id": ckpt.get("run_id"),
        "target": str(TARGET.relative_to(ROOT)),
        "valid_items": int(valid.sum()),
        "curvatures": curvatures.tolist(),
        "block_scales": scales.tolist(),
        "block_norm_corr": norm_corr.tolist(),
        "block_stats": stats,
        "principal_angles": angles,
        "gate": gate,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"valid": out["valid_items"], "norm_corr": out["block_norm_corr"],
                      "gate": gate}, indent=2))


if __name__ == "__main__":
    main()
