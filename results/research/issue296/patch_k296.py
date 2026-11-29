"""Issue #296: patch the three trees with the curvature-weighted L1 codebook initialization.

Copy source: baseline/TIGER_2018_beh_rq. After the native init (Xavier weights + KMeans codebook),
the L1 codebook moves toward each bucket's (percentile-)weighted latent centroid by the fixed
ratio rho, where the per-item score is the mean conditional percentile over its same-bucket
training neighbours (signal: curvature | cooc | shuffled | none). Buckets with fewer than the
pre-registered support keep the native vector. Only the L1 codebook is touched.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
BASE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"

CONSTANTS = '''# Issue #296: the curvature-weighted L1 codebook initialization, executed once after the native
# init. rho and the support threshold are pre-registered (no tuning); the signal selects the
# per-pair percentile column of the frozen table.
INIT_SIGNAL = "%SIGNAL%"          # curvature | cooc | shuffled | none
INIT_MOVE = 0.25                   # pre-registered movement ratio toward the bucket centroid
INIT_SUPPORT = 3                   # pre-registered minimum supported items per bucket
INIT_PAIRS = REPO_ROOT / "results" / "research" / "issue294" / "aux_percentiles.npz"
INIT_N_ITEMS = 9922
'''

BLOCK = '''

def curvature_init_l1(model, all_embeddings: torch.Tensor, pair_tensor: torch.Tensor) -> dict:
    """Move the L1 codebook toward the per-bucket percentile-weighted latent centroids."""
    import numpy as _np
    if INIT_SIGNAL == "none":
        return {"applied": False, "reason": "off switch"}
    table = _np.load(INIT_PAIRS)
    order = _np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    column = {"curvature": "p_curv", "cooc": "p_cooc", "shuffled": "p_shuffled"}[INIT_SIGNAL]
    percentile = table[column][order].astype(_np.float64)
    pairs = pair_tensor.cpu().numpy()
    undirected: dict[int, set] = {}
    for a, b in pairs:
        undirected.setdefault(int(a), set()).add(int(b))
        undirected.setdefault(int(b), set()).add(int(a))

    def pair_score(i: int, j: int) -> float:
        lo, hi = (i, j) if i < j else (j, i)
        key = lo * INIT_N_ITEMS + hi
        position = int(_np.searchsorted(keys, key))
        if position < len(keys) and keys[position] == key:
            value = float(percentile[position])
            if _np.isfinite(value):
                return value
        return float("nan")

    layer = model.rq.vq_layers[0]
    with torch.no_grad():
        encoded = model.encoder(all_embeddings)
        codebook = layer.get_code_embs()
        cost = (encoded.pow(2).sum(1, keepdim=True) - 2 * encoded @ codebook.t()
                + codebook.pow(2).sum(1, keepdim=True).t())
        codes = torch.argmin(cost, dim=-1).cpu().numpy()
        scores = _np.full(len(encoded), _np.nan)
        for item in range(len(encoded)):
            values = [pair_score(item, j) for j in undirected.get(item, set()) if codes[j] == codes[item]]
            values = [v for v in values if _np.isfinite(v)]
            if values:
                scores[item] = float(_np.mean(values))
        moved, kept = 0, 0
        for code in range(codebook.shape[0]):
            members = _np.flatnonzero((codes == code) & _np.isfinite(scores))
            if len(members) < INIT_SUPPORT:
                kept += 1
                continue
            weights = torch.from_numpy(scores[members]).to(encoded.dtype).to(encoded.device)
            weights = weights / weights.sum()
            centroid = (encoded[torch.from_numpy(members).to(encoded.device)] * weights.unsqueeze(1)).sum(0)
            codebook[code] = (1.0 - INIT_MOVE) * codebook[code] + INIT_MOVE * centroid
            moved += 1
        return {"applied": True, "signal": INIT_SIGNAL, "moved_codes": moved, "kept_codes": kept,
                "supported_items": int(_np.isfinite(scores).sum())}
'''

CALL = '''        raw_module.init_codebook(train_embeddings.to(device))
        _record(rank, "init_l1_curvature", **curvature_init_l1(raw_module, all_embeddings.to(device), pair_dataset))
'''


def patch(signal: str, arm: str, variant: str) -> None:
    target = REPO / "stage2_RQ-VAE" / arm
    if target.exists():
        shutil.rmtree(target)
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "--exclude", "logs",
                    str(BASE) + "/", str(target) + "/"], check=True)
    path = target / "train_rqvae.py"
    text = path.read_text()
    assert 'ARM_NAME = "TIGER_2018_beh_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_2018_beh_rq"', f'ARM_NAME = "{arm}"', 1)
    text = text.replace('ARM_VARIANT = "R48C0A"', f'ARM_VARIANT = "{variant}"', 1)
    anchor = "GRADIENT_CLIP_NORM  = 1.0"
    assert anchor in text
    text = text.replace(anchor, CONSTANTS.replace("%SIGNAL%", signal) + "\n" + anchor, 1)
    marker = "\n\ndef _tokenizer_config() -> SimpleNamespace:"
    assert marker in text
    text = text.replace(marker, BLOCK + marker, 1)
    old = "        raw_module.init_codebook(train_embeddings.to(device))\n"
    assert old in text
    text = text.replace(old, CALL, 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))


if __name__ == "__main__":
    patch("curvature", "TIGER_2018_initc_rq", "INITCURV")
    patch("cooc", "TIGER_2018_initk_rq", "INITCOOC")
    patch("shuffled", "TIGER_2018_initx_rq", "INITSHUF")
