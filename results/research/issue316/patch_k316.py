"""Issue #316: the prior-residual aux arm (stop-gradient + frozen log-prior bias)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
BASE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxS_rq"


def patch(arm: str, variant: str) -> None:
    target = REPO / "stage2_RQ-VAE" / arm
    if target.exists():
        shutil.rmtree(target)
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "--exclude", "logs",
                    str(BASE) + "/", str(target) + "/"], check=True)
    path = target / "train_rqvae.py"
    text = path.read_text()
    assert 'ARM_NAME = "TIGER_2018_auxS_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_2018_auxS_rq"', f'ARM_NAME = "{arm}"', 1)
    text = text.replace('ARM_VARIANT = "AUXSTOP"', f'ARM_VARIANT = "{variant}"', 1)
    old_setup = '''    calibration = _json.loads(AUX_CALIBRATION.read_text())
    return {"keys": keys[order],
            "l1": torch.from_numpy(table["l1"].astype(np.int64)[order]),
            "l2": torch.from_numpy(table["l2"].astype(np.int64)[order]),
            "w": torch.from_numpy(table[AUX_WEIGHT][order]),
            "legal": torch.from_numpy(table["legal"]),
            "lambda": float(calibration["lambda"])}'''
    new_setup = '''    calibration = _json.loads(AUX_CALIBRATION.read_text())
    prior = np.load(AUX_PRIOR)
    log_prior = torch.from_numpy(prior["log_prior"].astype(np.float32))
    log_prior.requires_grad_(False)
    return {"keys": keys[order],
            "l1": torch.from_numpy(table["l1"].astype(np.int64)[order]),
            "l2": torch.from_numpy(table["l2"].astype(np.int64)[order]),
            "w": torch.from_numpy(table[AUX_WEIGHT][order]),
            "legal": torch.from_numpy(table["legal"]),
            "log_prior": log_prior,
            "lambda": float(calibration["lambda"])}'''
    assert old_setup in text
    text = text.replace(old_setup, new_setup, 1)
    old_logits = '''    logits = head(h_anchor[rows], l1)
    legal = _AUX["legal"][l1.cpu()].to(device)
    logits = logits.masked_fill(~legal, -1e9)'''
    new_logits = '''    logits = head(h_anchor[rows], l1)
    logits = logits + _AUX["log_prior"][l1.cpu()].to(device)
    legal = _AUX["legal"][l1.cpu()].to(device)
    logits = logits.masked_fill(~legal, -1e9)'''
    assert old_logits in text
    text = text.replace(old_logits, new_logits, 1)
    anchor = 'AUX_TABLE = REPO_ROOT / "results" / "research" / "issue312" / "AUX_TABLE_312.npz"'
    assert anchor in text
    text = text.replace(anchor, anchor + '\nAUX_PRIOR = REPO_ROOT / "results" / "research" / "issue316" / "PRIOR_316.npz"', 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))


if __name__ == "__main__":
    patch("TIGER_2018_auxP_rq", "AUXPRIOR")
