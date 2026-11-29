"""Issue #319: the pooled-full-history aux arm."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
BASE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxC2_rq"


def patch(arm: str, variant: str) -> None:
    target = REPO / "stage2_RQ-VAE" / arm
    if target.exists():
        shutil.rmtree(target)
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "--exclude", "logs",
                    str(BASE) + "/", str(target) + "/"], check=True)
    path = target / "train_rqvae.py"
    text = path.read_text()
    assert 'ARM_NAME = "TIGER_2018_auxC2_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_2018_auxC2_rq"', f'ARM_NAME = "{arm}"', 1)
    text = text.replace('ARM_VARIANT = "AUXCONTRAST"', f'ARM_VARIANT = "{variant}"', 1)
    text = text.replace('AUX_DONORS = REPO_ROOT / "results" / "research" / "issue317" / "DONORS_317_train.npz"',
                        'AUX_DONORS = REPO_ROOT / "results" / "research" / "issue317" / "DONORS_317_train.npz"\n'
                        'AUX_HISTORY = REPO_ROOT / "results" / "research" / "issue319" / "HISTORY_319.npz"', 1)
    old_setup = '''    donors = np.load(AUX_DONORS)
    donor_order = np.argsort(donors["pair_keys"], kind="stable")
    donor_anchor = torch.from_numpy(donors["donor_anchor"].astype(np.int64)[donor_order])
    return {"keys": keys[order],
            "donor_anchor": donor_anchor,'''
    new_setup = '''    donors = np.load(AUX_DONORS)
    donor_order = np.argsort(donors["pair_keys"], kind="stable")
    donor_anchor = torch.from_numpy(donors["donor_anchor"].astype(np.int64)[donor_order])
    history = np.load(AUX_HISTORY)
    history_order = np.argsort(history["pair_keys"], kind="stable")
    return {"keys": keys[order],
            "donor_anchor": donor_anchor,
            "history_ids": torch.from_numpy(history["history_ids"].astype(np.int64)[history_order]),
            "history_mask": torch.from_numpy(history["history_mask"].astype(np.int64)[history_order]),
            "donor_history": torch.from_numpy(history["donor_history"].astype(np.int64)[history_order]),
            "donor_history_mask": torch.from_numpy(history["donor_mask"].astype(np.int64)[history_order]),'''
    assert old_setup in text
    text = text.replace(old_setup, new_setup, 1)
    old_head = '''    logits = head(h_anchor[rows], l1)
    logits = logits + _AUX["log_prior"][l1.cpu()].to(device)'''
    new_head = '''    hist_ids = _AUX["history_ids"][position[rows]].to(device)
    hist_mask = _AUX["history_mask"][position[rows]].to(device).float()
    h_items = encoder(all_embeddings[hist_ids.reshape(-1).cpu()].to(device)).detach()
    h_items = h_items.view(len(rows), hist_ids.shape[1], -1)
    h_pooled = ((h_items * hist_mask.unsqueeze(-1)).sum(dim=1)
                / hist_mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1))
    logits = head(h_pooled, l1)
    logits = logits + _AUX["log_prior"][l1.cpu()].to(device)'''
    assert old_head in text
    text = text.replace(old_head, new_head, 1)
    old_donor = '''            donor_rows = donor[has_donor].to(device)
            h_donor = encoder(all_embeddings[donor_rows.cpu()].to(device)).detach()'''
    new_donor = '''            donor_rows = donor[has_donor].to(device)
            d_ids = _AUX["donor_history"][position[rows][has_donor]].to(device)
            d_mask = _AUX["donor_history_mask"][position[rows][has_donor]].to(device).float()
            d_items = encoder(all_embeddings[d_ids.reshape(-1).cpu()].to(device)).detach()
            d_items = d_items.view(d_ids.shape[0], d_ids.shape[1], -1)
            h_donor = ((d_items * d_mask.unsqueeze(-1)).sum(dim=1)
                       / d_mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1))'''
    assert old_donor in text
    text = text.replace(old_donor, new_donor, 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))


if __name__ == "__main__":
    patch("TIGER_2018_auxH_rq", "AUXHIST")
