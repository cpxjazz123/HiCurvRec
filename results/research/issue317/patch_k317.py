"""Issue #317: the matched-history contrastive aux arm."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
BASE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxP_rq"


def patch(arm: str, variant: str) -> None:
    target = REPO / "stage2_RQ-VAE" / arm
    if target.exists():
        shutil.rmtree(target)
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "--exclude", "logs",
                    str(BASE) + "/", str(target) + "/"], check=True)
    path = target / "train_rqvae.py"
    text = path.read_text()
    assert 'ARM_NAME = "TIGER_2018_auxP_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_2018_auxP_rq"', f'ARM_NAME = "{arm}"', 1)
    text = text.replace('ARM_VARIANT = "AUXPRIOR"', f'ARM_VARIANT = "{variant}"', 1)
    text = text.replace('AUX_PRIOR = REPO_ROOT / "results" / "research" / "issue316" / "PRIOR_316.npz"',
                        'AUX_PRIOR = REPO_ROOT / "results" / "research" / "issue316" / "PRIOR_316.npz"\n'
                        'AUX_DONORS = REPO_ROOT / "results" / "research" / "issue317" / "DONORS_317_train.npz"\n'
                        'AUX_LAMBDA_C = 1.0', 1)
    old_setup = '''    log_prior = torch.from_numpy(prior["log_prior"].astype(np.float32))
    log_prior.requires_grad_(False)
    return {"keys": keys[order],'''
    new_setup = '''    log_prior = torch.from_numpy(prior["log_prior"].astype(np.float32))
    log_prior.requires_grad_(False)
    donors = np.load(AUX_DONORS)
    donor_order = np.argsort(donors["pair_keys"], kind="stable")
    donor_anchor = torch.from_numpy(donors["donor_anchor"].astype(np.int64)[donor_order])
    return {"keys": keys[order],
            "donor_anchor": donor_anchor,'''
    assert old_setup in text
    text = text.replace(old_setup, new_setup, 1)
    old_fn = '''def aux_l2_branch(h_anchor, source_ids, target_ids, head):
    """Conditional L2 CE over the legal L2 codes of the given L1, per-sample weighted.

    Issue #314: the auxiliary input is detached -- the head trains, the encoder does not.
    """
    h_anchor = h_anchor.detach()'''
    new_fn = '''def aux_l2_branch(h_anchor, source_ids, target_ids, head, encoder=None, all_embeddings=None):
    """Conditional L2 CE over the legal L2 codes of the given L1, per-sample weighted.

    Issue #314: the auxiliary input is detached -- the head trains, the encoder does not.
    Issue #317: a pairwise contrast requires the real history to score the true L2 above a
    matched permuted history; both encoder inputs are detached.
    """
    h_anchor = h_anchor.detach()'''
    assert old_fn in text
    text = text.replace(old_fn, new_fn, 1)
    old_tail = '''    logits = head(h_anchor[rows], l1)
    logits = logits + _AUX["log_prior"][l1.cpu()].to(device)
    legal = _AUX["legal"][l1.cpu()].to(device)
    logits = logits.masked_fill(~legal, -1e9)
    ce = F.cross_entropy(logits, l2, reduction="none")
    return (weights * ce).sum() / weights.sum().clamp_min(1e-8)'''
    new_tail = '''    logits = head(h_anchor[rows], l1)
    logits = logits + _AUX["log_prior"][l1.cpu()].to(device)
    legal = _AUX["legal"][l1.cpu()].to(device)
    logits = logits.masked_fill(~legal, -1e9)
    ce = F.cross_entropy(logits, l2, reduction="none")
    loss = (weights * ce).sum() / weights.sum().clamp_min(1e-8)
    if encoder is not None and all_embeddings is not None:
        donor = _AUX["donor_anchor"][position[rows]]
        has_donor = donor >= 0
        if bool(has_donor.any()):
            donor_rows = donor[has_donor].to(device)
            h_donor = encoder(all_embeddings[donor_rows.cpu()].to(device)).detach()
            l1_d = l1[has_donor]
            l2_d = l2[has_donor]
            legal_d = legal[has_donor]
            logits_d = head(h_donor, l1_d) + _AUX["log_prior"][l1_d.cpu()].to(device)
            logits_d = logits_d.masked_fill(~legal_d, -1e9)
            logp_real = F.log_softmax(logits[has_donor], dim=1).gather(
                1, l2_d.unsqueeze(1)).squeeze(1)
            logp_perm = F.log_softmax(logits_d, dim=1).gather(
                1, l2_d.unsqueeze(1)).squeeze(1)
            loss = loss + AUX_LAMBDA_C * (-F.logsigmoid(logp_real - logp_perm).mean())
    return loss'''
    assert old_tail in text
    text = text.replace(old_tail, new_tail, 1)
    old_call = '''            aux_loss = aux_l2_branch(
                residuals[0][: source_ids.shape[0]], source_ids, target_ids, raw_module.aux
            )'''
    new_call = '''            aux_loss = aux_l2_branch(
                residuals[0][: source_ids.shape[0]], source_ids, target_ids, raw_module.aux,
                raw_module.encoder, all_embeddings
            )'''
    assert old_call in text
    text = text.replace(old_call, new_call, 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))


if __name__ == "__main__":
    patch("TIGER_2018_auxC2_rq", "AUXCONTRAST")
