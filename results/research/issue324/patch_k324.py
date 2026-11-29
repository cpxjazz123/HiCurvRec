"""Issue #324: the sibling-L2 vs control extra-negative arms."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
BASE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"

CONSTANTS = '''# Issue #324: the independent item-contrast branch with the frozen training positives; the extra
# negatives differ between the two arms only (workspace table: negatives_sibling vs negatives_control).
BRANCH_TABLE = REPO_ROOT / "results" / "research" / "issue324" / "branch_table324.npz"
BRANCH_NEGATIVES = "%NEG%"
BRANCH_K_POS = 4
BRANCH_K_NEG = 4
BRANCH_LAMBDA = 0.001
'''

BLOCK = '''

def _branch_setup():
    table = np.load(BRANCH_TABLE)
    order = np.argsort(table["anchors"], kind="stable")
    anchors = torch.from_numpy(table["anchors"][order].astype(np.int64))
    positives = torch.from_numpy(table["pos"][order].astype(np.int64))
    negatives = torch.from_numpy(table[BRANCH_NEGATIVES][order].astype(np.int64))
    return anchors, positives, negatives


def topology_branch(residuals: torch.Tensor, source_ids: torch.Tensor,
                    all_embeddings: torch.Tensor, encoder) -> torch.Tensor:
    """Multi-positive CE over the frozen positives vs the arm's extra negatives."""
    batch = int(source_ids.shape[0])
    position = torch.searchsorted(_BR_ANCHORS, source_ids.cpu())
    position = position.clamp(max=len(_BR_ANCHORS) - 1)
    found = _BR_ANCHORS[position] == source_ids.cpu()
    selected_pos = _BR_POS[position]
    selected_neg = _BR_NEG[position]
    valid = found & (selected_pos[:, 0] >= 0) & (selected_neg[:, 0] >= 0)
    if not bool(valid.any()):
        return residuals.sum() * 0.0
    rows = torch.nonzero(valid, as_tuple=False).flatten()
    candidate_ids = torch.cat((selected_pos[rows], selected_neg[rows]), dim=1).reshape(-1)
    candidates = encoder(all_embeddings[candidate_ids].to(residuals.device)).reshape(
        len(rows), _BR_K_POS + _BR_K_NEG, -1)
    anchor_latent = residuals[0][:batch][rows.to(residuals.device)]
    logits = -torch.cdist(anchor_latent, candidates) / BEHAVIOR_TEMPERATURE
    positive = logits[:, :_BR_K_POS]
    return -(torch.logsumexp(positive, dim=1) - torch.logsumexp(logits, dim=1)).mean()
'''

INIT = '''
_BR_ANCHORS, _BR_POS, _BR_NEG = _branch_setup()
_BR_K_POS = BRANCH_K_POS
_BR_K_NEG = BRANCH_K_NEG
'''


def patch(negatives: str, arm: str, variant: str) -> None:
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
    text = text.replace(anchor, CONSTANTS.replace("%NEG%", negatives) + "\n" + anchor, 1)
    marker = "\n\ndef _tokenizer_config() -> SimpleNamespace:"
    text = text.replace(marker, BLOCK + INIT + marker, 1)
    old_call = """            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )"""
    new_call = """            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )
            branch_loss = topology_branch(
                residuals, source_ids, all_embeddings, raw_module.encoder)
            behavior_loss = behavior_loss + BRANCH_LAMBDA * branch_loss"""
    assert old_call in text
    text = text.replace(old_call, new_call, 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))


if __name__ == "__main__":
    patch("negatives_sibling", "TIGER_2018_sibS_rq", "SIBSIB")
    patch("negatives_control", "TIGER_2018_sibC_rq", "SIBCTRL")
