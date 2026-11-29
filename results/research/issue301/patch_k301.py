"""Issue #300: patch the two branch trees (co-occurrence and triangle extra-positive selection)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
BASE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"

CONSTANTS = '''# Issue #300: the independent topology branch. The extra positives come from
# results/research/issue300/branch_table.npz (selection: BRANCH_SELECT); the coefficient is
# calibrated in CALIBRATION_300.json (training data only).
BRANCH_TABLE = REPO_ROOT / "results" / "research" / "issue301" / "branch_table301.npz"
BRANCH_CALIBRATION = REPO_ROOT / "results" / "research" / "issue300" / "CALIBRATION_300.json"
BRANCH_SELECT = "%SELECT%"       # cooc | recency | cover | hardneg
BRANCH_K_POS = 4
BRANCH_K_NEG = 4
'''

BLOCK = '''

def _branch_setup():
    import json as _json
    table = np.load(BRANCH_TABLE)
    order = np.argsort(table["anchors"], kind="stable")
    anchors = torch.from_numpy(table["anchors"][order].astype(np.int64))
    column = {"cooc": "pos_cooc", "recency": "pos_recency", "cover": "pos_cover", "hardneg": "pos_cooc"}[BRANCH_SELECT]
    positives = torch.from_numpy(table[column][order].astype(np.int64))
    neg_column = "negatives_hard" if BRANCH_SELECT == "hardneg" else "negatives"
    negatives = torch.from_numpy(table[neg_column][order].astype(np.int64))
    calibration = _json.loads(BRANCH_CALIBRATION.read_text())
    return anchors, positives, negatives, calibration


def topology_branch(residuals: torch.Tensor, source_ids: torch.Tensor,
                    all_embeddings: torch.Tensor, encoder) -> torch.Tensor:
    """The branch: multi-positive CE over the K extra positives vs the shared negatives."""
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
_BR_ANCHORS, _BR_POS, _BR_NEG, _BR_CAL = _branch_setup()
_BR_K_POS = BRANCH_K_POS
_BR_K_NEG = BRANCH_K_NEG
_BR_LAMBDA = float(_BR_CAL["lambda"])
'''


def patch(select: str, arm: str, variant: str) -> None:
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
    text = text.replace(anchor, CONSTANTS.replace("%SELECT%", select) + "\n" + anchor, 1)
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
            behavior_loss = behavior_loss + _BR_LAMBDA * branch_loss"""
    assert old_call in text
    text = text.replace(old_call, new_call, 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))


if __name__ == "__main__":
    patch("recency", "TIGER_2018_brC_rq", "BRANCHC")
    patch("cover", "TIGER_2018_brD_rq", "BRANCHD")
    patch("hardneg", "TIGER_2018_brE_rq", "BRANCHE")
