"""Issue #312: patch the two conditional-L2 auxiliary arms."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
BASE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"

CONSTANTS = '''# Issue #312: the conditional L2 auxiliary branch. Labels/legal candidates come from the
# frozen reference SID (AUX_TABLE_312.npz); the per-sample weight column differs between the
# two arms (w_curv vs w_cooc), matched within strata. The coefficient is calibrated in
# CALIBRATION_312.json (training data only, shared by both arms).
AUX_TABLE = REPO_ROOT / "results" / "research" / "issue312" / "AUX_TABLE_312.npz"
AUX_CALIBRATION = REPO_ROOT / "results" / "research" / "issue312" / "CALIBRATION_312.json"
AUX_ITEMS = 9922
AUX_WEIGHT = "%WEIGHT%"
AUX_EMB_DIM = 32
AUX_HIDDEN = 128
'''

BLOCK = '''

def _aux_setup():
    import json as _json
    table = np.load(AUX_TABLE)
    keys = torch.from_numpy(table["pair_keys"].astype(np.int64))
    order = torch.argsort(keys)
    calibration = _json.loads(AUX_CALIBRATION.read_text())
    return {"keys": keys[order],
            "l1": torch.from_numpy(table["l1"].astype(np.int64)[order]),
            "l2": torch.from_numpy(table["l2"].astype(np.int64)[order]),
            "w": torch.from_numpy(table[AUX_WEIGHT][order]),
            "legal": torch.from_numpy(table["legal"]),
            "lambda": float(calibration["lambda"])}


class _AuxHead(nn.Module):
    """h(anchor encoder output) + e(given L1) -> L2 logits; training-only."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.emb = nn.Embedding(256, AUX_EMB_DIM)
        self.net = nn.Sequential(nn.Linear(in_dim + AUX_EMB_DIM, AUX_HIDDEN), nn.ReLU(),
                                 nn.Linear(AUX_HIDDEN, 256))

    def forward(self, h, l1):
        return self.net(torch.cat([h, self.emb(l1)], dim=-1))


def aux_l2_branch(h_anchor, source_ids, target_ids, head):
    """Conditional L2 CE over the legal L2 codes of the given L1, per-sample weighted."""
    keys = (source_ids.detach().cpu().to(torch.int64) * AUX_ITEMS
            + target_ids.detach().cpu().to(torch.int64))
    position = torch.searchsorted(_AUX["keys"], keys)
    position = position.clamp(max=len(_AUX["keys"]) - 1)
    found = _AUX["keys"][position] == keys
    if not bool(found.any()):
        return h_anchor.sum() * 0.0
    rows = torch.nonzero(found, as_tuple=False).flatten()
    device = h_anchor.device
    l1 = _AUX["l1"][position[rows]].to(device)
    l2 = _AUX["l2"][position[rows]].to(device)
    weights = _AUX["w"][position[rows]].to(device)
    logits = head(h_anchor[rows], l1)
    legal = _AUX["legal"][l1.cpu()].to(device)
    logits = logits.masked_fill(~legal, -1e9)
    ce = F.cross_entropy(logits, l2, reduction="none")
    return (weights * ce).sum() / weights.sum().clamp_min(1e-8)
'''

INIT = '''
_AUX = _aux_setup()
_AUX_LAMBDA = _AUX["lambda"]
'''


def patch(weight: str, arm: str, variant: str) -> None:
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
    text = text.replace(anchor, CONSTANTS.replace("%WEIGHT%", weight) + "\n" + anchor, 1)
    marker = "\n\ndef _tokenizer_config() -> SimpleNamespace:"
    text = text.replace(marker, BLOCK + INIT + marker, 1)
    old_attach = """    model = RQVAE(config, in_dim=embeddings.shape[1]).to(device)
    if XAVIER_INIT:
        initialize_tiger_weights(model)"""
    new_attach = """    model = RQVAE(config, in_dim=embeddings.shape[1]).to(device)
    if XAVIER_INIT:
        initialize_tiger_weights(model)
    model.aux = _AuxHead(in_dim=CODEBOOK_DIM).to(device)"""
    assert old_attach in text
    text = text.replace(old_attach, new_attach, 1)
    old_call = """            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )"""
    new_call = """            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )
            aux_loss = aux_l2_branch(
                residuals[0][: source_ids.shape[0]], source_ids, target_ids, raw_module.aux
            )"""
    assert old_call in text
    text = text.replace(old_call, new_call, 1)
    old_backward = """        if epoch_weight > 0.0:
            (epoch_weight * behavior_loss).backward()"""
    new_backward = """        if epoch_weight > 0.0:
            ((epoch_weight * behavior_loss) + (_AUX_LAMBDA * aux_loss)).backward()"""
    assert old_backward in text
    text = text.replace(old_backward, new_backward, 1)
    old_save = """        final_state = {
            name: value.detach().cpu().clone()
            for name, value in raw_module.state_dict().items()
        }"""
    new_save = """        final_state = {
            name: value.detach().cpu().clone()
            for name, value in raw_module.state_dict().items()
            if not name.startswith("aux.")
        }"""
    assert old_save in text
    text = text.replace(old_save, new_save, 1)
    old_torch_save = """        torch.save(
            {
                "state_dict": final_state,
                "epoch": EPOCHS,
                "collision": final_collision,
                "selection": "final_epoch",
            },
            CHECKPOINT,
        )"""
    new_torch_save = old_torch_save + """
        torch.save(raw_module.aux.state_dict(), CHECKPOINT.parent / "aux_head.pth")"""
    assert old_torch_save in text
    text = text.replace(old_torch_save, new_torch_save, 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))


if __name__ == "__main__":
    patch("w_curv", "TIGER_2018_auxC_rq", "AUXCURV")
    patch("w_cooc", "TIGER_2018_auxM_rq", "AUXCOOC")
