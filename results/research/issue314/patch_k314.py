"""Issue #314: the stop-gradient ablation of the conditional-L2 aux branch."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path("/fs04/ar57/wenyu/GeneRec")
BASE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxC_rq"


def patch(arm: str, variant: str) -> None:
    target = REPO / "stage2_RQ-VAE" / arm
    if target.exists():
        shutil.rmtree(target)
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "--exclude", "logs",
                    str(BASE) + "/", str(target) + "/"], check=True)
    path = target / "train_rqvae.py"
    text = path.read_text()
    assert 'ARM_NAME = "TIGER_2018_auxC_rq"' in text
    text = text.replace('ARM_NAME = "TIGER_2018_auxC_rq"', f'ARM_NAME = "{arm}"', 1)
    text = text.replace('ARM_VARIANT = "AUXCURV"', f'ARM_VARIANT = "{variant}"', 1)
    old_head = '''def aux_l2_branch(h_anchor, source_ids, target_ids, head):
    """Conditional L2 CE over the legal L2 codes of the given L1, per-sample weighted."""
    keys = (source_ids.detach().cpu().to(torch.int64) * AUX_ITEMS'''
    new_head = '''def aux_l2_branch(h_anchor, source_ids, target_ids, head):
    """Conditional L2 CE over the legal L2 codes of the given L1, per-sample weighted.

    Issue #314: the auxiliary input is detached -- the head trains, the encoder does not.
    """
    h_anchor = h_anchor.detach()
    keys = (source_ids.detach().cpu().to(torch.int64) * AUX_ITEMS'''
    assert old_head in text
    text = text.replace(old_head, new_head, 1)
    old_record = '''                    raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                )'''
    new_record = '''                    raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                )
                if epoch in (400, 500, 520, 550):
                    _snapshot = {name: value.detach().cpu().clone()
                                 for name, value in raw_module.state_dict().items()
                                 if not name.startswith("aux.")}
                    torch.save({"state_dict": _snapshot, "epoch": epoch},
                               CHECKPOINT.parent / ("rqvae_epoch%d.pth" % epoch))'''
    assert old_record in text
    text = text.replace(old_record, new_record, 1)
    path.write_text(text)
    print("patched", path.relative_to(REPO))


if __name__ == "__main__":
    patch("TIGER_2018_auxS_rq", "AUXSTOP")
