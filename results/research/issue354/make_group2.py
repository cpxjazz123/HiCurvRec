"""Issue #354 group 2: build TIGER_2018_cost_rq from the frozen baseline (run after archiving group 1)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "stage2_RQ-VAE/baseline/TIGER_2018_beh_rq"
TREE = REPO / "stage2_RQ-VAE/TIGER_2018_cost_rq"
STAGING = REPO / "results/research/issue354/staging"


def main() -> int:
    assert not TREE.exists(), "cost tree already exists"
    shutil.copytree(BASE, TREE, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(STAGING / "cost.py", TREE / "cost.py")
    trainer = TREE / "train_rqvae.py"
    s = trainer.read_text()
    s = s.replace('ARM_NAME = "TIGER_2018_beh_rq"', 'ARM_NAME = "TIGER_2018_cost_rq"')
    s = s.replace('from curvature_pairs import curvature_guided_pairs',
                  'from curvature_pairs import curvature_guided_pairs\nfrom cost import CostAux')
    s = s.replace('''    raw_module = model.module if isinstance(model, DDP) else model
    with torch.no_grad():''',
'''    raw_module = model.module if isinstance(model, DDP) else model
    # Issue #354 group 2 (CoST-style): the quantisation-fidelity contrast between z and its quantised vector
    cost_aux = CostAux(REPO_ROOT, ARM_NAME, all_embeddings, device, world_size, rank)
    with torch.no_grad():''')
    s = s.replace('''        if epoch_weight > 0.0:
            (epoch_weight * behavior_loss).backward()
        if GRADIENT_CLIP_NORM > 0:''',
'''        if epoch_weight > 0.0:
            (epoch_weight * behavior_loss).backward()
        cost_stats = cost_aux.step(raw_module, epoch_weight)
        if GRADIENT_CLIP_NORM > 0:''')
    trainer.write_text(s)
    print("built", TREE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
