"""Issue #327: the seed-43 replicate trees differ only in the negatives eligibility."""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]


def test_seed_and_arm():
    for arm, variant in (("TIGER_2018_sibS2_rq", "SIBSIB2"),
                         ("TIGER_2018_sibC2_rq", "SIBCTRL2")):
        text = (REPO / "stage2_RQ-VAE" / arm / "train_rqvae.py").read_text()
        assert f'ARM_NAME = "{arm}"' in text
        assert f'ARM_VARIANT = "{variant}"' in text
        assert re.search(r"^SEED\s+= 43$", text, re.MULTILINE)


def test_negatives_switch():
    sibS = (REPO / "stage2_RQ-VAE" / "TIGER_2018_sibS2_rq" / "train_rqvae.py").read_text()
    sibC = (REPO / "stage2_RQ-VAE" / "TIGER_2018_sibC2_rq" / "train_rqvae.py").read_text()
    assert 'BRANCH_NEGATIVES = "negatives_sibling"' in sibS
    assert 'BRANCH_NEGATIVES = "negatives_control"' in sibC


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
