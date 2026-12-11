import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
SOURCE = ROOT / "stage2_RQ-VAE" / "graphcoord" / "TIGER_2018_graph__MOTIF___rq"
MODEL = ("__init__.py", "layers.py", "model.py", "utils.py")


def test_model_files_byte_identical_to_copy_source():
    for name in MODEL:
        assert (TREE / "model" / name).read_bytes() == (SOURCE / "model" / name).read_bytes(), name


def test_training_entry_differs_only_in_arm_identity():
    source = (SOURCE / "train_rqvae.py").read_text(encoding="utf-8").splitlines()
    candidate = (TREE / "train_rqvae.py").read_text(encoding="utf-8").splitlines()
    assert len(source) == len(candidate)
    for old, new in zip(source, candidate):
        if old != new:
            assert "ARM_NAME" in old or "only the" in old, old
