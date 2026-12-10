"""Issue #1046: target, loss and SID export stay on the frozen Phase 1 paths."""
import hashlib
import importlib.util
import re
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
MOTIF = TREE.name.split("graph")[1].split("_")[0]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_target_loss_and_export_unchanged():
    source = (TREE / "train_rqvae.py").read_text()
    match = re.search(r"(\w+_TARGET) = REPO_ROOT\.joinpath\(\*G\w+\.TARGET_REL\)", source)
    assert match, "frozen target constant not found"
    assert source.count("graph_coordinate_loss(") >= 3
    assert 'OUTPUT_SID = RESULT_DIR / "sids_for_hgrec.npy"' in source
    sys.path.insert(0, str(TREE))
    try:
        spec = importlib.util.spec_from_file_location("caci_trainer_check", TREE / "train_rqvae.py")
        trainer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trainer)
        motif_mod = importlib.import_module("graph" + MOTIF)
    finally:
        sys.path.pop(0)
    expected = ROOT.joinpath(*motif_mod.TARGET_REL).resolve()
    actual = Path(getattr(trainer, match.group(1))).resolve()
    assert actual == expected
    assert _sha(actual) == _sha(expected)
