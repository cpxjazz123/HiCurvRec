"""Issue #1039: the frozen Phase 1 target path and bytes are unchanged."""
import hashlib
import importlib.util
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
MOTIF = TREE.name.split("graph")[1].split("_")[0]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_target_path_and_bytes_are_the_phase1_target():
    sys.path.insert(0, str(TREE))
    try:
        trainer = _load("calk_trainer_check", TREE / "train_rqvae.py")
        motif_mod = _load("calk_motif_check", TREE / f"graph{MOTIF}.py")
    finally:
        sys.path.pop(0)
    targets = [value for key, value in vars(trainer).items()
               if key.endswith("_TARGET") and str(value).endswith(".npz")]
    assert len(targets) == 1, targets
    expected = ROOT.joinpath(*motif_mod.TARGET_REL).resolve()
    assert Path(targets[0]).resolve() == expected
    assert Path(targets[0]).is_file()
    source_tree = ROOT / "stage2_RQ-VAE" / "graphcoord" / f"TIGER_2018_graph{MOTIF}_rq"
    assert (TREE / f"graph{MOTIF}.py").read_bytes() == (source_tree / f"graph{MOTIF}.py").read_bytes()
    assert _sha(targets[0]) == _sha(expected)
    assert not list((ROOT / "results" / "research" / "issue1039").glob("*target*.npz"))
