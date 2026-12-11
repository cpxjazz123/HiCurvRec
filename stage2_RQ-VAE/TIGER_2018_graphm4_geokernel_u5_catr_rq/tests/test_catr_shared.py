import hashlib
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import catr  # noqa: E402

FORBIDDEN = ("graph", "motif", "m3", "ffl", "wedge", "recip", "v23", "caci", "u1", "u2", "u3", "u4")


def test_five_trees_share_one_catr():
    paths = sorted(ROOT.glob("stage2_RQ-VAE/*_geokernel_u5_catr_rq/catr.py"))
    assert len(paths) == 5, paths
    digests = {hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    assert len(digests) == 1
    assert catr.C0 == 1.0 and catr.GAMMA == 1.0 and catr.LAMBDA == 0.5 and catr.K == 20


def test_catr_has_no_motif_or_legacy_constants():
    source = (TREE / "catr.py").read_text(encoding="utf-8").lower()
    hits = [token for token in FORBIDDEN if token in source]
    assert hits == [], hits
