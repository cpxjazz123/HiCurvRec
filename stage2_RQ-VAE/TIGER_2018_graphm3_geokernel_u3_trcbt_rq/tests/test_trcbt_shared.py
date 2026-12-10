"""Issue #1042: five TR-CBT copies share one core and constants."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TREES = [ROOT / "stage2_RQ-VAE" / f"TIGER_2018_graph{m}_geokernel_u3_trcbt_rq"
         for m in ("m3", "ffl", "wedge", "m4", "recip")]


def test_shared_sha_and_constants():
    shas = {hashlib.sha256((tree / "trcbt.py").read_bytes()).hexdigest() for tree in TREES}
    assert len(shas) == 1, shas
    source = (TREES[0] / "trcbt.py").read_text()
    for token in ("C0 = 1.0", "GAMMA = 1.0", "L_MAX = 0.15", "EPS = 1e-12"):
        assert token in source, token


def test_no_motif_tokens():
    source = (TREES[0] / "trcbt.py").read_text().lower()
    for token in ("m3", "ffl", "wedge", "m4", "recip", "v23", "u1", "u2"):
        assert token not in source, token
