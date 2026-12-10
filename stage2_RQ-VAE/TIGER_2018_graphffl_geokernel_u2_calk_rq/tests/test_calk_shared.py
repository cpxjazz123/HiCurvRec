"""Issue #1039: the five CALK copies share one core, constants and no branches."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TREES = [ROOT / "stage2_RQ-VAE" / f"TIGER_2018_graph{m}_geokernel_u2_calk_rq"
         for m in ("m3", "ffl", "wedge", "m4", "recip")]


def test_shared_sha_and_constants():
    shas = {hashlib.sha256((tree / "calk.py").read_bytes()).hexdigest() for tree in TREES}
    assert len(shas) == 1, shas
    source = (TREES[0] / "calk.py").read_text()
    for token in ("C0 = 1.0", "GAMMA = 0.5", "Z_CLIP = 2.5", "W_MIN = 0.5", "W_MAX = 2.0"):
        assert token in source, token


def test_no_motif_or_previous_mechanism_tokens():
    source = (TREES[0] / "calk.py").read_text().lower()
    for token in ("m3", "ffl", "wedge", "m4", "recip", "v23", "u1", "forman",
                  "ollivier", "jaccard", "triangle"):
        assert token not in source, token
