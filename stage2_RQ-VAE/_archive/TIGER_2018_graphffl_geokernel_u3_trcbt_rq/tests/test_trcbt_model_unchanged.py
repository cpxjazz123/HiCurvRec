"""Issue #1042: model files are byte-identical to the frozen Phase 1 copy."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = ("__init__.py", "layers.py", "model.py", "utils.py")


def test_all_twenty_model_files_identical():
    source = ROOT / "stage2_RQ-VAE" / "graphcoord" / "TIGER_2018_graphrecip_rq" / "model"
    for m in ("m3", "ffl", "wedge", "m4", "recip"):
        tree = ROOT / "stage2_RQ-VAE" / f"TIGER_2018_graph{m}_geokernel_u3_trcbt_rq" / "model"
        for rel in MODEL:
            assert (tree / rel).read_bytes() == (source / rel).read_bytes(), (m, rel)
