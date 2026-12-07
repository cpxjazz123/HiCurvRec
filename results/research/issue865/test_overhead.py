"""Issue #865: parse the overhead tables and check every number against the measurement JSONs."""
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
TEX = OUT / "LATEX_OVERHEAD_TABLE.tex"
DATA = json.loads((OUT / "OVERHEAD_TABLE.json").read_text())
MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]


def rows():
    out = []
    for line in TEX.read_text().splitlines():
        if line.count("&") == 7:
            out.append([c.strip().rstrip("\\").strip() for c in line.split("&")])
    return out


def test_benchmark_rows_match_json():
    seen = 0
    for c in rows():
        motif = c[0]
        if motif not in MOTIFS:
            continue
        seen += 1
        b = DATA["benchmark"][motif]
        assert int(c[1]) == b["edges"]
        for idx, key in ((2, "t_kernel_s"), (3, "t_target_s"), (4, "t_total_s"),
                         (5, "t_euclid_s"), (6, "relative_increment")):
            assert abs(float(c[idx]) - b[key]) <= 5e-4, (motif, key)
        assert abs(float(c[7]) - b["peak_rss_mb_after_target"]) <= 0.051
    assert seen == 5


def test_parameter_table_and_invariants():
    text = TEX.read_text()
    assert f"{DATA['stage2_model_total_params']}" in text
    assert f"{DATA['extra_readout_params']}" in text
    assert f"{DATA['stage3_non_embedding_params']}" in text
    assert "Kernel parameters & 0" in text
    assert DATA["kernel_extra_parameters"] == 0
    for v in DATA["stage3"].values():
        assert v["total"] == v["embedding"] + v["non_embedding"]
    assert len({v["non_embedding"] for v in DATA["stage3"].values()}) == 1


def test_rqvae_models_identical():
    totals = set()
    counts = set()
    for line in (OUT / "MODEL_PARAMS.log").read_text().splitlines():
        if re.match(r"^\d+ \{", line):
            totals.add(int(line.split()[0]))
            counts.add(int(line.split()[-1]))
    assert totals == {DATA["stage2_model_total_params"]}, totals
    assert len(counts) == 1
    assert len(DATA["models"]) == 6  # five arms + the graphcoord source baseline
