"""Issue #873: figure files, FIGURE_DATA provenance, and caption-number consistency."""
import json
import re
import struct
from pathlib import Path

import pytest

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
PLOT = REPO / "results/research/issue872/PLOT_DATA_V23.json"
DATA = json.loads((OUT / "FIGURE_DATA.json").read_text())
PLOT_DATA = json.loads(PLOT.read_text())
FIGS = ["fig1_motif_gains", "fig2_level_breakdown", "fig3_overhead_vs_gain", "fig4_external_ranking"]


def test_eight_files_exist_with_magic():
    for name in FIGS:
        pdf = OUT / f"{name}.pdf"
        png = OUT / f"{name}.png"
        assert pdf.stat().st_size > 2_000, pdf
        assert png.stat().st_size > 10_000, png
        assert pdf.read_bytes()[:5] == b"%PDF-", pdf
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", png
        w, h = struct.unpack(">II", png.read_bytes()[16:24])
        assert w > 1_000 and h > 800, (name, w, h)


def test_figure_data_matches_plot_data():
    assert DATA["source"]["sha256"] == __import__("hashlib").sha256(PLOT.read_bytes()).hexdigest()
    assert DATA["source"]["path"] == str(PLOT.relative_to(REPO))
    A, B, C, D = PLOT_DATA["series"]["A"], PLOT_DATA["series"]["B"], PLOT_DATA["series"]["C"], PLOT_DATA["series"]["D"]
    f1, f2, f3, f4 = DATA["fig1"], DATA["fig2"], DATA["fig3"], DATA["fig4"]
    assert f1["motifs"] == [x["motif"] for x in A] == f2["motifs"] == f3["motifs"]
    for gi, g in enumerate(f1["groups"]):
        assert f1["hits"][g] == [x["groups"][gi]["hits"] for x in A], g
    assert f1["delta"] == [x["delta_hits_vs_baseline"] for x in C]
    assert f2["conditional_L2_given_L1"] == [x["conditional_L2_given_L1"] for x in B]
    assert f2["conditional_L3_given_L2"] == [x["conditional_L3_given_L2"] for x in B]
    assert f2["first_loss"] == [x["first_loss"] for x in B]
    assert f2["hits"] == f1["hits"]["K_geo v23"]
    assert f3["total_s"] == [x["total_s"] for x in C]
    assert f3["delta"] == [x["delta_hits_vs_baseline"] for x in C]
    assert f3["kernel_s"] == [x["kernel_s"] for x in C]
    assert f3["svd_s"] == [x["svd_s"] for x in C]
    assert f4["external"] == D["external_arms"]
    assert (f4["base_rq"], f4["v23_mean"], f4["v23_best"]) == (D["base_rq"], D["v23_mean"], D["v23_best"])
    assert f4["external_mean"] == sum(e["hits"] for e in D["external_arms"]) / len(D["external_arms"])
    assert DATA["n_external"] == len(D["external_arms"]) == 21
    assert DATA["n_motifs"] == 5
    # the fig2 stack (first-loss rows + hit rows) must be the same complete test population per motif
    sums = [sum(x.values()) + h for x, h in zip(f2["first_loss"], f2["hits"])]
    assert len(set(sums)) == 1


def _numbers(obj):
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _numbers(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in _numbers(v)]
    return []


def test_captions():
    text = (OUT / "FIGURES_CAPTIONS.tex").read_text()
    assert text.count("\\begin{figure*}") == 4 == text.count("\\end{figure*}")
    labels = re.findall(r"\\label\{(fig:[^}]+)\}", text)
    assert len(labels) == 4 == len(set(labels))
    for name in FIGS:
        assert f"\\includegraphics" in text and f"{name}.pdf" in text
    allowed = _numbers(DATA) + [0.0, 10.0, 1.0, 2.0, 3.0, 4.0]  # 0 extra params; hits@10; L1-L4/Stage-1 labels
    caption_texts = re.findall(r"\\caption\{(.*?)\}\n\\label", text, re.S)
    assert len(caption_texts) == 4
    tokens = re.findall(r"(?<![A-Za-z0-9])[+-]?\d[\d,]*(?:\.\d+)?", "\n".join(caption_texts))
    assert tokens, "captions contain no numbers"
    for tok in tokens:
        val = float(tok.replace(",", ""))
        dec = len(tok.split(".")[1]) if "." in tok else 0
        # a caption number is valid when it is the plotted value at that printed precision
        assert any(abs(round(a, dec) - val) <= 1e-9 for a in allowed), tok
    # per-figure key numbers are present
    caps = text.split("\\begin{figure*}")[1:]
    for v in DATA["fig1"]["hits"]["K_geo v23"]:
        assert f"{v:,}" in caps[0]
    assert f"{DATA['n_external']}" in caps[3]
    assert f"{DATA['fig4']['v23_mean']:.2f}" in caps[3]
    assert f"{DATA['fig4']['v23_best']:,}" in caps[3]
    assert f"{DATA['fig4']['base_rq']:,}" in caps[3]
