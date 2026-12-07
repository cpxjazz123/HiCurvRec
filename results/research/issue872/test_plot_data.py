"""Issue #872: every number in PLOT_DATA_V23.json must match the four frozen sources."""
import hashlib
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DATA = json.loads((OUT / "PLOT_DATA_V23.json").read_text())
MAIN = json.loads((REPO / "results/research/issue857/MAIN_TABLES.json").read_text())
OVER = json.loads((REPO / "results/research/issue865/OVERHEAD_TABLE.json").read_text())
PROV = json.loads((REPO / "results/research/issue868/REFERENCE_PROVENANCE_V23.json").read_text())
CMP = json.loads((REPO / "results/research/issue869/BASELINE_COMPARISON_V23.json").read_text())
MOTIFS = [("wedge", "graphwedge"), ("m4", "graphm4"), ("m3", "graphm3"),
          ("recip", "graphrecip"), ("ffl", "graphffl")]


def test_source_hashes():
    assert set(DATA["sources"]) == {"issue857", "issue865", "issue868", "issue869"}
    for rec in DATA["sources"].values():
        assert hashlib.sha256((REPO / rec["path"]).read_bytes()).hexdigest() == rec["sha256"]
    assert re.fullmatch(r"[0-9a-f]{40}", DATA["repo_sha"])


def test_series_a():
    refs = {(r["motif"], r["key"]): r for r in PROV["references"]}
    assert [m for m, _ in MOTIFS] == [x["motif"] for x in DATA["series"]["A"]]
    for item, (motif, key) in zip(DATA["series"]["A"], MOTIFS):
        arm = MAIN["arms"][key]
        st3, b = arm["stage3"], arm["baseline"]
        groups = {g["group"]: g for g in item["groups"]}
        assert set(groups) == {"K_geo v23", "frozen Euclidean baseline", "Stage-1", "base_rq"}
        assert item["arm"] == arm["arm"]
        v23 = groups["K_geo v23"]
        assert v23["hits"] == st3["hits"]
        assert v23["recall_at_10"] == st3["recall_at_10"]
        assert v23["ndcg_at_10"] == st3["test_final_ndcg@10"]
        base = groups["frozen Euclidean baseline"]
        assert base["hits"] == b["mean"]
        assert base["seeds"] == b["seeds"]
        assert "recall_at_10" not in b and "ndcg_at_10" not in b
        assert base["recall_at_10"] is None and base["ndcg_at_10"] is None
        s1 = groups["Stage-1"]
        assert s1["hits"] == arm["stage1"]["hits"]
        assert "recall_at_10" not in arm["stage1"]
        assert s1["recall_at_10"] is None and s1["ndcg_at_10"] is None
        br = groups["base_rq"]
        assert br["hits"] == arm["references"]["base_rq"]["hits"]
        ref = refs[(motif, "base_rq")]
        assert br["recall_at_10"] == ref["recall_at_10"]
        assert "ndcg" not in ref
        assert br["ndcg_at_10"] is None


def test_series_b():
    assert [m for m, _ in MOTIFS] == [x["motif"] for x in DATA["series"]["B"]]
    for item, (_, key) in zip(DATA["series"]["B"], MOTIFS):
        st3 = MAIN["arms"][key]["stage3"]
        assert item["conditional_L2_given_L1"] == st3["conditional_L2_given_L1"]
        assert item["conditional_L3_given_L2"] == st3["conditional_L3_given_L2"]
        assert item["first_loss"] == st3["first_loss"]


def test_series_c():
    assert [m for m, _ in MOTIFS] == [x["motif"] for x in DATA["series"]["C"]]
    for item, (motif, key) in zip(DATA["series"]["C"], MOTIFS):
        bench = OVER["benchmark"][motif]
        arm = MAIN["arms"][key]
        assert item["kernel_s"] == bench["t_kernel_s"]
        assert item["svd_s"] == bench["t_target_s"]
        assert item["total_s"] == bench["t_total_s"]
        assert item["zero_curvature_s"] == bench["t_euclid_s"]
        assert item["edges"] == bench["edges"]
        assert item["valid_items"] == bench["valid"]
        assert item["hits"] == arm["stage3"]["hits"]
        assert item["delta_hits_vs_baseline"] == arm["baseline"]["delta_hits"]


def test_series_d():
    entries = CMP["entries"]
    d = DATA["series"]["D"]
    assert d["base_rq"] == CMP["base_rq_hits"]
    assert d["v23_mean"] == CMP["v23_mean_hits"]
    assert d["v23_best"] == CMP["v23_best_hits"]
    v23_src = [e for e in entries if e["group"] == "k_geo_v23"]
    assert [(x["method"], x["arm"], x["hits"]) for x in d["v23_arms"]] == \
           [(e["method"], e["arm"], e["hits"]) for e in v23_src]
    external_src = sorted((e for e in entries if e["group"] == "external"),
                          key=lambda e: e["hits"], reverse=True)
    assert len(d["external_arms"]) == len(external_src) == 21
    assert [(x["method"], x["arm"], x["hits"]) for x in d["external_arms"]] == \
           [(e["method"], e["arm"], e["hits"]) for e in external_src]
    hits = [x["hits"] for x in d["external_arms"]]
    assert hits == sorted(hits, reverse=True)


def test_summary_matches_headline_numbers():
    text = (OUT / "EXECUTIVE_SUMMARY_V23.md").read_text()
    d = DATA["series"]["D"]
    for expected in ("2,372.80", "2,497", "2,093", "1,286", "2,422", "1,940.24",
                     "+279.80", "+404", "27", "60/60"):
        assert expected in text, expected
    assert f"{d['v23_mean']:.2f}" == "2372.80"
    for item in DATA["series"]["A"]:
        assert str(item["groups"][0]["hits"]) in text
    assert text.count("\n|") >= 15
