"""Issue #858: parse the rendered LaTeX tables and check every number against the JSONs."""
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P857 = REPO / "results/research/issue857"
P855 = REPO / "results/research/issue855"
LABEL = {"Wedge": "graphwedge", "M4": "graphm4", "M3": "graphm3",
         "Recip.": "graphrecip", "FFL": "graphffl"}
MOTIFS = ["graphwedge", "graphm4", "graphm3", "graphrecip", "graphffl"]


def data_rows(name):
    rows = []
    for line in (OUT / name).read_text().splitlines():
        if "&" not in line or line.lstrip().startswith(("%", "Motif", "Issue")):
            continue
        cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
        if cells and cells[0] in LABEL:
            rows.append((LABEL[cells[0]], cells))
    return rows


def num(cell):
    return float(re.sub(r"[^0-9eE+\-.]", "", cell))


def close(got, want, tol):
    assert abs(got - want) <= tol, f"{got} vs {want} (tol {tol})"


def main_table():
    t = json.loads((P857 / "MAIN_TABLES.json").read_text())["arms"]
    rows = data_rows("LATEX_MAIN_TABLE.tex")
    assert len(rows) == 5
    for motif, c in rows:
        assert len(c) == 16, (motif, len(c))
        e = t[motif]
        b = e["baseline"]
        base = b["mean"] if b["seeds"] else b["hits"]
        close(num(c[1]), base, 0.005)
        close(num(c[2]), b["delta_hits"], 0.005)
        close(num(c[3]), e["stage1"]["hits"], 0.5)
        close(num(c[4]), e["stage1"]["delta_hits"], 0.5)
        for idx, key in ((5, "base_rq"), (7, "r2_163_graphcoord"), (9, "r2_123_beh")):
            close(num(c[idx]), e["references"][key]["hits"], 0.5)
            close(num(c[idx + 1]), e["references"][key]["delta_hits"], 0.5)
        close(num(c[11]), e["stage3"]["hits"], 0.5)
        close(num(c[12]), e["stage3"]["recall_at_10"], 5e-7)
        close(num(c[13]), e["stage3"]["test_final_recall@5"], 5e-7)
        close(num(c[14]), e["stage3"]["test_final_ndcg@10"], 5e-7)
        base_key = {"graphwedge": "baseline_ref_501", "graphm4": "m4_495_baseline",
                    "graphm3": "baseline_seed_a_653", "graphrecip": "baseline_seed_a_719",
                    "graphffl": "ffl_700_r1"}[motif]
        gained, lost = [int(x) for x in c[15].split("/")]
        assert gained == e["paired"][base_key]["gained_rows"]
        assert lost == e["paired"][base_key]["lost_rows"]


def stage2_table():
    t = json.loads((P857 / "MAIN_TABLES.json").read_text())["arms"]
    gate_log = {"graphwedge": ("836", "C3_GATE.log"), "graphm4": ("828", "C3_SID_QUALITY.log"),
                "graphm3": ("840", "C3_GATE.log"), "graphrecip": ("844", "C3_GATE.log"),
                "graphffl": ("848", "C3_GATE.log")}
    gates = {}
    for motif, (issue, name) in gate_log.items():
        for line in (REPO / f"results/research/issue{issue}/{name}").read_text().splitlines():
            if line.strip().startswith("{"):
                gates[motif] = json.loads(line)
                break
    rows = data_rows("LATEX_STAGE2_DIAGNOSTICS.tex")
    assert len(rows) == 5
    for motif, c in rows:
        assert len(c) == 11, (motif, len(c))
        s = t[motif]["stage2"]
        g = gates[motif]
        close(num(c[1]), s["l1_hard_er"], 5e-4)
        close(num(c[2]), s["l1_collision"], 5e-5)
        close(num(c[3]), s["l2_collision"], 5e-5)
        close(num(c[4]), s["l3_collision"], 5e-5)
        occ = [int(x) for x in c[5].split("/")]
        assert occ == s["occupancy"], (occ, s["occupancy"])
        close(num(c[6]), s["positive_hit_rate"], 5e-6)
        close(num(c[7]), s["negative_hit_probability"], 5e-6)
        close(num(c[8]), s["conditional_enrichment_bits"], 5e-4)
        assert ("allow" in c[9]) == bool(g["allow"])
        assert ("warn" in c[9]) == bool(g.get("warnings"))
        c10 = c[10].replace("\\_", "_")
        assert t[motif]["r2"] in c10 and t[motif]["stage4_audit"] in c10


def formula_block():
    params = json.loads((P857 / "FORMULA_PARAMS.json").read_text())
    verify = json.loads((P855 / "VERIFY_V23.json").read_text())["motifs"]
    param_rows, verify_rows = [], []
    for motif, c in data_rows("LATEX_FORMULA_BLOCK.tex"):
        (param_rows if len(c) == 8 else verify_rows).append((motif, c))
    assert len(param_rows) == 5 and len(verify_rows) == 5
    for motif, c in param_rows:
        p = params[motif]
        assert c[1] == p["tree_norm"]
        cs = [float(x) for x in re.findall(r"-?\d+\.\d+", c[2])]
        assert len(cs) == 4
        for got, want in zip(cs, p["curvatures"]):
            close(got, want, 5e-5)
        close(num(c[3]), p["gain"], 5e-7)
        close(num(c[4]), p["alpha"], 5e-5)
        close(num(c[5]), p["gate"], 5e-5)
        close(num(c[6]), p["w"], 5e-5)
        aw, nw, lw = [float(x) for x in c[7].split("/")]
        close(aw, p["abs_weight"], 5e-5)
        close(nw, p["norm_weight"], 0.05)
        close(lw, p["local_weight"], 5e-5)
    short = {"graphwedge": "wedge", "graphm4": "m4", "graphm3": "m3",
             "graphrecip": "recip", "graphffl": "ffl"}
    for motif, c in verify_rows:
        v = verify[short[motif]]
        assert len(c) == 6, (motif, len(c))
        close(num(c[1]), v["weights_vs_tree_max_abs"], 1e-12)
        close(num(c[2]), v["kernel_distribution_vs_identity_max_abs"], 1e-12)
        close(num(c[3]), v["procrustes_vs_frozen"], 5e-10)
        close(num(c[4]), v["coords_max_abs_diff_vs_frozen"], 5e-9)
        assert c[5] == "True"


def refutation_table():
    hyps = []
    for issue in ("830", "834", "839", "849", "853"):
        d = json.loads((REPO / f"results/research/issue{issue}/HYPOTHESES.json").read_text())
        for key, val in d.items():
            if isinstance(val, dict) and "result" in val:
                hyps.append((issue, key, val["result"]))
    rows = []
    for line in (OUT / "LATEX_REFUTATION_MATRIX.tex").read_text().splitlines():
        if line.startswith("\\#"):
            cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
            rows.append(cells)
    assert len(rows) == len(hyps), (len(rows), len(hyps))
    seen = set()
    for c in rows:
        issue = c[0].replace("\\#", "").strip()
        key = c[1].replace("\\_", "_")
        result = c[2].replace("\\_", "_")
        assert len(c[3]) > 0
        seen.add((issue, key, result))
    for issue, key, result in hyps:
        assert (issue, key, result) in seen, (issue, key, result)


def test_main_table():
    main_table()


def test_stage2_table():
    stage2_table()


def test_formula_block():
    formula_block()


def test_refutation_table():
    refutation_table()
