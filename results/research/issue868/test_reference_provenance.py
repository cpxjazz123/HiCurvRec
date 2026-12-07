"""Issue #868: parse the provenance tables and re-check every artifact (read-only)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DATA = json.loads((OUT / "REFERENCE_PROVENANCE_V23.json").read_text())
TABLES = json.loads((REPO / "results/research/issue857/MAIN_TABLES.json").read_text())["arms"]
LEDGER = json.loads((REPO / "results/research/issue139/r2_ledger.json").read_text())
MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]


def md_rows():
    rows = []
    for line in (OUT / "REFERENCE_PROVENANCE_V23.md").read_text().splitlines():
        if line.startswith("| ") and not line.startswith("| motif"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 12:
                rows.append(cells)
    return rows


def test_rows_reexecute_every_artifact():
    rows = md_rows()
    assert len(rows) == len(DATA["references"]) == 60
    for c in rows:
        motif, role, key, issue, arm, gen = c[0], c[1], c[2].strip("`"), c[3], c[4].strip("`"), c[5].strip("`")
        hits, recall, sid12, r2, tf_path, verified = int(c[6]), float(c[7]), c[8].strip("`"), c[9], c[10].strip("`"), c[11]
        assert verified == "yes"
        tf = json.loads((REPO / tf_path).read_text())
        assert round(tf["test_recall@10"] * tf["n_eval"]) == hits, key
        assert abs(tf["test_recall@10"] - recall) <= 5e-9
        assert tf["sid_sha256"][:12] == sid12, key
        if r2 != "n/a":
            assert r2 in LEDGER and LEDGER[r2]["arm"] == arm
            assert sid12 in str(LEDGER[r2]["key"])


def test_json_rows_match_md():
    a = sorted((r["motif"], r["key"], r["hits"], round(r["recall_at_10"], 8)) for r in DATA["references"])
    b = sorted((c[0], c[2].strip("`"), int(c[6]), round(float(c[7]), 8)) for c in md_rows())
    assert a == b


def test_main_table_crosscheck():
    assert len(DATA["main_table_crosscheck"]) == 5
    for motif in MOTIFS:
        t = TABLES[{"wedge": "graphwedge", "m4": "graphm4", "m3": "graphm3",
                    "recip": "graphrecip", "ffl": "graphffl"}[motif]]
        row = next(x for x in DATA["main_table_crosscheck"] if x["motif"] == motif)
        assert row["baseline"] == t["baseline"]["hits"]
        assert row["stage1"] == t["stage1"]["hits"]
        assert row["best"] == t["best_historical"]["hits"]
        assert row["base_rq"] == t["references"]["base_rq"]["hits"]
        assert row["r2_163"] == t["references"]["r2_163_graphcoord"]["hits"]
        assert row["r2_123"] == t["references"]["r2_123_beh"]["hits"]
