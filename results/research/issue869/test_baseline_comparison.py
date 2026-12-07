"""Issue #869: parse the comparison table and re-open every referenced test_final.json."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
DATA = json.loads((OUT / "BASELINE_COMPARISON_V23.json").read_text())
TABLES = json.loads((REPO / "results/research/issue857/MAIN_TABLES.json").read_text())["arms"]
V23_ARMS = {v["arm"]: v["stage3"]["hits"] for v in TABLES.values()}


def tex_rows():
    rows = []
    for line in (OUT / "LATEX_BASELINE_COMPARISON_TABLE.tex").read_text().splitlines():
        if line.count("&") == 10 and not line.lstrip().startswith(("%", "Method")):
            rows.append([c.strip().rstrip("\\").strip() for c in line.split("&")])
    return rows


def test_rows_match_artifacts():
    rows = tex_rows()
    assert len(rows) == len(DATA["entries"]) == 27
    by_arm = {e["arm"]: e for e in DATA["entries"]}
    for c in rows:
        arm = c[1].replace("\\texttt{", "").replace("}", "")
        e = by_arm[arm]
        assert c[0] == e["method"]
        assert c[2] == e["generation"]
        tf = json.loads((REPO / e["test_final"]).read_text())
        cfg = tf["stage3_input_config"]
        assert tf["n_eval"] == 24772 and cfg["num_epochs"] == 150
        assert tf["stage3_completed_epochs"] == 150
        assert int(c[3]) == round(tf["test_recall@10"] * tf["n_eval"])
        assert abs(float(c[4]) - tf["test_recall@10"]) <= 5e-7
        assert abs(float(c[5]) - tf["test_recall@5"]) <= 5e-7
        assert abs(float(c[6]) - tf["test_ndcg@10"]) <= 5e-7
        assert abs(float(c[7]) - tf["test_ndcg@5"]) <= 5e-7
        close = lambda got, want, tol: abs(got - want) <= tol
        assert close(float(c[8]), e["delta_vs_base_rq"], 0.51)
        assert close(float(c[9]), e["delta_vs_v23_best"], 0.51)
        assert close(float(c[10]), e["delta_vs_v23_mean"], 0.051)


def test_archived_fields_match_ledger():
    for e in DATA["entries"]:
        if e["archived_generation"] is None:
            continue
        tf = json.loads((REPO / e["archived_test_final"]).read_text())
        assert round(tf["test_recall@10"] * tf["n_eval"]) == e["archived_hits"]
        assert tf["stage3_completed_epochs"] == 150 and tf["n_eval"] == 24772


def test_v23_rows_match_paper_tables():
    for e in DATA["entries"]:
        if e["arm"] in V23_ARMS:
            assert e["hits"] == V23_ARMS[e["arm"]], e["arm"]
    base = next(e for e in DATA["entries"] if e["method"] == "base_rq")
    assert base["hits"] == 2093
    assert DATA["v23_best_hits"] == max(V23_ARMS.values())


def completed_generations(arm):
    root = REPO / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments"
    out = []
    for tf in sorted(root.glob("*/test_final.json")):
        d = json.loads(tf.read_text())
        cfg = d.get("stage3_input_config", {})
        if (d.get("n_eval") == 24772 and cfg.get("num_epochs") == 150
                and d.get("stage3_completed_epochs") == 150):
            out.append(tf)
    return out


def test_roster_is_every_completed_external_arm():
    """Every canonical external reproduction tree with a completed protocol run must be a row."""
    expected = set()
    excluded = {e["arm"]: e["reason"] for e in DATA["roster"]["excluded"]}
    for tree in sorted((REPO / "stage2_RQ-VAE/reproduce").iterdir()):
        if not tree.is_dir():
            continue
        if completed_generations(tree.name):
            expected.add(tree.name)
        else:
            assert tree.name in excluded, f"silently dropped reproduction arm {tree.name}"
    table_arms = {e["arm"] for e in DATA["entries"]}
    external = {e["arm"] for e in DATA["entries"] if e["group"] == "external"}
    assert external == expected
    assert "TIGER_2018_base_rq" in table_arms
    assert {e["arm"] for e in DATA["entries"] if e["group"] == "k_geo_v23"} == set(V23_ARMS)
    assert len(table_arms) == len(DATA["entries"])  # one row per arm
    assert DATA["roster"]["external_arms"] == len(expected)
    assert excluded == {a: r for a, r in excluded.items()}  # reason recorded, non-empty
    for reason in excluded.values():
        assert reason
