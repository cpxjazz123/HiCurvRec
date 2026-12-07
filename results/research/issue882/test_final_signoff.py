"""Issue #882: every sign-off milestone must re-match the frozen source evidence."""
import hashlib
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P = lambda rel: REPO / rel
SIGN = json.loads((OUT / "FINAL_SIGNOFF_V23.json").read_text())
ORDER = [("wedge", "graphwedge"), ("m4", "graphm4"), ("m3", "graphm3"),
         ("recip", "graphrecip"), ("ffl", "graphffl")]


def test_signoff_shape():
    assert SIGN["schema"] == "genrec.issue882.final_signoff/1"
    assert re.fullmatch(r"[0-9a-f]{40}", SIGN["repo_sha"])
    assert SIGN["final_signoff_pass"] is True
    ids = [m["id"] for m in SIGN["milestones"]]
    assert ids == ["five_motif_full_chain", "shared_operator", "refutations",
                   "paper_and_figures", "ae_one_command", "compliance_release"]
    assert all(m["status"] == "PASS" for m in SIGN["milestones"])


def test_five_motif_chain():
    tables = json.loads(P("results/research/issue857/MAIN_TABLES.json").read_text())
    index = json.loads(P("results/research/issue859/FINAL_AUDIT_INDEX.json").read_text())
    ver = json.loads(P("results/research/issue855/VERIFY_V23.json").read_text())
    hits = [tables["arms"][k]["stage3"]["hits"] for _, k in ORDER]
    assert hits == [2497, 2372, 2414, 2289, 2292]
    assert [index["arms"][k]["r2"] for _, k in ORDER] == ["428", "425", "431", "432", "433"]
    assert all(ver["ledger_crosscheck"][k]["stage4_verdict_pass"] for _, k in ORDER)
    assert ver["ledger_overall"] == "PASS"
    m = next(x for x in SIGN["milestones"] if x["id"] == "five_motif_full_chain")
    assert list(m["values"]["hits"].values()) == hits


def test_shared_operator():
    ver = json.loads(P("results/research/issue855/VERIFY_V23.json").read_text())
    for motif in ("wedge", "m4", "m3", "recip", "ffl"):
        assert ver["motifs"][motif]["weights_vs_tree_max_abs"] == 0.0
        assert ver["motifs"][motif]["kernel_distribution_vs_identity_max_abs"] == 0.0
        assert ver["motifs"][motif]["zero_curvature_kernel_ones"] is True
        assert ver["motifs"][motif]["diagonal_zero"] is True
    files = [f for group in ver["model"].values() for f in group.values()]
    assert len(files) == 20 and all(f["match"] for f in files)
    m = next(x for x in SIGN["milestones"] if x["id"] == "shared_operator")
    assert m["values"]["model_files_matching"] == 20 and m["values"]["model_files_all_match"] is True


def test_refutations_breakdown():
    ref = json.loads(P("results/research/issue863/COMPLETE_AUDIT_SUMMARY.json").read_text())
    rows = ref["refutations"]
    three = [r for r in rows if r["stage"] in {"midstream", "downstream", "upstream"}]
    assert len(rows) == 29 and len(three) == 17
    assert all(str(r["verdict"]).startswith("REFUTED") for r in three)
    assert sum(1 for r in rows if r["verdict"] == "SUPPORTED") == 6
    m = next(x for x in SIGN["milestones"] if x["id"] == "refutations")
    assert m["values"] == {"total_rows": 29, "three_stage_rows": 17,
                           "three_stage_all_refuted": True, "history_supported_diagnostics": 6}


def test_paper_figures_and_external_table():
    pdf = P("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == \
        "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
    for i, name in ((1, "motif_gains"), (2, "level_breakdown"), (3, "overhead_vs_gain"),
                    (4, "external_ranking")):
        assert (P("results/research/issue873") / f"fig{i}_{name}.pdf").stat().st_size > 0
        assert (P("results/research/issue873") / f"fig{i}_{name}.png").stat().st_size > 0
    assert len(json.loads(P("results/research/issue869/BASELINE_COMPARISON_V23.json").read_text())["entries"]) == 27


def test_ae_and_compliance_release():
    ae = json.loads(P("results/research/issue877/AE_VERIFY_REPORT.json").read_text())
    assert ae["ae_ready"] is True and ae["totals"]["suites"] == 11 and ae["totals"]["passed"] == 41
    assert ae["totals"]["failed"] == ae["totals"]["errors"] == ae["totals"]["skipped"] == 0
    cam = json.loads(P("results/research/issue879/CAMERA_READY_CHECKLIST_V23.json").read_text())
    assert cam["verdict"] == "CAMERA_READY" and len(cam["scan"]["primary_files"]) == 250
    assert cam["scan"]["counts"]["absolute_path_hits"] == 0
    rel = json.loads(P("results/research/issue880/RELEASE_MANIFEST_V23.json").read_text())
    assert rel["counts"]["files"] == 379
    assert rel["release_tree_digest"] == "b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b"
    tar = json.loads(P("results/research/issue881/RELEASE_TARBALL_CHECK.json").read_text())
    assert tar["verdict"] == "DETERMINISTIC_MATCH"
    assert tar["tar"]["sha256"] == "8d043ad7020fb68366dab25fe3928c1aacc5a86efdb1edeff32eb3c829e402ef"
    assert tar["tar"]["bytes"] == 6809600 and tar["restore"]["extracted_files"] == 379
    assert tar["restore"]["digest_match"] is True
