"""Issue #855: SUMMARY_V23 cross-check against Stage4 audits, R2 ledger, replay and model files.

Read-only. Emits LEDGER_CROSSCHECK.json and VERIFY_V23.md (the latter merges the
reference verification written by verify_reference.py).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MOTIFS = {
    "graphwedge": dict(tree="TIGER_2018_graphwedge_geokernel_v22_rq", src="graphwedge_rq",
                       issue="836", audit="audit_20261207T131253Z", r2="428"),
    "graphm4": dict(tree="TIGER_2018_graphm4_geokernel_v20_rq", src="graphm4_rq",
                    issue="828", audit="audit_20261207T113332Z", r2="425"),
    "graphm3": dict(tree="TIGER_2018_graphm3_geokernel_v23_rq", src="graphm3_rq",
                    issue="840", audit="audit_20261207T142207Z", r2="431"),
    "graphrecip": dict(tree="TIGER_2018_graphrecip_geokernel_v23_rq", src="graphrecip_rq",
                       issue="844", audit="audit_20261207T145532Z", r2="432"),
    "graphffl": dict(tree="TIGER_2018_graphffl_geokernel_v23_rq", src="graphffl_rq",
                     issue="848", audit="audit_20261207T153214Z", r2="433"),
}
MODEL_FILES = ("__init__.py", "layers.py", "model.py", "utils.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    summary = json.loads((REPO / "results/research/issue853/SUMMARY_V23.json").read_text())
    rows = {r["motif"]: r for r in summary["rows"]}
    ledger = json.loads((REPO / "results/research/issue139/r2_ledger.json").read_text())
    out = {"schema": "genrec.issue855.ledger_crosscheck/1", "model": {}, "arms": {}, "overall": "PASS"}

    # 1) model/*.py 20/20 byte-identical to the graphcoord source baseline
    model_ok = 0
    for motif, spec in MOTIFS.items():
        tree_model = REPO / "stage2_RQ-VAE" / spec["tree"] / "model"
        src_model = REPO / "stage2_RQ-VAE/graphcoord" / f"TIGER_2018_{spec['src']}/model"
        per = {}
        for name in MODEL_FILES:
            a = sha(tree_model / name)
            b = sha(src_model / name)
            per[name] = {"sha256": a, "match": a == b}
            model_ok += int(a == b)
        out["model"][motif] = per
    out["model_files_matching"] = f"{model_ok}/20"

    # 2) per-arm cross-check
    ok = True
    for motif, spec in MOTIFS.items():
        r = rows[motif]
        checks = {}
        # SID sha vs the Stage2 metrics of the issue
        s2 = json.loads((REPO / f"results/research/issue{spec['issue']}/stage2_metrics.json").read_text())
        checks["sid_sha_matches_stage2"] = s2["sid"]["sha256"] == r["sid_sha256"]
        # transform target sha vs the frozen identity
        ident_map = {"graphwedge": ("834", "graphwedge_geokernel_v22_identity.json"),
                     "graphm4": ("827", "graphm4_geokernel_v20_identity.json"),
                     "graphm3": ("839", "graphm3_geokernel_v23_identity.json"),
                     "graphrecip": ("843", "graphrecip_geokernel_v23_identity.json"),
                     "graphffl": ("846", "graphffl_geokernel_v23_identity.json")}
        idir, iname = ident_map[motif]
        ident_sha = json.loads((REPO / "results/research" / f"issue{idir}" / iname).read_text())["target_sha256"]
        checks["target_sha_matches_identity"] = ident_sha == r["target_sha256"]
        # Stage3 test_final
        log_root = REPO / "results/stage3_T5Train" / spec["tree"] / "logs/Amazon_2018_Instruments" / r["stage3_generation"]
        tf = json.loads((log_root / "test_final.json").read_text())
        hits = round(tf["test_recall@10"] * tf["n_eval"])
        checks["hits_matches_test_final"] = hits == r["hits"]
        checks["recall_at_10_matches"] = abs(tf["test_recall@10"] - r["recall@10"]) < 1e-12
        checks["ndcg_at_10_matches"] = abs(tf["test_ndcg@10"] - r["ndcg@10"]) < 1e-12
        checks["checkpoint_matches"] = tf["stage3_checkpoint_sha256"] == r["stage3_checkpoint_sha256"]
        # Stage4 audit
        audit = json.loads((REPO / "results/research/stage4/audits" / f"{spec['audit']}.json").read_text())
        run = next((x for x in audit.get("runs", []) if x.get("arm") == spec["tree"]), None)
        checks["stage4_verdict_pass"] = bool(run and run.get("verdict") == "PASS")
        checks["stage4_archive_ready"] = bool(audit.get("archive_ready") in (1, True))
        # R2 ledger
        entry = ledger.get(spec["r2"])
        checks["r2_ledger_present"] = entry is not None
        checks["r2_sid_matches"] = bool(
            entry and entry.get("arm") == r["arm"] and r["sid_sha256"][:12] in str(entry.get("key", "")))
        files = entry.get("files") if entry else None
        checks["r2_file_count"] = len(files) if hasattr(files, "__len__") else None
        # replay
        replay_tail = (REPO / f"results/research/issue{spec['issue']}/REPLAY.log").read_text()
        checks["replay_reduction_match"] = "\"reduction_match\": true" in replay_tail
        checks["replay_sid_chain_pass"] = "\"sid_chain\": \"PASS\"" in replay_tail
        checks["git_sha_present"] = bool(re.match(r"^[0-9a-f]{10}$", r["git_sha"]))
        arm_ok = all(v for k, v in checks.items() if k != "r2_file_count")
        checks["arm_ok"] = arm_ok
        ok = ok and arm_ok
        out["arms"][motif] = checks
    out["overall"] = "PASS" if ok and model_ok == 20 else "FAIL"
    (OUT / "LEDGER_CROSSCHECK.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
