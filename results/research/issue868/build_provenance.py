"""Issue #868: reference provenance index for every paper reference number (read-only)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ISSUES = {"wedge": "836", "m4": "828", "m3": "840", "recip": "844", "ffl": "848"}
MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]
TABLES = json.loads((REPO / "results/research/issue857/MAIN_TABLES.json").read_text())["arms"]
LEDGER = json.loads((REPO / "results/research/issue139/r2_ledger.json").read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def r2_for(arm, sid12):
    for num, entry in LEDGER.items():
        if entry.get("arm") == arm and sid12 in str(entry.get("key", "")):
            return num
    return None


def role_of(key):
    if key.startswith(("baseline", "m4_495", "ffl_700")):
        return "frozen Euclidean baseline"
    if key.startswith(("stage1", "expert")):
        return "Stage-1 reference"
    if key.startswith("base_rq"):
        return "base_rq reference"
    if key.startswith("r2_"):
        return "R2 cross-era reference"
    return "historical single-kernel"


def main():
    rows = []
    for motif in MOTIFS:
        issue = ISSUES[motif]
        refs = json.loads((REPO / f"results/research/issue{issue}/STAGE3_ANALYSIS.json").read_text())["references"]
        for key, ref in refs.items():
            arm = ref["arm"]; gen = ref["generation"]
            tf_path = REPO / f"results/stage3_T5Train/{arm}/logs/Amazon_2018_Instruments/{gen}/test_final.json"
            entry = {"motif": motif, "role": role_of(key), "key": key, "issue": "#" + issue,
                     "arm": arm, "generation": gen, "hits": int(ref["hits"]),
                     "recall_at_10": float(ref["recall_at_10"]),
                     "test_final": str(tf_path.relative_to(REPO)), "test_final_exists": tf_path.exists(),
                     "sid_sha256": None, "sid_path": None, "r2": None, "verified": False}
            if tf_path.exists():
                tf = json.loads(tf_path.read_text())
                entry["sid_sha256"] = tf.get("sid_sha256")
                entry["sid_path"] = tf.get("sid_path")
                hits = round(tf["test_recall@10"] * tf["n_eval"])
                entry["verified"] = (hits == entry["hits"]
                                     and abs(tf["test_recall@10"] - entry["recall_at_10"]) < 1e-12)
                if entry["sid_sha256"]:
                    entry["r2"] = r2_for(arm, entry["sid_sha256"][:12])
            rows.append(entry)

    # cross-check every number cited in MAIN_TABLES.json
    checks = []
    arm_key = {"wedge": "graphwedge", "m4": "graphm4", "m3": "graphm3",
               "recip": "graphrecip", "ffl": "graphffl"}
    for motif in MOTIFS:
        t = TABLES[arm_key[motif]]
        by_key = {r["key"]: r for r in rows if r["motif"] == motif}
        bkey = {"wedge": "baseline_ref_501", "m4": "m4_495_baseline", "m3": "baseline_seed_a_653",
                "recip": "baseline_seed_a_719", "ffl": "ffl_700_r1"}[motif]
        assert by_key[bkey]["hits"] == t["baseline"]["hits"]
        if t["baseline"]["seeds"]:
            seed_keys = {"m3": ("baseline_seed_a_653", "baseline_seed_b_653", "baseline_seed_c_653"),
                         "recip": ("baseline_seed_a_719", "baseline_seed_b_719", "baseline_seed_c_719"),
                         "ffl": ("ffl_700_r1", "ffl_700_r2", "ffl_700_r3")}[motif]
            assert [by_key[k]["hits"] for k in seed_keys] == t["baseline"]["seeds"]
            assert abs(sum(t["baseline"]["seeds"]) / len(t["baseline"]["seeds"]) - t["baseline"]["mean"]) < 1e-9
        skey = {"wedge": "expert_604", "m4": "stage1_663", "m3": "stage1_579",
                "recip": "stage1_729", "ffl": "stage1_683"}[motif]
        assert by_key[skey]["hits"] == t["stage1"]["hits"]
        hkey = {"wedge": "v11_786", "m4": "v5_754", "m3": "v7_763",
                "recip": "v9_772", "ffl": "v9_774"}[motif]
        assert by_key[hkey]["hits"] == t["best_historical"]["hits"]
        for rkey, ref_key in (("base_rq", "base_rq"), ("r2_163_graphcoord", "r2_163_graphcoord"),
                              ("r2_123_beh", "r2_123_beh")):
            assert by_key[ref_key]["hits"] == t["references"][rkey]["hits"]
        checks.append({"motif": motif, "baseline": by_key[bkey]["hits"],
                       "stage1": by_key[skey]["hits"], "best": by_key[hkey]["hits"],
                       "base_rq": by_key["base_rq"]["hits"],
                       "r2_163": by_key["r2_163_graphcoord"]["hits"],
                       "r2_123": by_key["r2_123_beh"]["hits"]})

    payload = {"schema": "genrec.issue868.reference_provenance/1",
               "repo_sha": __import__("subprocess").check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
               "references": rows, "main_table_crosscheck": checks}
    (OUT / "REFERENCE_PROVENANCE_V23.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = ["# REFERENCE_PROVENANCE_V23 — every paper reference traced to its original artifact\n",
             "| motif | role | reference | issue | arm | generation | hits@10 | R@10 | SID sha12 | R2 | test_final | verified |",
             "|---|---|---|---|---|---|---:|---:|---|---|---|---|"]
    for r in rows:
        sid12 = (r["sid_sha256"] or "")[:12]
        r2 = r["r2"] or "n/a"
        lines.append(f"| {r['motif']} | {r['role']} | `{r['key']}` | {r['issue']} | `{r['arm']}` | "
                     f"`{r['generation']}` | {r['hits']} | {r['recall_at_10']:.8f} | `{sid12}` | {r2} | "
                     f"`{r['test_final']}` | {'yes' if r['verified'] else 'NO'} |")
    lines.append("")
    lines.append("Every row's hits/R@10 is re-read from the referenced `test_final.json`; the SID SHA and the R2 "
                 "number (when the SID is in the ledger) come from that artifact. The `main_table_crosscheck` block "
                 "asserts equality with `issue857 MAIN_TABLES.json` for all baseline seeds, Stage-1, best historical "
                 "and shared references.\n")
    (OUT / "REFERENCE_PROVENANCE_V23.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"references": len(rows), "verified": sum(1 for r in rows if r["verified"]),
                      "unverified": [r["key"] for r in rows if not r["verified"]]}, indent=2))


if __name__ == "__main__":
    main()
