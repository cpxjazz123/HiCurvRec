"""Record one motif's COUNT_ONLY test_final.json into PHASE3_RESULTS.json."""
import json, sys
from pathlib import Path
motif, test_final = sys.argv[1], Path(sys.argv[2])
t = json.loads(test_final.read_text())
if not t.get("stage3_count_only"):
    raise SystemExit("refusing: test_final is not COUNT_ONLY")
p = Path("results/research/issue1019/PHASE3_RESULTS.json")
d = json.loads(p.read_text())
n = t["n_eval"]
d["motifs"][motif]["stage3"] = {
    "test_final": str(test_final), "count_only": True, "n_eval": n,
    "recall5": t["test_recall@5"], "recall10": t["test_recall@10"],
    "recall10_alt": t.get("test_recall@10"), "ndcg5": t["test_ndcg@5"],
    "ndcg10": t["test_ndcg@10"], "layer_hits": t["layer_hits"],
    "checkpoint_sha256": t["stage3_checkpoint_sha256"],
    "world_size": t["stage3_world_size"],
}
d["motifs"][motif]["hits_at_10"] = round(t["test_recall@10"] * n)
phase1 = {"wedge": 1981, "m4": 2021, "m3": 1778, "recip": 2136, "ffl": 1769}
ssingle = {"wedge": 2011, "m4": 2051, "m3": 1808, "recip": 2166, "ffl": 1799}
hits = d["motifs"][motif]["hits_at_10"]
d["motifs"][motif].update(phase1=phase1[motif], s_single=ssingle[motif])
d["motifs"][motif]["verdict"] = ("POSITIVE" if hits >= ssingle[motif]
                                else "PARTIAL" if hits > phase1[motif] else "NEGATIVE")
p.write_text(json.dumps(d, indent=2) + "\n")
print(motif, hits, d["motifs"][motif]["verdict"])
