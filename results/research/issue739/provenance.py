from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq"
CAND = ROOT / "stage2_RQ-VAE/TIGER_2018_graphwedge_unified_rq"
ISSUE = ROOT / "results/research/issue739"

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*args): return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
def files(root):
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or ".pytest_cache" in p.parts or "logs" in p.parts:
            continue
        out[str(p.relative_to(ROOT))] = {"sha256": sha(p), "bytes": p.stat().st_size}
    return out
base_files, cand_files = files(BASE), files(CAND)
identity = json.loads((ISSUE / "graphwedge_unified_identity.json").read_text())
target = ROOT / identity["target_path"]
p = {
 "issue": 729, "arm": "TIGER_2018_graphwedge_unified_rq",
 "head": git("rev-parse", "HEAD"),
 "baseline": {"path": str(BASE.relative_to(ROOT)), "git_blob": git("rev-parse", f"HEAD:{BASE.relative_to(ROOT)}"), "files": base_files},
 "candidate": {"path": str(CAND.relative_to(ROOT)), "files": cand_files},
 "model_files_byte_identical": all(sha(BASE / rel) == sha(CAND / rel) for rel in ("model/__init__.py", "model/layers.py", "model/model.py", "model/utils.py")),
 "mechanism_files": ["unified_kernel.py", "zero_diag.py", "curvdiff.py", "tests/test_unified_wedge.py"],
 "calibration": {
   "path": "results/research/issue572/motif_wedge_curvdiff_coords.npz",
   "sha256": sha(ROOT / "results/research/issue572/motif_wedge_curvdiff_coords.npz"),
   "stats_path": "results/research/issue572/curvdiff_stats.json",
   "stats_sha256": sha(ROOT / "results/research/issue572/curvdiff_stats.json")},
 "target": {"path": str(target.relative_to(ROOT)), "sha256": sha(target),
            "identity_path": str((ISSUE / "graphwedge_unified_identity.json").relative_to(ROOT)),
            "identity_sha256": sha(ISSUE / "graphwedge_unified_identity.json"),
            "content_digest": identity["target_digest"], "rule_id": identity["rule_id"],
            "curvatures": identity["curvatures"], "gain": identity["gain"],
            "sigmas": identity["sigmas"],
            "kernel_min": identity["kernel_min"], "kernel_max": identity["kernel_max"],
            "kernel_mean": identity["kernel_mean"], "enhanced_share": identity["enhanced_share"],
            "damped_share": identity["damped_share"], "kernel_active": identity["kernel_active"]},
 "inputs": {
   "forward": {"path": "assets/behavior_graph_2018/forward.npz", "sha256": "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"},
   "item_ids": {"path": "assets/behavior_graph_2018/item_ids.npy", "sha256": "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"},
   "train": {"path": "results/stage0_build_parquet_2018/train.parquet", "sha256": sha(ROOT / "results/stage0_build_parquet_2018/train.parquet")}},
 "tests": {"file": "stage2_RQ-VAE/TIGER_2018_graphwedge_unified_rq/tests/test_unified_wedge.py",
           "sha256": sha(CAND / "tests/test_unified_wedge.py"), "passed": 41},
 "stage2": {"run_id": "stage2_ff599e86a1754c01985c18cb3bb78d94",
            "sid_sha256": "5847fc548616f2aec2ffe328987f6c8fc9d7692c9cea49faeb9d185708bed1f5",
            "collision": 0.030235839548478083, "l1_hard_er": 17.12765055198612},
}
(ISSUE / "PROVENANCE.json").write_text(json.dumps(p, indent=2) + "\n")
print(json.dumps({"model_files_byte_identical": p["model_files_byte_identical"], "baseline_files": len(base_files), "candidate_files": len(cand_files), "target_sha256": p["target"]["sha256"]}, indent=2))
