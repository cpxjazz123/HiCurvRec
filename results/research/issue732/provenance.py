from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq"
CAND = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_unifiedcurv_v3_rq"
ISSUE = ROOT / "results/research/issue732"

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
identity = json.loads((ISSUE / "recip_unifiedcurv_v3_identity.json").read_text())
target = ROOT / identity["target_path"]
p = {
 "issue": 729, "arm": "TIGER_2018_graphrecip_unifiedcurv_v3_rq",
 "head": git("rev-parse", "HEAD"),
 "baseline": {"path": str(BASE.relative_to(ROOT)), "git_blob": git("rev-parse", f"HEAD:{BASE.relative_to(ROOT)}"), "files": base_files},
 "candidate": {"path": str(CAND.relative_to(ROOT)), "files": cand_files},
 "model_files_byte_identical": all(sha(BASE / rel) == sha(CAND / rel) for rel in ("model/__init__.py", "model/layers.py", "model/model.py", "model/utils.py")),
 "mechanism_files": ["unifiedkernel_v3.py", "unified_zero_diag.py", "curvdiff_mixed.py", "tests/test_unifiedcurv_v3.py"],
 "calibration": {
   "path": "results/research/issue729/motif_recip_mixed_coords.npz",
   "sha256": sha(ROOT / "results/research/issue729/motif_recip_mixed_coords.npz"),
   "stats_path": "results/research/issue729/mixed_curvdiff_stats.json",
   "stats_sha256": sha(ROOT / "results/research/issue729/mixed_curvdiff_stats.json")},
 "target": {"path": str(target.relative_to(ROOT)), "sha256": sha(target),
            "identity_path": str((ISSUE / "recip_unifiedcurv_v3_identity.json").relative_to(ROOT)),
            "identity_sha256": sha(ISSUE / "recip_unifiedcurv_v3_identity.json"),
            "content_digest": identity["target_digest"], "rule_id": identity["rule_id"],
            "curvatures": identity["curvatures"], "gain": identity["gain"],
            "sigma_negative_fine": identity["sigma_negative_fine"], "sigma_negative_coarse": identity["sigma_negative_coarse"], "sigma_positive_fine": identity["sigma_positive_fine"], "sigma_positive_coarse": identity["sigma_positive_coarse"],
            "kernel_min": identity["kernel_min"], "kernel_max": identity["kernel_max"],
            "kernel_mean": identity["kernel_mean"], "enhanced_share": identity["enhanced_share"],
            "damped_share": identity["damped_share"], "kernel_active": identity["kernel_active"]},
 "inputs": {
   "forward": {"path": "assets/behavior_graph_2018/forward.npz", "sha256": "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"},
   "item_ids": {"path": "assets/behavior_graph_2018/item_ids.npy", "sha256": "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"},
   "train": {"path": "results/stage0_build_parquet_2018/train.parquet", "sha256": sha(ROOT / "results/stage0_build_parquet_2018/train.parquet")}},
 "tests": {"file": "stage2_RQ-VAE/TIGER_2018_graphrecip_unifiedcurv_v3_rq/tests/test_unifiedcurv_v3.py",
           "sha256": sha(CAND / "tests/test_unifiedcurv_v3.py"), "passed": 46},
 "stage2": {"run_id": "stage2_aa26299df6b946cf979c79462b924005",
            "sid_sha256": "21dae88f6a2fb5a3974c7e75551f2d34aff31e998d0e1e9f07be257d72d39b40",
            "collision": 0.04101995565410199, "l1_hard_er": 19.178527587588572},
}
(ISSUE / "PROVENANCE.json").write_text(json.dumps(p, indent=2) + "\n")
print(json.dumps({"model_files_byte_identical": p["model_files_byte_identical"], "baseline_files": len(base_files), "candidate_files": len(cand_files), "target_sha256": p["target"]["sha256"]}, indent=2))
