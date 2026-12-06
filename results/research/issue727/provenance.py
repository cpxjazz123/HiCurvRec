from __future__ import annotations
import hashlib, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq"
CAND = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_overlapdamp_v2_rq"
ISSUE = ROOT / "results/research/issue727"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def files(root):
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or ".pytest_cache" in p.parts or "logs" in p.parts:
            continue
        out[str(p.relative_to(ROOT))] = {"sha256": sha(p), "bytes": p.stat().st_size}
    return out


base_files = files(BASE)
cand_files = files(CAND)
identity = json.loads((ISSUE / "recip_overlapdamp_v2_identity.json").read_text())
target = ROOT / identity["target_path"]
payload = {
    "issue": 727,
    "arm": "TIGER_2018_graphrecip_overlapdamp_v2_rq",
    "head": git("rev-parse", "HEAD"),
    "baseline": {
        "path": str(BASE.relative_to(ROOT)),
        "git_blob": git("rev-parse", f"HEAD:{BASE.relative_to(ROOT)}"),
        "files": base_files,
    },
    "candidate": {"path": str(CAND.relative_to(ROOT)), "files": cand_files},
    "model_files_byte_identical": all(
        sha(BASE / rel) == sha(CAND / rel) for rel in
        ("model/__init__.py", "model/layers.py", "model/model.py", "model/utils.py")),
    "copied_unchanged": sorted(rel for rel in base_files
                               if rel.startswith(str(BASE.relative_to(ROOT))) and
                               rel.replace(str(BASE.relative_to(ROOT)), str(CAND.relative_to(ROOT))) in cand_files and
                               base_files[rel]["sha256"] == cand_files[rel.replace(str(BASE.relative_to(ROOT)), str(CAND.relative_to(ROOT)))]["sha256"]),
    "mechanism_files": ["recipkernel.py", "recip_zero_diag.py", "curvdiff.py", "tests/test_overlapdamp_recip.py"],
    "target": {
        "path": str(target.relative_to(ROOT)),
        "sha256": sha(target),
        "identity_path": str((ISSUE / "recip_overlapdamp_v2_identity.json").relative_to(ROOT)),
        "identity_sha256": sha(ISSUE / "recip_overlapdamp_v2_identity.json"),
        "content_digest": identity["target_digest"],
        "rule_id": identity["rule_id"],
        "curvatures": identity["curvatures"],
        "gain": identity["gain"], "gain_baseline": identity["gain_baseline"],
        "beta_minus": identity["beta_minus"], "beta_plus": identity["beta_plus"],
        "kernel_active": identity["kernel_active"],
        "kernel_weight_min": identity["kernel_weight_min"],
        "kernel_weight_max": identity["kernel_weight_max"],
        "kernel_weight_mean": identity["kernel_weight_mean"],
    },
    "calibration": {
        "path": "results/research/issue600/motif_recip_curvdiff_coords.npz",
        "sha256": sha(ROOT / "results/research/issue600/motif_recip_curvdiff_coords.npz"),
        "stats_path": "results/research/issue600/curvdiff_stats_recip.json",
        "stats_sha256": sha(ROOT / "results/research/issue600/curvdiff_stats_recip.json"),
    },
    "inputs": {
        "forward": {"path": "assets/behavior_graph_2018/forward.npz", "sha256": "775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc"},
        "item_ids": {"path": "assets/behavior_graph_2018/item_ids.npy", "sha256": "d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d"},
        "train": {"path": "results/stage0_build_parquet_2018/train.parquet", "sha256": sha(ROOT / "results/stage0_build_parquet_2018/train.parquet")},
    },
    "tests": {"file": "stage2_RQ-VAE/TIGER_2018_graphrecip_overlapdamp_v2_rq/tests/test_overlapdamp_recip.py",
              "sha256": sha(CAND / "tests/test_overlapdamp_recip.py"), "passed": 44},
    "stage2": {"run_id": "stage2_4bd76c8df1f745689de7e3b784a1f5ad",
               "sid_sha256": "bd12d55ea7da494b87c83bd3ceb573e28e6614725f0186750dd91d12907ff86b",
               "collision": 0.04464825639991932, "l1_hard_er": 18.62390119677954},
}
(ISSUE / "PROVENANCE.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"model_files_byte_identical": payload["model_files_byte_identical"],
                  "baseline_files": len(base_files), "candidate_files": len(cand_files),
                  "target_sha256": payload["target"]["sha256"],
                  "tests_sha256": payload["tests"]["sha256"]}, indent=2))
