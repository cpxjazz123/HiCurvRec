"""Provenance for issue #799: copy manifest, mechanism diff, model zero-diff, frozen inputs."""
import difflib
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
SOURCE = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq"
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v16_rq"
V15 = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v15_rq"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel_files(base: Path):
    out = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base)
        if "__pycache__" in rel.parts or rel.parts[0] == ".pytest_cache" or rel.suffix == ".pyc":
            continue
        out.append(rel)
    return out


def main() -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sys.path.insert(0, str(TREE))
    import graphcoord as GC  # noqa: E402
    import graphrecip as GR  # noqa: E402
    import geokernel_v16_recip as K  # noqa: E402

    files = []
    for rel in rel_files(SOURCE):
        src = SOURCE / rel
        dst = TREE / rel
        files.append({"path": str(rel), "source_sha256": sha(src),
                      "candidate_sha256": sha(dst) if dst.is_file() else None,
                      "status": "identical" if dst.is_file() and sha(dst) == sha(src)
                      else ("modified" if dst.is_file() else "missing")})
    sourceset = {str(r) for r in rel_files(SOURCE)}
    added = [str(r) for r in rel_files(TREE) if str(r) not in sourceset]
    modified = [f["path"] for f in files if f["status"] != "identical"]
    missing = [f["path"] for f in files if f["status"] == "missing"]

    diff_text = {}
    for rel in modified:
        a = (SOURCE / rel).read_text().splitlines(keepends=True)
        b = (TREE / rel).read_text().splitlines(keepends=True)
        diff_text[rel] = "".join(difflib.unified_diff(a, b, fromfile=f"source/{rel}",
                                                      tofile=f"v16/{rel}", n=3))

    model_zero = all((TREE / "model" / name).read_bytes() == (SOURCE / "model" / name).read_bytes()
                     for name in ("__init__.py", "layers.py", "model.py", "utils.py"))
    calibration = K.load_calibration()
    identity = K.load_identity()
    frozen = {
        "train_parquet": {"path": "results/stage0_build_parquet_2018/train.parquet",
                          "sha256": sha(ROOT / "results/stage0_build_parquet_2018/train.parquet"),
                          "contract": GC.TRAIN_SHA256},
        "forward_npz": {"path": "assets/behavior_graph_2018/forward.npz",
                        "sha256": sha(ROOT / "assets/behavior_graph_2018/forward.npz"),
                        "contract": GR.FORWARD_SHA256},
        "item_ids_npy": {"path": "assets/behavior_graph_2018/item_ids.npy",
                         "sha256": sha(ROOT / "assets/behavior_graph_2018/item_ids.npy"),
                         "contract": GR.ITEMS_SHA256,
                         "note": "GR.ITEMS_SHA256 is the authoritative reciprocal constant; GC.ITEMS_SHA256 (bec0...) is stale in the shared graphcoord and is not used by this motif target"},
        "metadata_json": {"path": "assets/behavior_graph_2018/metadata.json",
                          "sha256": sha(ROOT / "assets/behavior_graph_2018/metadata.json"),
                          "contract": GR.METADATA_SHA256},
        "calibration_npz": {"path": "results/research/issue729/motif_recip_mixed_coords.npz",
                            "sha256": calibration["sha256"],
                            "content_digest": calibration["content_digest"]},
        "target_npz": {"path": identity["target_path"], "sha256": identity["target_sha256"],
                       "content_digest": identity["target_digest"]},
    }
    for key, row in frozen.items():
        if "contract" in row:
            row["match"] = row["sha256"] == row["contract"]

    added_origin = {}
    for name in ("curvdiff_mixed.py", "zero_diag.py"):
        added_origin[name] = {"candidate_sha256": sha(TREE / name),
                              "v15_sha256": sha(V15 / name),
                              "identical_to_v15": sha(TREE / name) == sha(V15 / name)}

    report = {
        "schema": "genrec.issue808.provenance/1",
        "head_sha": head,
        "copy_source": str(SOURCE.relative_to(ROOT)),
        "candidate": str(TREE.relative_to(ROOT)),
        "copy_manifest": files,
        "added_files": added,
        "added_origin": added_origin,
        "modified_files": modified,
        "missing_files": missing,
        "model_zero_diff": model_zero,
        "mechanism_diff_sha256": hashlib.sha256("".join(diff_text.values()).encode()).hexdigest(),
        "mechanism_diff": diff_text,
        "frozen_inputs": frozen,
        "mechanism": {
            "score": "z = aw(rho)*s_abs + 0.5*s_global + lw(rho)*s_local; s_local uses signed w=c/Sum|c|",
            "abs_weight_rule": "2.0*(1-gate(rho))",
            "abs_weight_effective": identity["abs_weight_effective"],
            "balanced_map": "amp=(1-gate)*cap*u/(cap+|u|)+gate*tanh(z), u=(z-q50(z))/((q75-q25)/1.349)",
            "asymmetric_map": "clip(-0.2781295756934051 + 0.26995379986688933*z, -4.513937995365573, 0.505098691380538)",
            "asymmetry_rule": "rho*exp(1-rho), rho=negative_mass/ASYMMETRY_REF",
            "local_weight_rule": "0.2 + 0.8*(1-exp(-max(rho-1,0)^2))",
            "local_weight_effective": identity["local_weight_effective"],
            "signed_gate": identity["signed_gate"],
            "wedge_gain_ref": K.WEDGE_GAIN_REF,
            "balanced_cap": identity["balanced_cap"],
            "robust_scale": identity["robust_scale"],
            "asymmetry": identity["asymmetry"],
        },
    }
    (ROOT / "results/research/issue808/PROVENANCE.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps({"head_sha": head, "identical": len(files) - len(modified) - len(missing),
                      "modified": modified, "missing": missing, "added": added,
                      "model_zero_diff": model_zero,
                      "frozen_match": {k: v.get("match") for k, v in frozen.items()},
                      "balanced_cap": identity["balanced_cap"],
                      "robust_scale": identity["robust_scale"],
                      "asymmetry": identity["asymmetry"],
                      "local_weight_effective": identity["local_weight_effective"],
                      "abs_weight_effective": identity["abs_weight_effective"],
                      "signed_gate": identity["signed_gate"]}, indent=2))


if __name__ == "__main__":
    main()
