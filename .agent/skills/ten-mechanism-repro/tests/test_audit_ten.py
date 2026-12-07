"""Unit tests for the alignment-first audit (no training data needed).

Locked rules:
  aligned but low metric       -> ALIGNED
  high metric but deviation    -> MISALIGNED
  insufficient / stale evidence -> UNVERIFIED
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_ten  # noqa: E402

ARM = "TIGER_2018_rot2_rq"
REF = "arXiv:2410.06424v2"


def make_repo(tmp_path: Path) -> Path:
    root = tmp_path
    acc = {
        "alignment": {"evidence_dir": "results/research/issue354/mechanism_evidence"},
        "mechanisms": [{
            "name": "Rotation",
            "arm": ARM,
            "tree": f"stage2_RQ-VAE/reproduce/{ARM}",
            "reference": REF,
        }],
    }
    path = root / "results/research/issue354/ACCEPTANCE.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(acc))
    tree = root / "stage2_RQ-VAE/reproduce" / ARM
    (tree / "config").mkdir(parents=True)
    (tree / "train_rqvae.py").write_text("print('candidate')\n")
    (tree / "config/train_config.json").write_text(json.dumps({"VQ_TYPE": "rot"}))
    sources = root / "reprodce_data/SOURCES.md"
    sources.parent.mkdir(parents=True, exist_ok=True)
    sources.write_text("# sources\n| 9 | Rotation | arXiv:2410.06424v2 |\n")
    paper = root / "reprodce_data/md/09_RotationTrick.md"
    paper.parent.mkdir(parents=True, exist_ok=True)
    paper.write_text("# rotation paper\n")
    return root


def current(root: Path) -> dict:
    cfg = audit_ten.load_settings(str(root))
    info = audit_ten.candidate_info(str(root), ARM, cfg)
    assert info is not None
    return info


def write_evidence(root: Path, verdict: str, **kwargs) -> Path:
    info = kwargs.pop("candidate", None) or current(root)
    paper = root / "reprodce_data/md/09_RotationTrick.md"
    artifact = {"path": "reprodce_data/md/09_RotationTrick.md",
                "sha256": audit_ten.sha256_file(paper)}
    payload = {
        "candidate": info,
        "reference": {"id": REF, "artifacts": [artifact]},
        "verdict": verdict,
        "alignment": {
            "path": "paper",
            "behaviors": kwargs.pop("behaviors", [{"name": "rotation_vjp", "passed": True}]),
        },
        "checked_at": "2026-12-05T00:00:00Z",
        "experiment_records": kwargs.pop("records", {}),
    }
    payload.update(kwargs)
    base = root / "results/research/issue354/mechanism_evidence" / ARM / "alignment"
    base.mkdir(parents=True, exist_ok=True)
    path = base / (kwargs.pop("name", "evidence") + ".json")
    path.write_text(json.dumps(payload))
    return path


def status(root: Path) -> tuple[str, str]:
    group = audit_ten.audit(str(root))[0]
    return group["group_status"], group["current"]["status"]


def test_aligned_with_low_metric_is_accepted(tmp_path):
    root = make_repo(tmp_path)
    write_evidence(root, "ALIGNED",
                   records={"sid_sha256": "abc", "collision": 0.9, "r10": 0.01})
    assert status(root) == ("ALIGNED", "ALIGNED")


def test_high_metric_with_deviation_is_misaligned(tmp_path):
    root = make_repo(tmp_path)
    write_evidence(root, "MISALIGNED",
                   deviation={
                       "candidate_file": "model/rot.py",
                       "candidate_lines": "120-130",
                       "deviation": "VJP uses R instead of R^T",
                       "check": "tests/test_rot.py::test_transpose",
                   },
                   records={"sid_sha256": "abc", "collision": 0.1, "r10": 0.20})
    assert status(root) == ("MISALIGNED", "MISALIGNED")


def test_missing_or_incomplete_evidence_is_unverified(tmp_path):
    root = make_repo(tmp_path)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")
    write_evidence(root, "ALIGNED", behaviors=[])
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")


def test_stale_evidence_is_unverified_for_the_current_candidate(tmp_path):
    root = make_repo(tmp_path)
    write_evidence(root, "ALIGNED")
    assert status(root) == ("ALIGNED", "ALIGNED")
    tree = root / "stage2_RQ-VAE/reproduce" / ARM / "train_rqvae.py"
    tree.write_text("print('changed')\n")
    group = audit_ten.audit(str(root))[0]
    assert group["current"]["status"] == "UNVERIFIED"
    assert group["group_status"] == "ALIGNED"  # completed groups stay completed


def test_alignment_does_not_require_formal_training(tmp_path):
    root = make_repo(tmp_path)
    write_evidence(root, "ALIGNED", records={})
    assert status(root) == ("ALIGNED", "ALIGNED")


def test_evidence_must_cite_a_reprodce_data_artifact(tmp_path):
    root = make_repo(tmp_path)
    write_evidence(root, "ALIGNED", reference={"id": REF, "artifacts": []})
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")


def test_reference_artifact_hash_mismatch_is_unverified(tmp_path):
    root = make_repo(tmp_path)
    write_evidence(root, "ALIGNED", reference={
        "id": REF,
        "artifacts": [{"path": "reprodce_data/md/09_RotationTrick.md", "sha256": "deadbeef"}],
    })
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")


def test_unknown_verdict_is_unverified(tmp_path):
    root = make_repo(tmp_path)
    write_evidence(root, "SOMETHING_ELSE")
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# --------------------------------------------------------------------------- #
# Issue #814: alignment v2 (parameter policy, scale audit, dynamics sentinel)
# --------------------------------------------------------------------------- #
def v2_common(**overrides) -> dict:
    payload = {
        "schema": "genrec.alignment/2",
        "adaptation": {
            "adaptation_level": "exact",
            "parameter_alignment": {
                "batch_size": {"paper": 128, "candidate": 4096, "reason": "single-card constraint"},
                "lr": {"paper": 3e-4, "candidate": 1e-3, "reason": "frozen protocol"},
                "step_per_epoch": {"paper": "per batch", "candidate": "per batch", "reason": "issue #814"},
                "loss_weights": {
                    "recon": {"paper": 1.0, "candidate": 1.0},
                    "align": {"paper": 1.0, "candidate": 1.0},
                    "unique": {"paper": 2.0, "candidate": 2.0},
                },
            },
        },
        "scale_audit": {
            "losses": {"recon": 1.0, "align": 0.1, "pred": 0.1, "unique": 0.05},
            "grad_norm_share": {"recon": 0.85, "align": 0.10, "pred": 0.03, "unique": 0.02},
        },
        "dynamics_sentinel": {
            "epochs": 50,
            "metrics": {"collision": 0.2, "active_codes": [256, 256, 256]},
        },
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key] = {**payload[key], **value}
        else:
            payload[key] = value
    return payload


def group_for(root: Path) -> dict:
    return audit_ten.audit(str(root))[0]


def test_v2_exact_alignment_with_balanced_scale_audit_is_aligned(tmp_path):
    root = make_repo(tmp_path)
    write_evidence(root, "ALIGNED", **v2_common())
    group = group_for(root)
    assert group["current"]["status"] == "ALIGNED"
    assert group["warnings"] == []


def test_v2_approximate_adaptation_requires_information_loss(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common["adaptation"]["adaptation_level"] = "approximate_adaptation"
    write_evidence(root, "ALIGNED", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")
    common["adaptation"]["information_loss"] = "categories replaced by nested KMeans pseudo-tags"
    write_evidence(root, "ALIGNED", name="evidence2", checked_at="2026-12-06T00:00:00Z", **common)
    assert status(root) == ("ALIGNED", "ALIGNED")


def test_v2_code_path_requires_parameter_alignment(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common["alignment"] = {"path": "code", "behaviors": [{"name": "vjp", "passed": True}]}
    common["adaptation"].pop("parameter_alignment")
    write_evidence(root, "ALIGNED", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")
    common["adaptation"]["parameter_alignment"] = v2_common()["adaptation"]["parameter_alignment"]
    write_evidence(root, "ALIGNED", name="evidence2", checked_at="2026-12-06T00:00:00Z", **common)
    assert status(root) == ("ALIGNED", "ALIGNED")


def test_v2_auxiliary_gradient_dominance_requires_review(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common["scale_audit"] = {
        "losses": {"recon": 0.01, "align": 25.0, "pred": 15.0},
        "grad_norm_share": {"recon": 0.01, "align": 0.98, "pred": 0.01},
    }
    write_evidence(root, "ALIGNED", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")
    common["scale_audit"]["normalization_checked"] = True
    common["scale_audit"]["imbalance_note"] = "InfoNCE over batch 4096 is expected to dominate; MSE口径 checked"
    write_evidence(root, "ALIGNED", name="evidence2", checked_at="2026-12-06T00:00:00Z", **common)
    assert status(root) == ("ALIGNED", "ALIGNED")


def test_v2_missing_scale_audit_is_unverified(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common.pop("scale_audit")
    write_evidence(root, "ALIGNED", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")


def test_v2_missing_dynamics_sentinel_only_warns(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common.pop("dynamics_sentinel")
    write_evidence(root, "ALIGNED", **common)
    group = group_for(root)
    assert group["current"]["status"] == "ALIGNED"
    assert any("dynamics_sentinel" in warning for warning in group["warnings"])


def test_v2_short_dynamics_sentinel_warns(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common["dynamics_sentinel"] = {"epochs": 10, "metrics": {"collision": 0.2}}
    write_evidence(root, "ALIGNED", **common)
    group = group_for(root)
    assert group["current"]["status"] == "ALIGNED"
    assert any("50-100" in warning for warning in group["warnings"])


def test_v1_legacy_evidence_remains_aligned(tmp_path):
    root = make_repo(tmp_path)
    write_evidence(root, "ALIGNED", adaptation={"note": "legacy evidence without v2 fields"})
    assert status(root) == ("ALIGNED", "ALIGNED")


# --------------------------------------------------------------------------- #
# Issue #816: close the v2 scale-audit loopholes and tighten the gates
# --------------------------------------------------------------------------- #
def test_v2_scale_audit_missing_primary_share_is_unverified(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common["scale_audit"] = {
        "losses": {"recon": 1.0, "align": 25.0},
        "grad_norm_share": {"align": 0.98, "pred": 0.02},
    }
    write_evidence(root, "ALIGNED", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")


def test_v2_scale_audit_missing_primary_loss_is_unverified(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common["scale_audit"] = {
        "losses": {"align": 25.0, "pred": 15.0},
        "grad_norm_share": {"recon": 0.02, "align": 0.98},
    }
    write_evidence(root, "ALIGNED", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")


def test_v2_loss_scalar_imbalance_requires_structured_review(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common["scale_audit"] = {
        "losses": {"recon": 0.01, "align": 25.0},
        "grad_norm_share": {"recon": 0.90, "align": 0.10},
    }
    write_evidence(root, "ALIGNED", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")
    # "reviewed" alone is no longer a valid exemption.
    common["scale_audit"]["reviewed"] = True
    common["scale_audit"]["imbalance_note"] = "checked"
    write_evidence(root, "ALIGNED", name="evidence2", checked_at="2026-12-06T00:00:00Z", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")
    # Structured fields are required.
    common["scale_audit"]["normalization_checked"] = True
    write_evidence(root, "ALIGNED", name="evidence3", checked_at="2026-12-07T00:00:00Z", **common)
    assert status(root) == ("ALIGNED", "ALIGNED")


def test_v2_paper_path_requires_all_four_parameter_keys(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common["adaptation"].pop("parameter_alignment")
    write_evidence(root, "ALIGNED", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")
    partial = {"batch_size": {"paper": 128, "candidate": 4096}, "lr": {"paper": 3e-4, "candidate": 1e-3}}
    common["adaptation"]["parameter_alignment"] = partial
    write_evidence(root, "ALIGNED", name="evidence2", checked_at="2026-12-06T00:00:00Z", **common)
    assert status(root) == ("UNVERIFIED", "UNVERIFIED")
    common["adaptation"]["parameter_alignment"] = v2_common()["adaptation"]["parameter_alignment"]
    write_evidence(root, "ALIGNED", name="evidence3", checked_at="2026-12-07T00:00:00Z", **common)
    assert status(root) == ("ALIGNED", "ALIGNED")


def test_v2_dynamics_degeneration_warns(tmp_path):
    root = make_repo(tmp_path)
    common = v2_common()
    common["dynamics_sentinel"] = {
        "epochs": 50,
        "metrics": {"collision": 0.73, "K_eff": 1.0, "active_codes": [14, 209, 2676]},
    }
    write_evidence(root, "ALIGNED", **common)
    group = group_for(root)
    assert group["current"]["status"] == "ALIGNED"
    assert any("collision" in warning for warning in group["warnings"])
    assert any("K_eff" in warning for warning in group["warnings"])
