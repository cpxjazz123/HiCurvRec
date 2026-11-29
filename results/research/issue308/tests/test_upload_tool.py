"""Issue #308: the archive tool's generation selection and drift re-certification."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
STAGE3 = REPO / "results/stage3_T5Train"


def _module():
    spec = importlib.util.spec_from_file_location(
        "upload_stage3_t", REPO / "results/research/issue139/upload_stage3.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["upload_stage3_t"] = module
    spec.loader.exec_module(module)
    return module


def test_ambiguous_arm_raises():
    module = _module()
    try:
        module._select_test_final("TIGER_2018_beh_rq")
    except ValueError as error:
        assert "ambiguous" in str(error)
    else:
        raise AssertionError("multi-generation arms must stay ambiguous by default")


def test_exact_generation_resolves():
    module = _module()
    final = module._select_test_final(
        "TIGER_2018_beh_rq", "Amazon_2018_Instruments/Nov-29-2026_18-06-33")
    block = json.loads(final.read_text())
    assert final.name == "test_final.json"
    assert block["sid_sha256"].startswith("a75ce44b")


def test_foreign_generation_rejected():
    module = _module()
    foreign = STAGE3 / "TIGER_2018_rq/logs/Amazon_2018_Instruments/Nov-29-2026_16-13-18"
    try:
        module._select_test_final("TIGER_2018_beh_rq", str(foreign))
    except ValueError as error:
        assert "outside the arm" in str(error)
    else:
        raise AssertionError("generations of other arms must be rejected")


def test_drift_diff_and_recertification():
    module = _module()
    run = "stage2_d53fd9d9f0424bf7aa96268ca69b4f39"
    result = REPO / "results/stage2_RQ-VAE/_runs" / run / "TIGER_2018_base_rq/result"
    binding = result / "archive_binding.json"
    sid, checkpoint = result / "item_sids.json", result / "rqvae_best.pth"
    workdir = REPO / "results/research/issue308/_test_stage"
    workdir.mkdir(parents=True, exist_ok=True)
    receipt, sources, drift, temporary = module._drifted_receipt(
        binding, sid, checkpoint, None, workdir)
    try:
        assert receipt["run_id"] == run
        assert "tools/research/rounds/baseline.py" in drift
        assert drift["tools/research/rounds/baseline.py"]["recorded"] != \
            drift["tools/research/rounds/baseline.py"]["current"]
        assert sources["archive_binding.json"] == binding
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
