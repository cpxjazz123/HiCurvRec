#!/usr/bin/env python3
"""Issue #693 alignment evidence: per-item reconstruction squared L2.

Reference: QuaSID arXiv:2603.00632v1 section 4.1 equation (5a): average over
the batch of a per-item L2 reconstruction loss.  The locked framework
reference (RQ-VAE-Recommender) sums squared differences over coordinates and
then averages over items.  The candidate's F.mse_loss also averaged over D
coordinates, shrinking the term and its direct encoder/decoder gradient by D.

The checks use the real RQVAE forward and the registry-built training
criterion; the reference side is an explicit per-item coordinate sum.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE_REL = "stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq"
TREE = REPO / TREE_REL
BASE_COMMIT = "e12f05b664203180860a9cc8174066dcb64280c8"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_quasid2_rq/alignment")
MD = "reprodce_data/md/03_QuaSID.md"
SOURCES = "reprodce_data/SOURCES.md"

sys.path.insert(0, str(TREE))
from losses import LOSSES, build_loss, quantization_total, reconstruction_loss  # noqa: E402
from model.model import RQVAE  # noqa: E402

THRESHOLD = 1e-6
BEHAVIORS: list[dict] = []


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_digest(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(
        path for path in tree.rglob("*.py")
        if "__pycache__" not in path.parts and "tests" not in path.parts
    )
    config = tree / "config/train_config.json"
    if config.is_file():
        files.append(config)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def _candidate() -> dict:
    config_path = TREE / "config/train_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    commit = subprocess.check_output(
        ["git", "-C", str(REPO), "log", "-1", "--format=%H", "--", TREE_REL],
        text=True).strip()
    return {
        "arm": "TIGER_2018_quasid2_rq",
        "tree": TREE_REL,
        "commit": commit,
        "source_digest": _source_digest(TREE),
        "config_sha256": _sha256(config_path),
        "config": config,
        "config_path": str(config_path),
    }


def _reference(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    squared = (reconstructed - target) ** 2
    if squared.dim() > 1:
        squared = squared.flatten(1).sum(dim=-1)
    return squared.mean()


def _add(name: str, given: str, reference: str, candidate: str,
         error: float, threshold: float, passed: bool, **extra) -> None:
    payload = {
        "name": name,
        "input": given,
        "reference": reference,
        "candidate": candidate,
        "max_abs_error": float(error),
        "threshold": float(threshold),
        "passed": bool(passed),
        "artifact": "results/research/issue693/REPORT.md",
    }
    payload.update(extra)
    BEHAVIORS.append(payload)
    print(("[PASS] " if passed else "[FAIL] ") + name)


def _model():
    config = SimpleNamespace(hidden_sizes=[8], codebook_dim=2, codebook_num=3,
                             codebook_size=2, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=8)
    with torch.no_grad():
        model.rq.vq_layers[0].embed.weight.zero_()
        model.rq.vq_layers[1].embed.weight.zero_()
        model.rq.vq_layers[2].embed.weight[0].zero_()
        model.rq.vq_layers[2].embed.weight[1].copy_(torch.tensor([0.6, 0.8]))
    return model


def _target():
    return torch.tensor(
        [[1.0, 0.5, 0.0, -1.0, 0.25, 0.75, -0.5, 0.0],
         [0.0, 1.0, -0.5, 0.25, 0.5, -1.0, 0.75, 0.0],
         [-1.0, 0.0, 0.5, 1.0, -0.25, 0.5, 0.0, 0.75],
         [0.25, -0.5, 1.0, 0.0, -1.0, 0.25, 0.5, 0.0]])


def check_values() -> None:
    errors = []
    ratios = []
    torch.manual_seed(0)
    for shape in ((5, 2), (4, 7)):
        reconstructed = torch.randn(*shape, dtype=torch.float64)
        target = torch.randn(*shape, dtype=torch.float64)
        got = reconstruction_loss(reconstructed, target)
        ref = _reference(reconstructed, target)
        mse = F.mse_loss(reconstructed, target)
        dim = shape[-1]
        errors.extend([abs(float(got) - float(ref)),
                       abs(float(mse) * dim - float(ref))])
        ratios.append(float(got) / float(mse))
    error = max(errors)
    _add(
        "per_item_squared_l2_values_2d_and_7d",
        "two independent 2-D and 7-D float64 examples with unequal per-item "
        "and per-coordinate errors",
        "mean over items of the coordinate sum of squared differences; old "
        "F.mse_loss is the reference divided by D",
        f"max value error {error:.3e}; got/MSE ratios {ratios[0]:.3f}, "
        f"{ratios[1]:.3f} (expected 2, 7)",
        error, 1e-12,
        error <= 1e-12 and math.isclose(ratios[0], 2.0, abs_tol=1e-12)
        and math.isclose(ratios[1], 7.0, abs_tol=1e-12),
    )


def check_gradients() -> None:
    torch.manual_seed(1)
    target = torch.randn(5, 7, dtype=torch.float64)
    reconstructed = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
    loss = reconstruction_loss(reconstructed, target)
    loss.backward()
    got = reconstructed.grad.clone()

    ref_input = reconstructed.detach().clone().requires_grad_(True)
    ref = _reference(ref_input, target)
    ref.backward()
    ref_grad = ref_input.grad.clone()

    mse_input = reconstructed.detach().clone().requires_grad_(True)
    mse = F.mse_loss(mse_input, target)
    mse.backward()
    mse_grad = mse_input.grad.clone()

    error = max(abs(float(loss) - float(ref)),
                float((got - ref_grad).abs().max()))
    ratio_ok = torch.allclose(mse_grad * 7.0, ref_grad, atol=1e-12)
    old_smaller = not torch.allclose(got, mse_grad, atol=1e-6)
    _add(
        "per_item_squared_l2_gradient_matches_the_reference",
        "5x7 float64 reconstruction with a nonzero error; direct input gradient",
        "gradient of the mean coordinate-sum squared L2; old MSE gradient is "
        "the reference multiplied by 1/D",
        f"max value/gradient error {error:.3e}; old/new 1/D relation={ratio_ok}, "
        f"old differs={old_smaller}",
        error, 1e-12, error <= 1e-12 and ratio_ok and old_smaller,
    )


def check_real_criterion() -> None:
    model = _model()
    target = _target()
    reconstructed, parts, _, sids = model(target)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    total, components = criterion(reconstructed, target, parts)
    reference = _reference(reconstructed, target)
    mse = F.mse_loss(reconstructed, target)
    quant_ok = torch.equal(components["quantization"],
                           quantization_total(parts, 0.25))
    error = max(abs(float(components["reconstruction"]) - float(reference)),
                abs(float(mse) * target.shape[1] - float(reference)))
    _add(
        "real_rqvae_forward_and_criterion",
        "actual RQVAE forward on four 8-D items and the registry-built "
        "reconstruction + equation-5b criterion",
        "per-item coordinate squared L2 averaged over the batch; old MSE is "
        "1/8 of it; quantization remains the direct equation (5b) value",
        f"reconstruction={float(components['reconstruction']):.9f}, "
        f"reference={float(reference):.9f}, MSE*8={float(mse) * 8:.9f}; "
        f"max error {error:.3e}; quantization exact={quant_ok}",
        error, THRESHOLD,
        error <= THRESHOLD and quant_ok and torch.isfinite(total),
    )


def check_real_gradients() -> None:
    model = _model()
    target = _target()
    reconstructed, parts, _, _ = model(target)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    _, components = criterion(reconstructed, target, parts)

    model.zero_grad(set_to_none=True)
    components["reconstruction"].backward(retain_graph=True)
    got = {name: param.grad.clone() for name, param in model.named_parameters()
           if param.grad is not None}
    model.zero_grad(set_to_none=True)
    reference = _reference(reconstructed, target)
    reference.backward()
    expected = {name: param.grad.clone() for name, param in model.named_parameters()
                if param.grad is not None}
    keys = set(got) & set(expected)
    error = max((float((got[name] - expected[name]).abs().max()) for name in keys),
                default=0.0)
    encoder_decoder = [name for name in keys if name.startswith(("encoder.", "decoder."))]
    _add(
        "real_encoder_decoder_gradients_match",
        "actual RQVAE forward; backward of the reconstruction component only",
        "direct gradient of the per-item squared L2 reference",
        f"max gradient error {error:.3e}; parameter sets equal={set(got) == set(expected)}; "
        f"encoder/decoder parameters={len(encoder_decoder)}",
        error, THRESHOLD,
        error <= THRESHOLD and set(got) == set(expected) and len(encoder_decoder) > 0,
    )


def check_hard_codes() -> None:
    model = _model()
    target = _target()
    model.train()
    _, _, _, forward_sids = model(target)
    z = model.encoder(target)
    train_codes = model.rq(z.detach())[3]
    model.eval()
    eval_codes = model.rq(z.detach())[3]
    export_codes = model.get_indices(target)
    passed = (torch.equal(train_codes, eval_codes)
              and torch.equal(train_codes, forward_sids)
              and torch.equal(export_codes, forward_sids))
    _add(
        "hard_codes_residual_and_export_unchanged",
        "same tiny RQVAE and target batch; train/eval/export code paths",
        "the reconstruction reduction must not change hard codes or residuals",
        f"train=eval={torch.equal(train_codes, eval_codes)}, "
        f"train=forward={torch.equal(train_codes, forward_sids)}, "
        f"export=forward={torch.equal(export_codes, forward_sids)}",
        0.0, 0.0, passed,
        codes=forward_sids.tolist(),
    )


def check_registry() -> None:
    spec = LOSSES["reconstruction"]["spec"]
    passed = (spec.get("form") == "per_item_squared_l2"
              and LOSSES["reconstruction"]["function"] is reconstruction_loss)
    _add(
        "reconstruction_registry_names_the_per_item_rule",
        "losses.LOSSES['reconstruction'] registry entry used by the trainer",
        "the registered formula is the per-item coordinate squared L2",
        f"spec form={spec.get('form')!r}",
        0.0, 0.0, passed,
    )


def check_regressions() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        cwd=TREE, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_692_691_690_689_688_687_686_657_regressions",
        "full candidate test suite, including unequal chunk weights, HaMR "
        "reduction/weights/margins, equation 5b, Swing and CVPM",
        "all tests pass",
        tail,
        0.0, THRESHOLD, passed,
        command=f"{sys.executable} -m pytest tests -q (cwd={TREE_REL})",
    )


def check_isolation() -> None:
    changed = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", BASE_COMMIT,
         "--", TREE_REL], text=True).strip().splitlines()
    expected = [
        f"{TREE_REL}/losses/__init__.py",
        f"{TREE_REL}/losses/reconstruction.py",
        f"{TREE_REL}/tests/test_reconstruction_l2.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_reconstruction_and_its_test_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only losses/reconstruction.py, losses/__init__.py and the new test",
        ", ".join(changed),
        0.0, THRESHOLD, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_values()
    check_gradients()
    check_real_criterion()
    check_real_gradients()
    check_hard_codes()
    check_registry()
    check_regressions()
    check_isolation()

    failed = [behavior["name"] for behavior in BEHAVIORS if not behavior["passed"]]
    verdict = "ALIGNED" if not failed else "MISALIGNED"
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "candidate": candidate,
        "reference": {
            "id": "arXiv:2603.00632v1",
            "artifacts": [
                {"path": MD, "sha256": _sha256(REPO / MD)},
                {"path": SOURCES, "sha256": _sha256(REPO / SOURCES)},
            ],
            "equations": "section 4.1 equation (5a): per-item L2 reconstruction "
                         "averaged over the batch; locked RQ-VAE-Recommender "
                         "sums squared differences over coordinates",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/losses/reconstruction.py",
            "candidate_lines": "17-29",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue693/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue693.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
