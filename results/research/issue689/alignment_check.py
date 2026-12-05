#!/usr/bin/env python3
"""Issue #689 alignment evidence: the paper's offline HaMR margins.

Reference: QuaSID arXiv:2603.00632v1, section 4.2.2 equations (11)-(12) and
Appendix A.2: offline R=1, m_full=0.8, m_partial=0.5.  The candidate had
0.5/0.3, so a fully colliding pair at cosine distance 0.6 and a partially
colliding pair at 0.4 had a zero hinge and no encoder gradient.

The checks use the candidate's real ``quasid.hamr_loss`` call (and, for the
real-RQ behaviour, the candidate RQVAE's quantizer with a traceable codebook).
The reference side is an independent implementation of the mask, hinge and
reduction that substitutes 0.8/0.5 directly.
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
BASE_COMMIT = "aa3b06728e97aa55836e59f42a863b927fad2842"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_quasid2_rq/alignment")
MD = "reprodce_data/md/03_QuaSID.md"
SOURCES = "reprodce_data/SOURCES.md"

sys.path.insert(0, str(TREE))
import quasid  # noqa: E402

M_FULL = 0.8
M_PARTIAL = 0.5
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


def _pair_at(distance: float, angle: float = 0.0) -> torch.Tensor:
    cos = 1.0 - float(distance)
    sin = math.sqrt(max(0.0, 1.0 - cos * cos))
    c, s = math.cos(angle), math.sin(angle)
    first = torch.tensor([c, s])
    second = torch.tensor([cos * c - sin * s, cos * s + sin * c])
    return torch.stack([first, second])


def _reference_mask(item_ids: torch.Tensor, positive_pairs: torch.Tensor) -> torch.Tensor:
    n = item_ids.numel()
    mask = torch.ones(n, n)
    for i in range(n):
        for j in range(n):
            if i == j or int(item_ids[i]) == int(item_ids[j]):
                mask[i, j] = 0.0
    for row, col in positive_pairs.tolist():
        mask[row, col] = 0.0
        mask[col, row] = 0.0
    return mask


def _reference_loss(z: torch.Tensor, sids: torch.Tensor, item_ids: torch.Tensor,
                    positive_pairs: torch.Tensor | None = None) -> torch.Tensor:
    if positive_pairs is None:
        positive_pairs = torch.empty((0, 2), dtype=torch.long)
    e = F.normalize(z, dim=-1)
    dist = 1.0 - e @ e.t()
    hamming = (sids.unsqueeze(0) != sids.unsqueeze(1)).sum(-1).float()
    mask = _reference_mask(item_ids, positive_pairs)
    full = ((hamming == 0) & (mask > 0)).float()
    partial = ((hamming > 0) & (hamming <= quasid.HAMMING_RADIUS) & (mask > 0)).float()
    loss_full = (full * F.relu(M_FULL - dist)).sum() / full.sum().clamp_min(1)
    loss_partial = (partial * F.relu(M_PARTIAL - dist)).sum() / partial.sum().clamp_min(1)
    return quasid.LAMBDA_FULL * loss_full + quasid.LAMBDA_PARTIAL * loss_partial


def _hamr(z: torch.Tensor, sids: torch.Tensor, item_ids: torch.Tensor,
          positive_pairs: torch.Tensor | None = None) -> torch.Tensor:
    if positive_pairs is None:
        positive_pairs = torch.empty((0, 2), dtype=torch.long)
    return quasid.hamr_loss(z, sids, item_ids, positive_pairs)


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
        "artifact": "results/research/issue689/REPORT.md",
    }
    payload.update(extra)
    BEHAVIORS.append(payload)
    print(("[PASS] " if passed else "[FAIL] ") + name)


def _deterministic_rq():
    from model.model import RQVAE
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


def check_margins_and_single_pairs() -> None:
    ok = (math.isclose(quasid.MARGIN_FULL, M_FULL, abs_tol=1e-12)
          and math.isclose(quasid.MARGIN_PARTIAL, M_PARTIAL, abs_tol=1e-12)
          and quasid.HAMMING_RADIUS == 1)
    full_z = _pair_at(0.6, 0.3)
    full_loss = _hamr(full_z, torch.tensor([[0, 0, 0], [0, 0, 0]]),
                      torch.tensor([1, 2]))
    partial_z = _pair_at(0.4, 0.3)
    partial_loss = _hamr(partial_z, torch.tensor([[0, 0, 0], [0, 0, 1]]),
                         torch.tensor([1, 2]))
    expected_full = quasid.LAMBDA_FULL * (M_FULL - 0.6)
    expected_partial = quasid.LAMBDA_PARTIAL * (M_PARTIAL - 0.4)
    old_full = quasid.LAMBDA_FULL * max(0.0, 0.5 - 0.6)
    old_partial = quasid.LAMBDA_PARTIAL * max(0.0, 0.3 - 0.4)
    error = max(abs(float(full_loss) - expected_full),
                abs(float(partial_loss) - expected_partial))
    _add(
        "paper_offline_margins_restored",
        "single eligible full pair at cosine distance 0.6 and partial pair at 0.4; "
        "same item ids, no constructed positives",
        f"App. A.2: m_full=0.8 -> {expected_full:.6f}; m_partial=0.5 -> "
        f"{expected_partial:.6f} (lambda_full={quasid.LAMBDA_FULL}, "
        f"lambda_partial={quasid.LAMBDA_PARTIAL})",
        f"MARGIN_FULL={quasid.MARGIN_FULL}, MARGIN_PARTIAL={quasid.MARGIN_PARTIAL}; "
        f"full={float(full_loss):.6f}, partial={float(partial_loss):.6f}; "
        f"old margins would give {old_full:.6f} and {old_partial:.6f}",
        error, THRESHOLD, ok and error <= THRESHOLD,
        old_full=old_full, old_partial=old_partial,
    )


def check_boundaries() -> None:
    errors = []
    for distance, hinge in ((0.8, 0.0), (0.799, 0.001), (0.9, 0.0)):
        loss = _hamr(_pair_at(distance), torch.tensor([[0, 0, 0], [0, 0, 0]]),
                     torch.tensor([1, 2]))
        errors.append(abs(float(loss) - quasid.LAMBDA_FULL * hinge))
    for distance, hinge in ((0.5, 0.0), (0.499, 0.001), (0.6, 0.0)):
        loss = _hamr(_pair_at(distance), torch.tensor([[0, 0, 0], [0, 0, 1]]),
                     torch.tensor([1, 2]))
        errors.append(abs(float(loss) - quasid.LAMBDA_PARTIAL * hinge))
    error = max(errors)
    _add(
        "hinge_zero_at_and_beyond_paper_margin",
        "full distances 0.8/0.799/0.9; partial distances 0.5/0.499/0.6",
        "max(0, 0.8 - D) and max(0, 0.5 - D) at the fixed weights",
        f"max absolute hinge error {error:.3e}",
        error, THRESHOLD, error <= THRESHOLD,
    )


def check_gradients() -> None:
    errors = []
    nonzero = True
    for distance, sids in ((0.6, [[0, 0, 0], [0, 0, 0]]),
                           (0.4, [[0, 0, 0], [0, 0, 1]])):
        z = _pair_at(distance, 0.7).requires_grad_(True)
        sids_t = torch.tensor(sids)
        items = torch.tensor([1, 2])
        loss = _hamr(z, sids_t, items)
        loss.backward()
        z_ref = _pair_at(distance, 0.7).requires_grad_(True)
        ref = _reference_loss(z_ref, sids_t, items)
        ref.backward()
        errors.append(abs(float(loss) - float(ref)))
        errors.append(float((z.grad - z_ref.grad).abs().max()))
        nonzero = nonzero and bool(z.grad[0].abs().sum() > 0) and bool(
            z.grad[1].abs().sum() > 0)
    error = max(errors)
    _add(
        "noncollinear_encoder_gradient_matches_equation_12",
        "eligible full pair at 0.6 and partial pair at 0.4, angle 0.7, "
        "same upstream gradient",
        "independent autograd of the paper hinge with 0.8 and 0.5",
        f"max value/gradient error {error:.3e}; both sides nonzero={nonzero}",
        error, THRESHOLD, error <= THRESHOLD and nonzero,
    )


def check_exclusions() -> None:
    errors = []
    cases = []
    z = _pair_at(0.1).requires_grad_(True)
    sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
    loss = _hamr(z, sids, torch.tensor([1, 2]), torch.tensor([[0, 1]]))
    loss.backward()
    errors.append(abs(float(loss)))
    errors.append(float(z.grad.abs().sum()))
    cases.append("constructed positive")

    z = _pair_at(0.1).requires_grad_(True)
    loss = _hamr(z, sids, torch.tensor([5, 5]))
    loss.backward()
    errors.append(abs(float(loss)))
    errors.append(float(z.grad.abs().sum()))
    cases.append("repeated item id")

    z = _pair_at(0.1).requires_grad_(True)
    loss = _hamr(z, torch.tensor([[0, 0, 0], [0, 1, 1]]), torch.tensor([1, 2]))
    loss.backward()
    errors.append(abs(float(loss)))
    errors.append(float(z.grad.abs().sum()))
    cases.append("Hamming 2 beyond R=1")

    error = max(errors)
    _add(
        "cvpm_excluded_and_out_of_radius_pairs_stay_zero",
        "; ".join(cases) + " at cosine distance 0.1",
        "CVPM gate M_ij and Hamming radius R=1 exclude these pairs from "
        "equations (11)-(12)",
        f"max |loss| or |gradient| {error:.3e}",
        error, THRESHOLD, error <= THRESHOLD,
    )


def check_reduction_and_weights() -> None:
    z = torch.cat([_pair_at(0.6, 0.0), _pair_at(0.7, 0.9),
                   _pair_at(0.4, 1.7)]).requires_grad_(True)
    sids = torch.tensor([[0, 0, 0], [0, 0, 0],
                         [1, 1, 1], [1, 1, 1],
                         [2, 2, 2], [2, 2, 3]])
    items = torch.arange(6)
    loss = _hamr(z, sids, items)
    loss.backward()
    z_ref = torch.cat([_pair_at(0.6, 0.0), _pair_at(0.7, 0.9),
                       _pair_at(0.4, 1.7)]).requires_grad_(True)
    ref = _reference_loss(z_ref, sids, items)
    ref.backward()
    full = quasid.LAMBDA_FULL * ((0.2 + 0.2 + 0.1 + 0.1) / 4.0)
    partial = quasid.LAMBDA_PARTIAL * ((0.1 + 0.1) / 2.0)
    error = max(abs(float(loss) - (full + partial)),
                abs(float(loss) - float(ref)),
                float((z.grad - z_ref.grad).abs().max()))
    nonzero = all(bool(z.grad[row].abs().sum() > 0) for row in range(6))
    _add(
        "fixed_reduction_weights_and_combined_gradient",
        "two full pairs (0.6, 0.7) and one partial pair (0.4); masks unchanged",
        f"lambda_full*mean(hinge_full) + lambda_partial*mean(hinge_partial) = "
        f"{full + partial:.6f}; independent reference and gradient",
        f"candidate {float(loss):.6f}; max error {error:.3e}; all rows nonzero={nonzero}",
        error, THRESHOLD, error <= THRESHOLD and nonzero,
    )


def check_real_rq_path() -> None:
    model = _deterministic_rq()
    z = torch.tensor([[0.0, 0.01], [0.0, 0.02],
                      [0.6, 0.8], [0.6, 0.8]], requires_grad=True)
    model.train()
    sids_train = model.rq(z.detach())[3]
    model.eval()
    sids_eval = model.rq(z.detach())[3]
    codes_equal = torch.equal(sids_train, sids_eval)
    expected_sids = [[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 1]]
    traces_equal = sids_train.tolist() == expected_sids
    items = torch.arange(4)
    pairs = torch.empty((0, 2), dtype=torch.long)
    loss = _hamr(z, sids_train, items, pairs)
    loss.backward()
    z_ref = z.detach().clone().requires_grad_(True)
    ref = _reference_loss(z_ref, sids_train, items, pairs)
    ref.backward()
    mask_equal = torch.equal(quasid.cvpm_mask(items, pairs),
                             _reference_mask(items, pairs))
    error = max(abs(float(loss) - 0.95), abs(float(loss) - float(ref)),
                float((z.grad - z_ref.grad).abs().max()),
                0.0 if (codes_equal and traces_equal and mask_equal) else 1.0)
    x = torch.randn(8, 8)
    manual = model.rq(model.encoder(x).detach())[3]
    exported = model.get_indices(x)
    export_equal = torch.equal(manual, exported)
    error = max(error, 0.0 if export_equal else 1.0)
    _add(
        "real_rq_trainer_path_hard_codes_and_paper_margins",
        "candidate RQVAE with a traceable three-level codebook; two full pairs "
        "and eight ordered partial pairs at 0.2 cosine distance",
        "equations (11)-(12) with 0.8/0.5: full 0.8, partial 0.15, total 0.95; "
        "same hard codes in train/eval/export",
        f"loss {float(loss):.6f}; codes_equal={codes_equal}, "
        f"traces_equal={traces_equal}, mask_equal={mask_equal}, "
        f"export_equal={export_equal}; max error {error:.3e}",
        error, THRESHOLD,
        error <= THRESHOLD and codes_equal and traces_equal and mask_equal
        and export_equal,
    )


def check_regressions() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        cwd=TREE, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_657_686_687_688_regressions",
        "full candidate test suite, including #657 masks, #686 Swing, "
        "#687 equation (5b), #688 hard codes, and #689 margins",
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
        f"{TREE_REL}/quasid.py",
        f"{TREE_REL}/tests/test_hamr_margins.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_the_two_margins_and_their_test_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only quasid.py (two margins/docstring) and tests/test_hamr_margins.py",
        ", ".join(changed),
        0.0, THRESHOLD, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_margins_and_single_pairs()
    check_boundaries()
    check_gradients()
    check_exclusions()
    check_reduction_and_weights()
    check_real_rq_path()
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
            "equations": "section 4.2.2 eqs. (11)-(12); appendix A.2 offline margins",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/quasid.py",
            "candidate_lines": "25-26",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue689/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue689.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
