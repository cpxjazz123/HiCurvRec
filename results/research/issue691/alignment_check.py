#!/usr/bin/env python3
"""Issue #691 alignment evidence: equation (13) HaMR group reduction.

Reference: QuaSID arXiv:2603.00632v1 section 4.2.2 equation (13):
lambda_full/(|Omega_full|+eps) * sum full hinges
+ lambda_partial/(|Omega_partial|+eps) * sum partial hinges, eps > 0.
The paper leaves eps open; the candidate fixes 1e-6, casts the integer count
to the distance dtype, and keeps zero-hinge qualified pairs in the count.

The checks use the candidate's real ``quasid.hamr_loss`` call.  The reference
side is an independent mask/hinge implementation that uses the same explicit
N+epsilon denominators; the old N denominator is reported for the 5x-style
weight comparisons and for the high-precision old/new difference.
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
BASE_COMMIT = "550932b2b09a21177970a153f70d334f7744aeb2"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_quasid2_rq/alignment")
MD = "reprodce_data/md/03_QuaSID.md"
SOURCES = "reprodce_data/SOURCES.md"

sys.path.insert(0, str(TREE))
import quasid  # noqa: E402

EPS = 1e-6
M_FULL = 0.8
M_PARTIAL = 0.5
W_FULL = 0.2
W_PARTIAL = 0.1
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


def _pair_at(distance: float, angle: float = 0.0, dtype=torch.float64) -> torch.Tensor:
    cos = 1.0 - float(distance)
    sin = math.sqrt(max(0.0, 1.0 - cos * cos))
    c, s = math.cos(angle), math.sin(angle)
    first = torch.tensor([c, s], dtype=dtype)
    second = torch.tensor([cos * c - sin * s, cos * s + sin * c], dtype=dtype)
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
                    positive_pairs: torch.Tensor | None = None,
                    eps: float = EPS) -> torch.Tensor:
    if positive_pairs is None:
        positive_pairs = torch.empty((0, 2), dtype=torch.long)
    e = F.normalize(z, dim=-1)
    dist = 1.0 - e @ e.t()
    hamming = (sids.unsqueeze(0) != sids.unsqueeze(1)).sum(-1).float()
    mask = _reference_mask(item_ids, positive_pairs)
    full = ((hamming == 0) & (mask > 0)).float()
    partial = ((hamming > 0) & (hamming <= quasid.HAMMING_RADIUS) & (mask > 0)).float()
    count_full = full.sum().to(dist.dtype) + eps
    count_partial = partial.sum().to(dist.dtype) + eps
    loss_full = (full * F.relu(M_FULL - dist)).sum() / count_full
    loss_partial = (partial * F.relu(M_PARTIAL - dist)).sum() / count_partial
    return W_FULL * loss_full + W_PARTIAL * loss_partial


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
        "artifact": "results/research/issue691/REPORT.md",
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


def check_epsilon_and_group_denominators() -> None:
    constants_ok = (math.isclose(quasid.HAMR_EPSILON, EPS, abs_tol=0.0)
                    and quasid.HAMR_EPSILON > 0)
    full = _hamr(_pair_at(0.6, 0.7), torch.tensor([[0, 0, 0], [0, 0, 0]]),
                 torch.tensor([1, 2]))
    partial = _hamr(_pair_at(0.4, 0.7), torch.tensor([[0, 0, 0], [0, 0, 1]]),
                    torch.tensor([1, 2]))
    expected_full = W_FULL * (2 * 0.2) / (2 + EPS)
    expected_partial = W_PARTIAL * (2 * 0.1) / (2 + EPS)
    old_full = W_FULL * (2 * 0.2) / 2
    old_partial = W_PARTIAL * (2 * 0.1) / 2
    error = max(abs(float(full) - expected_full),
                abs(float(partial) - expected_partial))
    detected = (old_full - expected_full > 1e-8
                and old_partial - expected_partial > 1e-9
                and float(full) < old_full - 1e-9
                and float(partial) < old_partial - 1e-10)
    _add(
        "epsilon_and_group_denominators",
        "two ordered full pairs at cosine distance 0.6 and two ordered partial "
        "pairs at 0.4; float64 reference",
        f"Eq. (13) N+eps denominators: full {expected_full:.12f}, "
        f"partial {expected_partial:.12f} (eps={EPS}); old N denominators "
        f"{old_full:.12f} / {old_partial:.12f}",
        f"epsilon={quasid.HAMR_EPSILON}; full={float(full):.12f}, "
        f"partial={float(partial):.12f}; high-precision difference detected={detected}",
        error, THRESHOLD, constants_ok and error <= 1e-12 and detected,
    )


def check_zero_hinge_count() -> None:
    # Pair (0,1) active full hinge; pair (2,3) qualified full collision at 0.9
    # beyond the margin, so its hinge is zero but it remains in the count.
    z = torch.cat([_pair_at(0.0, 0.0), _pair_at(0.9, 1.3)])
    sids = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 1, 1], [1, 1, 1]])
    items = torch.arange(4)
    loss = _hamr(z, sids, items)
    expected = W_FULL * (2 * 0.8) / (4 + EPS)
    old = W_FULL * (2 * 0.8) / 4
    error = abs(float(loss) - expected)
    _add(
        "zero_hinge_qualified_pairs_stay_in_the_count",
        "two qualified full pairs; one active (distance 0) and one zero-hinge "
        "(distance 0.9); four ordered entries in the denominator",
        f"Eq. (13): 0.2*(2*0.8)/(4+eps) = {expected:.12f}; old denominator 4 "
        f"gives {old:.12f}",
        f"loss={float(loss):.12f}; zero-hinge pair counted={float(loss) < old - 1e-9}",
        error, THRESHOLD, error <= 1e-12 and float(loss) < old - 1e-9,
    )


def check_groups_with_different_counts() -> None:
    z = torch.cat([_pair_at(0.6, 0.0), _pair_at(0.7, 0.9),
                   _pair_at(0.4, 1.7)])
    sids = torch.tensor([[0, 0, 0], [0, 0, 0],
                         [1, 1, 1], [1, 1, 1],
                         [2, 2, 2], [2, 2, 3]])
    items = torch.arange(6)
    loss = _hamr(z, sids, items)
    expected_full = W_FULL * (2 * 0.2 + 2 * 0.1) / (4 + EPS)
    expected_partial = W_PARTIAL * (2 * 0.1) / (2 + EPS)
    old_full = W_FULL * (2 * 0.2 + 2 * 0.1) / 4
    old_partial = W_PARTIAL * (2 * 0.1) / 2
    error = abs(float(loss) - (expected_full + expected_partial))
    _add(
        "different_counts_use_their_own_denominators",
        "full group has 4 ordered entries and partial group 2; all cross pairs "
        "have Hamming 3 and are outside R=1",
        f"0.2*0.3/(4+eps) + 0.1*0.2/(2+eps) = "
        f"{expected_full + expected_partial:.12f}; old sum "
        f"{old_full + old_partial:.12f}",
        f"loss={float(loss):.12f}; difference detected="
        f"{float(loss) < old_full + old_partial - 1e-9}",
        error, THRESHOLD,
        error <= 1e-12 and float(loss) < old_full + old_partial - 1e-9,
    )


def check_empty_and_cvpm_groups() -> None:
    errors = []
    # Both groups empty: Hamming 2 is outside R=1.
    z = _pair_at(0.1, 0.4).requires_grad_(True)
    loss = _hamr(z, torch.tensor([[0, 0, 0], [0, 1, 1]]), torch.tensor([1, 2]))
    loss.backward()
    errors.extend([abs(float(loss)), float(z.grad.abs().sum())])

    # Full empty, partial present.
    z = _pair_at(0.4, 0.7)
    loss = _hamr(z, torch.tensor([[0, 0, 0], [0, 0, 1]]), torch.tensor([1, 2]))
    errors.append(abs(float(loss) - W_PARTIAL * (2 * 0.1) / (2 + EPS)))

    # Partial empty, full present.
    z = _pair_at(0.6, 0.7)
    loss = _hamr(z, torch.tensor([[0, 0, 0], [0, 0, 0]]), torch.tensor([1, 2]))
    errors.append(abs(float(loss) - W_FULL * (2 * 0.2) / (2 + EPS)))

    # CVPM constructed positive and repeated item: even at distance 0, the
    # groups are empty, so value and gradient are exactly zero.
    for items, pairs in ((torch.tensor([1, 2]), torch.tensor([[0, 1]])),
                         (torch.tensor([5, 5]), torch.empty((0, 2), dtype=torch.long))):
        z = _pair_at(0.0, 0.0).requires_grad_(True)
        sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
        loss = _hamr(z, sids, items, pairs)
        loss.backward()
        errors.extend([abs(float(loss)), float(z.grad.abs().sum())])
    error = max(errors)
    _add(
        "empty_and_cvpm_groups_are_exact_zero",
        "both empty; one empty with the other present; constructed positive and "
        "repeated item at distance 0",
        "empty groups have numerator 0 over 0+eps, so value and gradient are 0; "
        "the other group uses its own N+eps denominator",
        f"max value/gradient error {error:.3e}",
        error, THRESHOLD, error <= 1e-12,
    )


def check_real_path() -> None:
    model = _deterministic_rq()
    z = torch.tensor([[0.0, 0.01], [0.0, 0.02],
                      [0.6, 0.8], [0.6, 0.8]], requires_grad=True)
    model.train()
    sids_train = model.rq(z.detach())[3]
    model.eval()
    sids_eval = model.rq(z.detach())[3]
    codes_equal = torch.equal(sids_train, sids_eval)
    traces_equal = sids_train.tolist() == [[0, 0, 0], [0, 0, 0],
                                           [0, 0, 1], [0, 0, 1]]
    items = torch.arange(4)
    pairs = torch.empty((0, 2), dtype=torch.long)
    loss = _hamr(z, sids_train, items, pairs)
    loss.backward()
    z_ref = z.detach().clone().requires_grad_(True)
    ref = _reference_loss(z_ref, sids_train, items, pairs)
    ref.backward()
    mask_equal = torch.equal(quasid.cvpm_mask(items, pairs),
                             _reference_mask(items, pairs))
    expected = W_FULL * (0.8 * 4) / (4 + EPS) + W_PARTIAL * (0.3 * 8) / (8 + EPS)
    error = max(abs(float(loss) - float(ref)),
                abs(float(loss) - expected),
                float((z.grad - z_ref.grad).abs().max()),
                0.0 if (codes_equal and traces_equal and mask_equal) else 1.0)
    x = torch.randn(8, 8)
    export_equal = torch.equal(model.rq(model.encoder(x).detach())[3],
                               model.get_indices(x))
    error = max(error, 0.0 if export_equal else 1.0)
    _add(
        "real_training_dtype_and_rq_trainer_path",
        "candidate RQVAE float32 path with the traceable three-level codebook; "
        "full group 4 ordered entries, partial group 8",
        f"0.2*3.2/(4+eps) + 0.1*2.4/(8+eps) = {expected:.9f}; "
        "independent float32 reference and gradient, tolerance 1e-6",
        f"loss={float(loss):.9f}; error {error:.3e}; codes={codes_equal}, "
        f"traces={traces_equal}, mask={mask_equal}, export={export_equal}",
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
        "inherited_689_690_margins_weights_and_657_688_regressions",
        "full candidate test suite, including #690 weights, #689 margins, "
        "#688 hard codes, #687 equation (5b), #686 Swing and #657 masks",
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
        f"{TREE_REL}/tests/test_hamr_reduction.py",
        f"{TREE_REL}/tests/test_hamr_weights.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_the_denominator_and_tests_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only quasid.py and the three HaMR test files",
        ", ".join(changed),
        0.0, THRESHOLD, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_epsilon_and_group_denominators()
    check_zero_hinge_count()
    check_groups_with_different_counts()
    check_empty_and_cvpm_groups()
    check_real_path()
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
            "equations": "section 4.2.2 equation (13): each group divided by "
                         "|Omega| + epsilon, epsilon > 0; candidate epsilon=1e-6",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/quasid.py",
            "candidate_lines": "149-152",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue691/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue691.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
