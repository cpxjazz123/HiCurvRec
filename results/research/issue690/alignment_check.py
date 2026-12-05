#!/usr/bin/env python3
"""Issue #690 alignment evidence: the paper's public HaMR weights.

Reference: QuaSID arXiv:2603.00632v1 section 4.2.2, section 5.6 and Appendix
A.2.  The public Amazon-Beauty reference fixes lambda_full=0.2 and
lambda_partial=0.1; the candidate used 1.0/0.5, a uniform five-times larger
HaMR contribution with the same margins, masks, hard codes and reduction.

The checks use the candidate's real ``quasid.hamr_loss`` call (and the real
RQVAE quantizer with a traceable codebook for the trainer path).  The
reference side is an independent mask/hinge/reduction implementation that
substitutes 0.2/0.1 (and 1.0/0.5 for the old comparison).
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
BASE_COMMIT = "e63f61ab985d2f6dfb5c91e599c8638f49fc0f3c"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_quasid2_rq/alignment")
MD = "reprodce_data/md/03_QuaSID.md"
SOURCES = "reprodce_data/SOURCES.md"

sys.path.insert(0, str(TREE))
import quasid  # noqa: E402

M_FULL = 0.8
M_PARTIAL = 0.5
W_FULL = 0.2
W_PARTIAL = 0.1
OLD_W_FULL = 1.0
OLD_W_PARTIAL = 0.5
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
                    positive_pairs: torch.Tensor | None = None,
                    w_full: float = W_FULL,
                    w_partial: float = W_PARTIAL) -> torch.Tensor:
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
    return w_full * loss_full + w_partial * loss_partial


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
        "artifact": "results/research/issue690/REPORT.md",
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


def check_weights_and_single_pairs() -> None:
    constants_ok = (math.isclose(quasid.LAMBDA_FULL, W_FULL, abs_tol=1e-12)
                    and math.isclose(quasid.LAMBDA_PARTIAL, W_PARTIAL, abs_tol=1e-12)
                    and math.isclose(quasid.MARGIN_FULL, M_FULL, abs_tol=1e-12)
                    and math.isclose(quasid.MARGIN_PARTIAL, M_PARTIAL, abs_tol=1e-12)
                    and quasid.HAMMING_RADIUS == 1)
    full = _hamr(_pair_at(0.6, 0.3),
                 torch.tensor([[0, 0, 0], [0, 0, 0]]), torch.tensor([1, 2]))
    partial = _hamr(_pair_at(0.4, 0.3),
                    torch.tensor([[0, 0, 0], [0, 0, 1]]), torch.tensor([1, 2]))
    expected_full = W_FULL * (M_FULL - 0.6)
    expected_partial = W_PARTIAL * (M_PARTIAL - 0.4)
    old_full = OLD_W_FULL * (M_FULL - 0.6)
    old_partial = OLD_W_PARTIAL * (M_PARTIAL - 0.4)
    error = max(abs(float(full) - expected_full),
                abs(float(partial) - expected_partial))
    ratio_ok = (math.isclose(old_full / float(full), 5.0, abs_tol=1e-5)
                and math.isclose(old_partial / float(partial), 5.0, abs_tol=1e-5))
    _add(
        "public_reference_weights_restored",
        "single eligible full pair at cosine distance 0.6 and partial pair at 0.4; "
        "same hard SIDs, codebook, encoder weights and upstream gradient",
        f"section 5.6: lambda_full=0.2 -> {expected_full:.6f}; "
        f"lambda_partial=0.1 -> {expected_partial:.6f}",
        f"LAMBDA_FULL={quasid.LAMBDA_FULL}, LAMBDA_PARTIAL={quasid.LAMBDA_PARTIAL}; "
        f"full={float(full):.6f}, partial={float(partial):.6f}; "
        f"old weights would give {old_full:.6f} / {old_partial:.6f}",
        error, THRESHOLD, constants_ok and error <= THRESHOLD and ratio_ok,
        old_full=old_full, old_partial=old_partial, ratio_five=ratio_ok,
    )


def check_full_weight() -> None:
    sids = torch.tensor([[0, 0, 0], [0, 0, 0]])
    items = torch.tensor([1, 2])
    z = _pair_at(0.6, 0.7).requires_grad_(True)
    loss = _hamr(z, sids, items)
    loss.backward()
    z_ref = _pair_at(0.6, 0.7).requires_grad_(True)
    ref = _reference_loss(z_ref, sids, items)
    ref.backward()
    z_old = _pair_at(0.6, 0.7).requires_grad_(True)
    old = _reference_loss(z_old, sids, items, w_full=OLD_W_FULL,
                          w_partial=OLD_W_PARTIAL)
    old.backward()
    error = max(abs(float(loss) - 0.04), abs(float(loss) - float(ref)),
                float((z.grad - z_ref.grad).abs().max()))
    ratio_ok = (math.isclose(float(old) / float(loss), 5.0, abs_tol=1e-5)
                and float((z_old.grad / 5.0 - z.grad).abs().max()) <= THRESHOLD)
    _add(
        "full_weight_is_one_fifth_with_matching_gradient",
        "one full collision at distance 0.6, non-collinear unit directions",
        "0.2 * max(0, 0.8 - 0.6) = 0.04 and its gradient; old 1.0 gives 0.20",
        f"loss {float(loss):.6f}, old {float(old):.6f}, ratio 5={ratio_ok}; "
        f"value/gradient error {error:.3e}",
        error, THRESHOLD, error <= THRESHOLD and ratio_ok,
    )


def check_partial_weight() -> None:
    sids = torch.tensor([[0, 0, 0], [0, 0, 1]])
    items = torch.tensor([1, 2])
    z = _pair_at(0.4, 0.7).requires_grad_(True)
    loss = _hamr(z, sids, items)
    loss.backward()
    z_ref = _pair_at(0.4, 0.7).requires_grad_(True)
    ref = _reference_loss(z_ref, sids, items)
    ref.backward()
    z_old = _pair_at(0.4, 0.7).requires_grad_(True)
    old = _reference_loss(z_old, sids, items, w_full=OLD_W_FULL,
                          w_partial=OLD_W_PARTIAL)
    old.backward()
    error = max(abs(float(loss) - 0.01), abs(float(loss) - float(ref)),
                float((z.grad - z_ref.grad).abs().max()))
    ratio_ok = (math.isclose(float(old) / float(loss), 5.0, abs_tol=1e-5)
                and float((z_old.grad / 5.0 - z.grad).abs().max()) <= THRESHOLD)
    _add(
        "partial_weight_is_one_fifth_with_matching_gradient",
        "one partial collision at distance 0.4, non-collinear unit directions",
        "0.1 * max(0, 0.5 - 0.4) = 0.01 and its gradient; old 0.5 gives 0.05",
        f"loss {float(loss):.6f}, old {float(old):.6f}, ratio 5={ratio_ok}; "
        f"value/gradient error {error:.3e}",
        error, THRESHOLD, error <= THRESHOLD and ratio_ok,
    )


def check_combined() -> None:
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
    z_old = torch.cat([_pair_at(0.6, 0.0), _pair_at(0.7, 0.9),
                       _pair_at(0.4, 1.7)]).requires_grad_(True)
    old = _reference_loss(z_old, sids, items, w_full=OLD_W_FULL,
                          w_partial=OLD_W_PARTIAL)
    old.backward()
    full = W_FULL * ((0.2 + 0.2 + 0.1 + 0.1) / 4.0)
    partial = W_PARTIAL * ((0.1 + 0.1) / 2.0)
    error = max(abs(float(loss) - (full + partial)),
                abs(float(loss) - float(ref)),
                float((z.grad - z_ref.grad).abs().max()))
    ratio_ok = (math.isclose(float(old) / float(loss), 5.0, abs_tol=1e-5)
                and float((z_old.grad / 5.0 - z.grad).abs().max()) <= THRESHOLD)
    nonzero = all(bool(z.grad[row].abs().sum() > 0) for row in range(6))
    _add(
        "combined_reduction_is_one_fifth_and_gradient_matches",
        "two full pairs (0.6, 0.7) and one partial pair (0.4); fixed masks",
        f"0.2*mean(full hinge) + 0.1*mean(partial hinge) = {full + partial:.6f}; "
        "old weights give 0.20",
        f"candidate {float(loss):.6f}, old {float(old):.6f}; error {error:.3e}; "
        f"ratio 5={ratio_ok}, all rows nonzero={nonzero}",
        error, THRESHOLD, error <= THRESHOLD and ratio_ok and nonzero,
    )


def check_real_rq() -> None:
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
    z_old = z.detach().clone().requires_grad_(True)
    old = _reference_loss(z_old, sids_train, items, pairs,
                          w_full=OLD_W_FULL, w_partial=OLD_W_PARTIAL)
    old.backward()
    mask_equal = torch.equal(quasid.cvpm_mask(items, pairs),
                             _reference_mask(items, pairs))
    error = max(abs(float(loss) - 0.19), abs(float(loss) - float(ref)),
                float((z.grad - z_ref.grad).abs().max()),
                0.0 if (codes_equal and traces_equal and mask_equal) else 1.0)
    ratio_ok = (math.isclose(float(old) / float(loss), 5.0, abs_tol=1e-5)
                and float((z_old.grad / 5.0 - z.grad).abs().max()) <= THRESHOLD)
    x = torch.randn(8, 8)
    export_equal = torch.equal(model.rq(model.encoder(x).detach())[3],
                               model.get_indices(x))
    error = max(error, 0.0 if export_equal else 1.0)
    _add(
        "real_rq_trainer_path_weights_and_cross_entry_codes",
        "candidate RQVAE with a traceable three-level codebook; two full pairs "
        "and eight ordered partial pairs at 0.2 cosine distance",
        "section 5.6 weights: 0.2*0.8 + 0.1*0.3 = 0.19; old weights 0.95; "
        "same hard codes in train/eval/export",
        f"loss {float(loss):.6f}, old {float(old):.6f}; error {error:.3e}; "
        f"ratio 5={ratio_ok}, codes={codes_equal}, traces={traces_equal}, "
        f"mask={mask_equal}, export={export_equal}",
        error, THRESHOLD,
        error <= THRESHOLD and ratio_ok and codes_equal and traces_equal
        and mask_equal and export_equal,
    )


def check_margins_and_gates() -> None:
    errors = []
    full_zero = _hamr(_pair_at(0.8), torch.tensor([[0, 0, 0], [0, 0, 0]]),
                      torch.tensor([1, 2]))
    full_inside = _hamr(_pair_at(0.799), torch.tensor([[0, 0, 0], [0, 0, 0]]),
                        torch.tensor([1, 2]))
    partial_zero = _hamr(_pair_at(0.5), torch.tensor([[0, 0, 0], [0, 0, 1]]),
                         torch.tensor([1, 2]))
    partial_inside = _hamr(_pair_at(0.499), torch.tensor([[0, 0, 0], [0, 0, 1]]),
                           torch.tensor([1, 2]))
    errors.extend([abs(float(full_zero)),
                   abs(float(full_inside) - W_FULL * 0.001),
                   abs(float(partial_zero)),
                   abs(float(partial_inside) - W_PARTIAL * 0.001)])
    cases = []
    z = _pair_at(0.1).requires_grad_(True)
    loss = _hamr(z, torch.tensor([[0, 0, 0], [0, 0, 0]]), torch.tensor([1, 2]),
                 torch.tensor([[0, 1]]))
    loss.backward()
    cases.append((loss, z))
    z = _pair_at(0.1).requires_grad_(True)
    loss = _hamr(z, torch.tensor([[0, 0, 0], [0, 0, 0]]), torch.tensor([5, 5]))
    loss.backward()
    cases.append((loss, z))
    z = _pair_at(0.1).requires_grad_(True)
    loss = _hamr(z, torch.tensor([[0, 0, 0], [0, 1, 1]]), torch.tensor([1, 2]))
    loss.backward()
    cases.append((loss, z))
    for loss, grad_z in cases:
        errors.append(abs(float(loss)))
        errors.append(float(grad_z.grad.abs().sum()))
    error = max(errors)
    _add(
        "margins_cvpm_and_radius_gates_unchanged",
        "0.8/0.5 boundaries and one step inside; constructed positive, repeated "
        "item and Hamming-2 pair at distance 0.1",
        "#689 margins stay 0.8/0.5; CVPM and R=1 still exclude these pairs",
        f"max value/gradient error {error:.3e}",
        error, THRESHOLD, error <= THRESHOLD,
    )


def check_regressions() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        cwd=TREE, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_689_margins_and_657_686_687_688_regressions",
        "full candidate test suite, including #689 margins, #688 hard codes, "
        "#687 equation (5b), #686 Swing and #657 masks",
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
        f"{TREE_REL}/tests/test_hamr_weights.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_the_two_weights_and_their_tests_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only quasid.py (two weights/docstring) and the two HaMR test files",
        ", ".join(changed),
        0.0, THRESHOLD, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_weights_and_single_pairs()
    check_full_weight()
    check_partial_weight()
    check_combined()
    check_real_rq()
    check_margins_and_gates()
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
            "equations": "section 5.6 public Amazon-Beauty weights "
                         "(lambda_full=0.2, lambda_partial=0.1); "
                         "appendix A.2 offline range",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/quasid.py",
            "candidate_lines": "23-24",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue690/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue690.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
