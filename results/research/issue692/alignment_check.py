#!/usr/bin/env python3
"""Issue #692 alignment evidence: per-item weighting across Stage2 chunks.

Reference: QuaSID arXiv:2603.00632v1 section 4.1 equations (5a)-(5b) and
section 4.3 equation (14).  Both normalise by the item count, so one update
that accumulates several per-item-mean chunks must weight each chunk by
``b / N_total``.  The old entry divided every chunk by ``n_chunks``; a 2+1
split then gave per-item weights 1/4, 1/4, 1/2 instead of 1/3 each.

The checks call the real ``train_rqvae.accumulate_rqvae_chunks`` helper with
the actual criterion and a tiny RQVAE, compare 2+1 and 1+2 chunkings with the
single-batch equal-weight reference, and reproduce the old chunk-sensitive
path.  Gradient comparison is before clipping.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[3]
TREE_REL = "stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq"
TREE = REPO / TREE_REL
BASE_COMMIT = "3c9a3a941fb4f0b5f610a8538ea24745e328a97f"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_quasid2_rq/alignment")
MD = "reprodce_data/md/03_QuaSID.md"
SOURCES = "reprodce_data/SOURCES.md"

sys.path.insert(0, str(TREE))
import train_rqvae  # noqa: E402
from model.model import RQVAE  # noqa: E402

DEVICE = torch.device("cpu")
N_ITEMS = 3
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
        "artifact": "results/research/issue692/REPORT.md",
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


def _data():
    return torch.tensor([[1.0] * 8, [0.1] * 8, [2.0] * 8])


def _loader(batches):
    return DataLoader(TensorDataset(_data()), batch_sampler=batches)


def _grads(model):
    return {name: param.grad.detach().clone()
            for name, param in model.named_parameters() if param.grad is not None}


def _new_run(base, batches):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    losses, recons = train_rqvae.accumulate_rqvae_chunks(
        model, _loader(batches), train_rqvae.CRITERION, DEVICE, N_ITEMS, epoch=1)
    return model, losses, recons, _grads(model)


def _old_run(base, batches):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    loader = _loader(batches)
    n_chunks = len(loader)
    for (batch,) in loader:
        reconstructed, parts, _, _ = model(batch)
        loss, _ = train_rqvae.CRITERION(reconstructed, batch, parts)
        (loss / n_chunks).backward()
    return _grads(model)


def _grad_error(left, right):
    return max((float((left[k] - right[k]).abs().max())
                for k in left if k in right), default=0.0)


def check_split(batches, label):
    base = _model()
    _, _, _, ref = _new_run(base, [[0, 1, 2]])
    _, _, _, new = _new_run(base, batches)
    old = _old_run(base, batches)
    new_error = _grad_error(new, ref)
    old_error = _grad_error(old, ref)
    sender = "2+1" if label == "two_plus_one" else "1+2"
    _add(
        label,
        f"three fixed items, weights and codebooks, split {sender}; same "
        "single optimizer update; pre-clip encoder/decoder/codebook gradients",
        "the single-batch equal-weight reference: every item has weight 1/3",
        f"new max gradient error {new_error:.3e}; old max gradient error "
        f"{old_error:.3e}; new parameters={len(new)}, reference={len(ref)}",
        new_error, THRESHOLD,
        new_error <= THRESHOLD and old_error > THRESHOLD and set(new) == set(ref),
        old_error=old_error, new_parameters=len(new),
    )


def check_uniform():
    base = _model()
    _, ref_losses, ref_recons, ref = _new_run(base, [[0, 1, 2]])
    _, new_losses, new_recons, new = _new_run(base, [[0], [1], [2]])
    old = _old_run(base, [[0], [1], [2]])
    new_error = _grad_error(new, ref)
    old_error = _grad_error(old, ref)
    recon_ok = math.isclose(sum(new_recons) / 3.0, ref_recons[0], abs_tol=1e-6)
    _add(
        "uniform_chunks_unchanged",
        "three equal 1-item chunks versus the single batch; same weights",
        "old 1/n_chunks equals b/N_total, so both paths must match the reference",
        f"new error {new_error:.3e}; old error {old_error:.3e}; "
        f"logged recon unchanged={recon_ok}",
        new_error, THRESHOLD,
        new_error <= THRESHOLD and old_error <= THRESHOLD and recon_ok,
    )


def check_values():
    base = _model()
    reference_model = copy.deepcopy(base)
    reference_model.zero_grad(set_to_none=True)
    target = _data()
    reconstructed, parts, _, _ = reference_model(target)
    reference_loss, reference_parts = train_rqvae.CRITERION(reconstructed, target, parts)

    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    loader = _loader([[0], [1, 2]])
    sizes = [1, 2]
    chunk_losses, chunk_recons, chunk_quants = [], [], []
    for (batch,) in loader:
        reconstructed, parts, _, _ = model(batch)
        loss, comps = train_rqvae.CRITERION(reconstructed, batch, parts)
        chunk_losses.append(float(loss.detach()))
        chunk_recons.append(float(comps["reconstruction"].detach()))
        chunk_quants.append(float(comps["quantization"].detach()))
    recon = sum(v * b for v, b in zip(chunk_recons, sizes)) / N_ITEMS
    quant = sum(v * b for v, b in zip(chunk_quants, sizes)) / N_ITEMS
    total = sum(v * b for v, b in zip(chunk_losses, sizes)) / N_ITEMS
    error = max(abs(recon - float(reference_parts["reconstruction"])),
                abs(quant - float(reference_parts["quantization"])),
                abs(total - float(reference_loss)))
    _add(
        "weighted_reconstruction_and_equation_5b_values",
        "1+2 chunks, float32 criterion; weighted chunk means recombined by item count",
        "single-batch reconstruction, equation (5b) quantization, and total",
        f"recon={recon:.9f}, quant={quant:.9f}, total={total:.9f}; "
        f"max error {error:.3e}",
        error, THRESHOLD, error <= THRESHOLD,
    )


def check_coupling():
    source = inspect.getsource(train_rqvae.main)
    helper_calls = source.count("accumulate_rqvae_chunks(")
    quasid_calls = source.count("(LAMBDA_CL * loss_cl + loss_hamr).backward()")
    total_items_line = "total_items = len(train_sampler)" in source
    old_call_absent = "(loss / n_chunks).backward()" not in source
    ordered = (helper_calls == 1 and quasid_calls == 1
               and source.index("accumulate_rqvae_chunks(")
               < source.index("(LAMBDA_CL * loss_cl + loss_hamr).backward()"))
    passed = helper_calls == 1 and quasid_calls == 1 and total_items_line \
        and old_call_absent and ordered
    _add(
        "quasid_terms_and_entry_coupling_unchanged",
        "actual train_rqvae.main source",
        "one accumulate_rqvae_chunks call with the loader item total, followed "
        "by exactly one unchanged QuaSID backward; no old loss/n_chunks",
        f"helper_calls={helper_calls}, quasid_calls={quasid_calls}, "
        f"total_items_line={total_items_line}, old_call_absent={old_call_absent}, "
        f"ordered={ordered}",
        0.0, THRESHOLD, passed,
    )


def check_regressions():
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        cwd=TREE, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_691_690_689_688_687_686_657_regressions",
        "full candidate test suite, including HaMR reduction/weights/margins "
        "and the hard-code, quantization, Swing and CVPM checks",
        "all tests pass",
        tail,
        0.0, THRESHOLD, passed,
        command=f"{sys.executable} -m pytest tests -q (cwd={TREE_REL})",
    )


def check_isolation():
    changed = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", BASE_COMMIT,
         "--", TREE_REL], text=True).strip().splitlines()
    expected = [
        f"{TREE_REL}/tests/test_chunk_weighting.py",
        f"{TREE_REL}/train_rqvae.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_the_accumulation_and_its_test_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only train_rqvae.py and tests/test_chunk_weighting.py",
        ", ".join(changed),
        0.0, THRESHOLD, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_split([[0, 1], [2]], "two_plus_one")
    check_split([[0], [1, 2]], "one_plus_two")
    check_uniform()
    check_values()
    check_coupling()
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
            "equations": "section 4.1 equations (5a)-(5b) and section 4.3 "
                         "equation (14): per-item normalisation across the "
                         "accumulated update",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/train_rqvae.py",
            "candidate_lines": "248-271, 374-382",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue692/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue692.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
