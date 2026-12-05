#!/usr/bin/env python3
"""Issue #699 alignment evidence: Guided Stage2 chunks keep per-item weights.

The frozen single-card path accumulates per-item-mean criterion values into one
update.  Dividing every chunk by the number of chunks gives a short tail chunk
1/(b * n_chunks) per item instead of 1/N_total.  This check compares the real
accumulation helper with an independent single-batch equal-weight reference for
2+1, 1+2 and uniform chunkings, including loss terms, encoder/decoder and
selected codebook gradients, and the first-code reconstruction diagnostic.
"""
from __future__ import annotations

import copy
import hashlib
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
TREE_REL = "stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq"
TREE = REPO / TREE_REL
BASE_COMMIT = "24f01316dca2713a4933f73f138de3c683e756b8"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_guided_rq/alignment")
MD = "reprodce_data/md/05_GuidedSID.md"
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
        "arm": "TIGER_2018_guided_rq",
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
        "artifact": "results/research/issue699/REPORT.md",
    }
    payload.update(extra)
    BEHAVIORS.append(payload)
    print(("[PASS] " if passed else "[FAIL] ") + name)


def _model():
    config = SimpleNamespace(hidden_sizes=[8], codebook_dim=2, codebook_num=3,
                             codebook_size=4, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=8)
    basis = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    with torch.no_grad():
        model.rq.vq_layers[0].embed.weight.copy_(basis)
        model.rq.vq_layers[1].embed.weight.copy_(0.35 * basis)
        model.rq.vq_layers[2].embed.weight.copy_(0.20 * basis)
    return model


def _data():
    return torch.tensor(
        [[1.0, 0.5, 0.0, -1.0, 0.25, 0.75, -0.5, 0.0],
         [0.0, 1.0, -0.5, 0.25, 0.5, -1.0, 0.75, 0.0],
         [-1.0, 0.0, 0.5, 1.0, -0.25, 0.5, 0.0, 0.75]],
        dtype=torch.float32)


def _first_codes():
    return torch.tensor([0, 1, 2], dtype=torch.long)


def _loader(batches):
    return DataLoader(TensorDataset(_data(), _first_codes()),
                      batch_sampler=batches)


def _grads(model):
    return {name: param.grad.detach().clone()
            for name, param in model.named_parameters() if param.grad is not None}


def _max_grad_error(left, right):
    keys = set(left) & set(right)
    return max((float((left[k] - right[k]).abs().max()) for k in keys),
               default=0.0)


def _reference(base):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    data, first = _data(), _first_codes()
    reconstructed, parts, _, _ = model(data, first_codes=first)
    loss, components = train_rqvae.CRITERION(reconstructed, data, parts)
    loss.backward(retain_graph=True)
    grads = _grads(model)
    first_param = model.rq.vq_layers[0].get_code_embs()
    first_grad = torch.autograd.grad(
        components["reconstruction"], first_param, retain_graph=True)[0]
    return {
        "loss": float(loss.detach()),
        "reconstruction": float(components["reconstruction"].detach()),
        "quantization": float(components["quantization"].detach()),
        "grads": grads,
        "first_grad_norm": float(first_grad.norm()),
    }


def _weighted_means(losses, recons, quants, weights):
    total = sum(weights)
    return {
        "loss": sum(v * w for v, w in zip(losses, weights)) / total,
        "reconstruction": sum(v * w for v, w in zip(recons, weights)) / total,
        "quantization": sum(v * w for v, w in zip(quants, weights)) / total,
    }


def _new_run(base, batches):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    losses, recons, quants, weights, first_total = (
        train_rqvae.accumulate_rqvae_chunks(
            model, _loader(batches), train_rqvae.CRITERION,
            DEVICE, N_ITEMS, epoch=1))
    return model, _weighted_means(losses, recons, quants, weights), _grads(model), first_total


def _old_run(base, batches):
    model = copy.deepcopy(base)
    model.zero_grad(set_to_none=True)
    loader = _loader(batches)
    n_chunks = len(loader)
    for batch, first in loader:
        reconstructed, parts, _, _ = model(batch, first_codes=first)
        loss, _ = train_rqvae.CRITERION(reconstructed, batch, parts)
        (loss / n_chunks).backward()
    return _grads(model)


def _compare(batches):
    base = _model()
    reference = _reference(base)
    model, means, grads, first_total = _new_run(base, batches)
    old = _old_run(base, batches)
    value_errors = {key: abs(means[key] - reference[key])
                    for key in ("loss", "reconstruction", "quantization")}
    first_error = abs(first_total - reference["first_grad_norm"])
    new_error = _max_grad_error(grads, reference["grads"])
    old_error = _max_grad_error(old, reference["grads"])
    codebook_errors = []
    unused_ok = True
    for level, layer in enumerate(model.rq.vq_layers):
        got = layer.embed.weight.grad
        wanted = reference["grads"][f"rq.vq_layers.{level}.embed.weight"]
        codebook_errors.append(float((got - wanted).abs().max()))
        unused = wanted.abs().sum(dim=1) == 0
        unused_ok = unused_ok and int(torch.count_nonzero(got[unused])) == 0
    error = max([*value_errors.values(), first_error, new_error, *codebook_errors])
    return {
        "reference": reference,
        "means": means,
        "new_error": new_error,
        "old_error": old_error,
        "value_errors": value_errors,
        "first_error": first_error,
        "codebook_errors": codebook_errors,
        "unused_ok": unused_ok,
        "error": error,
    }


def check_chunking(batches, name, given, reference_text, uniform=False) -> None:
    result = _compare(batches)
    value_text = ", ".join(f"{key}={value:.3e}"
                           for key, value in result["value_errors"].items())
    old_relation = (result["old_error"] <= THRESHOLD if uniform
                    else result["old_error"] > THRESHOLD)
    passed = (result["error"] <= THRESHOLD and result["unused_ok"]
              and old_relation)
    _add(
        name, given, reference_text,
        f"value errors {value_text}; first-code diagnostic error "
        f"{result['first_error']:.3e}; new gradient error "
        f"{result['new_error']:.3e}; old gradient error "
        f"{result['old_error']:.3e}; codebook row errors "
        f"{result['codebook_errors']}; unused rows zero={result['unused_ok']}",
        result["error"], THRESHOLD, passed,
        dtype="float32",
        old_gradient_error=result["old_error"],
        uniform=uniform,
    )


def check_regressions() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", f"{TREE_REL}/tests", "-q"],
        cwd=REPO, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_696_697_698_reconstruction_export_suite",
        "full candidate test suite from the repository root, including #696 "
        "per-item reconstruction, #697 fine-level direct edges, #698 forward "
        "bits, the new chunk weighting, trie-merge, bucket initialization, "
        "checkpoint reload and SID export",
        "all tests pass",
        tail,
        0.0, THRESHOLD, passed,
        command=f"{sys.executable} -m pytest {TREE_REL}/tests -q (cwd=repo root)",
    )


def check_isolation() -> None:
    changed = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", BASE_COMMIT,
         "--", TREE_REL], text=True).strip().splitlines()
    expected = [
        f"{TREE_REL}/train_rqvae.py",
        f"{TREE_REL}/tests/test_chunk_weighting.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_accumulation_and_new_test_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only train_rqvae.py and the new chunk-weighting test",
        ", ".join(changed),
        0.0, THRESHOLD, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_chunking(
        [[0, 1], [2]],
        "2_plus_1_items_keep_equal_per_item_weight",
        "three items with different errors, fixed first codes and weights; "
        "real single-card accumulation path split 2+1",
        "per-item mean criterion over one batch of three; item weights 1/3 "
        "for both the two-item and the one-item chunk",
    )
    check_chunking(
        [[0], [1, 2]],
        "1_plus_2_items_keep_equal_per_item_weight",
        "the same three items split 1+2",
        "per-item mean criterion over one batch of three; item weights 1/3 "
        "for both the one-item and the two-item chunk",
    )
    check_chunking(
        [[0], [1], [2]],
        "uniform_chunking_matches_the_reference",
        "the same three items split 1+1+1",
        "per-item mean criterion over one batch of three; equal chunks keep "
        "the old 1/n_chunks result",
        uniform=True,
    )
    check_regressions()
    check_isolation()

    failed = [behavior["name"] for behavior in BEHAVIORS if not behavior["passed"]]
    verdict = "ALIGNED" if not failed else "MISALIGNED"
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "candidate": candidate,
        "reference": {
            "id": "arXiv:2609.22227v1",
            "artifacts": [
                {"path": MD, "sha256": _sha256(REPO / MD)},
                {"path": SOURCES, "sha256": _sha256(REPO / SOURCES)},
            ],
            "equations": "sections 3.1-3.2 and Figure 1: per-item squared L2 "
                         "reconstruction and quantization; one optimizer update "
                         "must weight every item equally regardless of chunking",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/train_rqvae.py",
            "candidate_lines": "250-298, 410-420",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue699/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue699.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
