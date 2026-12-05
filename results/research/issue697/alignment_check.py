#!/usr/bin/env python3
"""Issue #697 alignment evidence: fine-level selected code vectors receive the
direct reconstruction edge.

Reference: Guided SID arXiv:2609.22227v1 sections 3.1-3.2 and Figure 1: the
selected codewords sum to the decoder input, the per-item squared L2 drives
training, and the gradient reaches both codebooks through the straight-through
estimator.  This check is restricted to the direct edge: collect the fixed
hard-selected code vectors, sum them, decode, and backpropagate the same
per-item squared L2.  It does not assume the rest of the STE Jacobian, which
the paper does not specify.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[3]
TREE_REL = "stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq"
TREE = REPO / TREE_REL
BASE_COMMIT = "0d200216dacfb26e19784a3da4d17146ef1d3b0e"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_guided_rq/alignment")
MD = "reprodce_data/md/05_GuidedSID.md"
SOURCES = "reprodce_data/SOURCES.md"

sys.path.insert(0, str(TREE))
from losses import build_loss  # noqa: E402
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
        "arm": "TIGER_2018_guided_rq",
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
        "artifact": "results/research/issue697/REPORT.md",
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


def _target():
    base = torch.tensor(
        [[1.0, 0.5, 0.0, -1.0, 0.25, 0.75, -0.5, 0.0],
         [0.0, 1.0, -0.5, 0.25, 0.5, -1.0, 0.75, 0.0],
         [-1.0, 0.0, 0.5, 1.0, -0.25, 0.5, 0.0, 0.75],
         [0.25, -0.5, 1.0, 0.0, -1.0, 0.25, 0.5, 0.0]],
        dtype=torch.float32)
    # Duplicate rows so repeated selected indices must accumulate.
    return torch.cat([base, base[:2]], dim=0)


def _first_codes():
    return torch.tensor([0, 1, 2, 1, 0, 1], dtype=torch.long)


def _grads(model):
    return [layer.embed.weight.grad.clone()
            if layer.embed.weight.grad is not None else None
            for layer in model.rq.vq_layers]


def check_direct_edges() -> None:
    model = _model()
    target = _target()
    first_codes = _first_codes()
    reconstructed, parts, _, tokens = model(target, first_codes=first_codes)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    _, components = criterion(reconstructed, target, parts)

    model.zero_grad(set_to_none=True)
    components["reconstruction"].backward(retain_graph=True)
    got = _grads(model)

    model.zero_grad(set_to_none=True)
    selected_sum = sum(layer.embed_code(tokens[:, level])
                       for level, layer in enumerate(model.rq.vq_layers))
    reference = _reference(model.decoder(selected_sum), target)
    reference.backward()
    expected = _grads(model)

    value_error = abs(float(components["reconstruction"]) - float(reference))
    errors = [float((candidate - wanted).abs().max())
              for candidate, wanted in zip(got, expected)
              if candidate is not None and wanted is not None]
    all_present = all(candidate is not None and wanted is not None
                      for candidate, wanted in zip(got, expected))
    error = max([value_error, *errors], default=float("inf"))

    selected_ok = True
    unused_ok = True
    for level, (candidate, wanted) in enumerate(zip(got, expected)):
        if candidate is None or wanted is None:
            selected_ok = unused_ok = False
            continue
        selected = tokens[:, level].unique()
        selected_ok = selected_ok and bool(candidate[selected].abs().sum() > 0)
        unselected = torch.ones(candidate.shape[0], dtype=torch.bool)
        unselected[selected] = False
        unused_ok = unused_ok and int(torch.count_nonzero(candidate[unselected])) == 0
        unused_ok = unused_ok and int(torch.count_nonzero(wanted[unselected])) == 0

    duplicate_ok = bool((tokens[:, 0] == torch.tensor([0, 1, 2, 1, 0, 1])).all())
    passed = (all_present and error <= THRESHOLD and selected_ok and unused_ok)
    _add(
        "fine_level_direct_reconstruction_edges_match_selected_sum",
        "six 8-D items (two duplicate rows), forced first codes, fixed three-layer "
        "codebooks; real RQVAE.forward(first_codes=...), registry criterion, "
        "reconstruction component only",
        "collect each level's hard-selected code vector, sum them, decode and "
        "backpropagate the same per-item squared L2; every selected row receives "
        "the direct edge (repeated indices accumulate), unused rows stay zero",
        f"level errors {errors}; forward/value error {value_error:.3e}; "
        f"all layer grads present={all_present}; selected nonzero={selected_ok}; "
        f"unused zero={unused_ok}; duplicated forced codes={duplicate_ok}",
        error, THRESHOLD,
        passed and duplicate_ok,
        dtype="float32",
        selected_rows=[sorted(set(tokens[:, level].tolist())) for level in range(3)],
    )


def check_encoder_decoder_preserved() -> None:
    model = _model()
    target = _target()
    first_codes = _first_codes()
    reconstructed, parts, _, tokens = model(target, first_codes=first_codes)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    _, components = criterion(reconstructed, target, parts)

    model.zero_grad(set_to_none=True)
    components["reconstruction"].backward(retain_graph=True)
    got = {name: param.grad.clone() for name, param in model.named_parameters()
           if name.startswith(("encoder.", "decoder.")) and param.grad is not None}

    # Control: the previous STE path with the selected code vectors detached, so
    # the added codebook edge is absent and the encoder/decoder route is the
    # same as before Issue #697.
    model.zero_grad(set_to_none=True)
    residual = model.encoder(target)
    quantized = torch.zeros_like(residual)
    for level, layer in enumerate(model.rq.vq_layers):
        code = layer.embed_code(tokens[:, level]).detach()
        if level == 0:
            quant = code
            residual = residual - quant
        else:
            quant = residual + (code - residual).detach()
            residual = residual - quant
        quantized = quantized + quant
    control = _reference(model.decoder(quantized), target)
    control.backward()
    expected = {name: param.grad.clone() for name, param in model.named_parameters()
                if name.startswith(("encoder.", "decoder.")) and param.grad is not None}

    error = max((float((got[name] - expected[name]).abs().max())
                 for name in set(got) & set(expected)), default=0.0)
    _add(
        "encoder_decoder_gradients_preserved",
        "same real forward; reconstruction-only backward; comparison against the "
        "pre-#697 STE path with selected code vectors detached",
        "the direct codebook edge must not change encoder/decoder gradients or "
        "the forward value",
        f"max encoder/decoder gradient error {error:.3e}; parameter sets "
        f"equal={set(got) == set(expected)}; parameters={len(got)}",
        error, THRESHOLD,
        error <= THRESHOLD and set(got) == set(expected) and len(got) > 0,
    )


def check_hard_codes_export() -> None:
    model = _model()
    target = _target()
    first_codes = _first_codes()
    model.train()
    _, _, _, forward_sids = model(target, first_codes=first_codes)
    z = model.encoder(target)
    train_codes = model.rq(z.detach(), first_codes=first_codes)[3]
    model.eval()
    eval_codes = model.rq(z.detach(), first_codes=first_codes)[3]
    export_codes = model.get_indices(target, first_codes=first_codes)
    first_ok = torch.equal(forward_sids[:, 0], first_codes)
    passed = (torch.equal(train_codes, eval_codes)
              and torch.equal(train_codes, forward_sids)
              and torch.equal(export_codes, forward_sids)
              and first_ok)
    _add(
        "hard_codes_forced_first_and_export_unchanged",
        "same tiny model; train/eval/export paths with forced first codes",
        "the added direct edge must not change the forward hard codes, the "
        "finer selected indices, or the exported SID",
        f"train=eval={torch.equal(train_codes, eval_codes)}, "
        f"train=forward={torch.equal(train_codes, forward_sids)}, "
        f"export=forward={torch.equal(export_codes, forward_sids)}, "
        f"first=forced={first_ok}",
        0.0, 0.0, passed,
        codes=forward_sids.tolist(),
    )


def check_regressions() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", f"{TREE_REL}/tests", "-q"],
        cwd=REPO, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_696_reconstruction_bucket_init_export_suite",
        "full candidate test suite from the repository root, including #696 "
        "per-item reconstruction/first-level gradient, trie-merge, bucket map "
        "and initialization, forced first code, checkpoint reload and SID export",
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
        f"{TREE_REL}/model/layers.py",
        f"{TREE_REL}/tests/test_fine_codebook_reconstruction.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_rq_layer_and_new_test_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only model/layers.py and the new fine-codebook test",
        ", ".join(changed),
        0.0, THRESHOLD, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_direct_edges()
    check_encoder_decoder_preserved()
    check_hard_codes_export()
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
            "equations": "sections 3.1-3.2 and Figure 1: selected codewords "
                         "sum to the decoder input; the per-item squared L2 "
                         "drives training and reaches both codebooks via STE",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/model/layers.py",
            "candidate_lines": "310-340",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue697/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue697.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
