#!/usr/bin/env python3
"""Issue #703 alignment evidence: direct squared Euclidean hard selection.

The expanded distance ||r||^2 - 2r.c + ||c||^2 cancels in float32.  For
r=(1,0), c0=(1,2^-13) and c1=(1,0), the old expansion gives [0,0] and picks
the earlier c0; the direct coordinate difference gives [2^-26,0] and picks c1.
This checker exercises the real RQVAE forward/export, both free levels, a true
tie, codebook-initialization residuals and checkpoint reload.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
TREE_REL = "stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq"
TREE = REPO / TREE_REL
BASE_COMMIT = "b2670a28f2f86a014b0fdc4af2b5279799add841"
EVIDENCE_DIR = (REPO / "results/research/issue354/mechanism_evidence"
                / "TIGER_2018_guided_rq/alignment")
MD = "reprodce_data/md/05_GuidedSID.md"
SOURCES = "reprodce_data/SOURCES.md"

sys.path.insert(0, str(TREE))
from model.layers import VQLayer  # noqa: E402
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
        "artifact": "results/research/issue703/REPORT.md",
    }
    payload.update(extra)
    BEHAVIORS.append(payload)
    print(("[PASS] " if passed else "[FAIL] ") + name)


def _direct(latent: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    return (latent[:, None, :] - codebook[None, :, :]).pow(2).sum(dim=-1)


def _old_expansion(latent: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    return (latent.pow(2).sum(1, keepdim=True)
            - 2 * latent @ codebook.t()
            + codebook.pow(2).sum(1, keepdim=True).t())


def _model(swap_codes: bool = False):
    config = __import__("types").SimpleNamespace(
        hidden_sizes=[32], codebook_dim=32, codebook_num=3, codebook_size=4,
        vq_type="vq", beta=0.25, sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=32)
    with torch.no_grad():
        linears = [module for module in model.encoder.mlp
                   if isinstance(module, nn.Linear)]
        linears[0].weight.zero_()
        linears[0].bias.zero_()
        linears[0].bias[0] = 1.0
        linears[1].weight.copy_(torch.eye(32))
        linears[1].bias.zero_()
        for module in model.decoder.mlp:
            if isinstance(module, nn.Linear):
                module.weight.copy_(torch.eye(32))
                module.bias.zero_()
        model.rq.vq_layers[0].embed.weight.zero_()
        model.rq.vq_layers[2].embed.weight.zero_()
        c0 = torch.zeros(32)
        c0[0] = 1.0
        c0[1] = 2.0 ** -13
        c1 = torch.zeros(32)
        c1[0] = 1.0
        far0 = torch.zeros(32)
        far0[0] = 100.0
        far1 = torch.zeros(32)
        far1[0] = 200.0
        rows = [c1, c0, far0, far1] if swap_codes else [c0, c1, far0, far1]
        model.rq.vq_layers[1].embed.weight.copy_(torch.stack(rows))
    model.eval()
    return model


def _inputs():
    return torch.zeros(1, 32, dtype=torch.float32)


def _direct_tokens(model, inputs, first_codes):
    encoded = model.encoder(inputs)
    residual = encoded
    total = torch.zeros_like(encoded)
    tokens = []
    for level, layer in enumerate(model.rq.vq_layers):
        if level == 0:
            indices = first_codes
        else:
            indices = torch.argmin(_direct(residual, layer.get_code_embs()), dim=-1)
        code = layer.embed_code(indices).view_as(encoded)
        tokens.append(indices)
        total = total + code
        residual = residual - code
    return torch.stack(tokens, dim=1), total, model.decoder(total)


def check_counterexample():
    model = _model()
    inputs = _inputs()
    first = torch.zeros(1, dtype=torch.long)
    latent = model.encoder(inputs)
    layer = model.rq.vq_layers[1]
    reference = _direct(latent, layer.get_code_embs())
    old = _old_expansion(latent, layer.get_code_embs())
    candidates = layer._distances(latent)
    old_index = int(torch.argmin(old, dim=-1))
    expected_index = int(torch.argmin(reference, dim=-1))

    reference_tokens, reference_total, reference_reconstruction = _direct_tokens(
        model, inputs, first)
    reconstruction, _, _, tokens = model(inputs, first_codes=first)
    with torch.no_grad():
        exported = model.get_indices(inputs, first_codes=first)
    passed = (torch.equal(candidates, reference)
              and old_index == 0 and expected_index == 1
              and torch.equal(tokens, reference_tokens)
              and torch.equal(exported, reference_tokens)
              and torch.equal(reconstruction, reference_reconstruction)
              and torch.equal(reconstruction, model.decoder(reference_total)))
    _add(
        "expanded_distance_false_tie_is_removed",
        "real 32-D RQVAE, encoder latent (1,0,...), layer-1 codewords "
        "c0=(1,2^-13), c1=(1,0), other rows far; forced first code 0",
        "direct per-coordinate squared differences give [2^-26, 0], so the "
        "hard argmin is c1; the old expansion gives [0, 0] and the false tie c0",
        f"old distances row={old[0, :4].tolist()}; new distances row="
        f"{candidates[0, :4].tolist()}; old index={old_index}; expected={expected_index}; "
        f"tokens equal={torch.equal(tokens, reference_tokens)}; export equal="
        f"{torch.equal(exported, reference_tokens)}; decoder input equal="
        f"{torch.equal(reconstruction, reference_reconstruction)}",
        0.0, 0.0, passed,
        dtype="float32",
        old_distances=old[0, :4].tolist(),
        new_distances=candidates[0, :4].tolist(),
    )


def check_swap_and_tie():
    swapped = _model(swap_codes=True)
    first = torch.zeros(1, dtype=torch.long)
    ref_tokens, _, _ = _direct_tokens(swapped, _inputs(), first)
    _, _, _, tokens = swapped(_inputs(), first_codes=first)
    with torch.no_grad():
        exported = swapped.get_indices(_inputs(), first_codes=first)
    swap_ok = (torch.equal(tokens, ref_tokens)
               and torch.equal(exported, ref_tokens))

    tie = _model()
    with torch.no_grad():
        tie.rq.vq_layers[1].embed.weight[1].copy_(
            tie.rq.vq_layers[1].embed.weight[0])
    latent = tie.encoder(_inputs())
    layer = tie.rq.vq_layers[1]
    got = layer._distances(latent)
    expected = _direct(latent, layer.get_code_embs())
    tie_index = int(torch.argmin(got, dim=-1))
    passed = (swap_ok and torch.equal(got, expected) and tie_index == 0)
    _add(
        "codeword_swap_and_true_tie_keep_the_direct_order",
        "same counterexample with c0/c1 swapped; then c1 forced equal to c0",
        "direct distances select the lower index at an exact tie and follow "
        "the codeword position when distinct codes are swapped",
        f"swap tokens/export match={swap_ok}; true-tie distances exact="
        f"{torch.equal(got, expected)}; tie index={tie_index}",
        0.0, 0.0, passed,
        dtype="float32",
    )


def _random_sample():
    torch.manual_seed(7)
    latent = torch.randn(64, 32)
    codebook = torch.randn(256, 32)
    layer = VQLayer(256, 32, 0.25, -1.0, -1, distance=None)
    with torch.no_grad():
        layer.embed.weight.copy_(codebook)
    got = layer._distances(latent)
    expected = _direct(latent, codebook)
    errors = float((got - expected).abs().max())
    index_ok = torch.equal(torch.argmin(got, dim=-1),
                           torch.argmin(expected, dim=-1))
    return got, expected, errors, index_ok


def check_random_and_two_free_layers():
    got, expected, error, index_ok = _random_sample()
    # A non-boundary model: both free levels must match the direct hard indices.
    config = __import__("types").SimpleNamespace(
        hidden_sizes=[32], codebook_dim=32, codebook_num=3, codebook_size=16,
        vq_type="vq", beta=0.25, sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(11)
    model = RQVAE(config, in_dim=32)
    inputs = torch.randn(64, 32)
    first = torch.randint(0, 16, (64,))
    ref_tokens, _, _ = _direct_tokens(model, inputs, first)
    _, _, _, tokens = model(inputs, first_codes=first)
    with torch.no_grad():
        exported = model.get_indices(inputs, first_codes=first)
    free_ok = torch.equal(tokens, ref_tokens) and torch.equal(exported, ref_tokens)
    passed = (error == 0.0 and index_ok and free_ok)
    _add(
        "random_distances_and_both_free_levels_match_direct_reference",
        "64 random 32-D latents against 256 random codewords; random RQVAE "
        "with 64 inputs and random forced first codes",
        "direct coordinate squared differences and their hard argmin agree "
        "exactly; both free levels' forward and export indices agree",
        f"distance max error={error:.3e}; argmin equal={index_ok}; "
        f"both-free-level tokens/export equal={free_ok}",
        error, 0.0, passed,
        dtype="float32",
    )


def check_initialization():
    torch.manual_seed(13)
    layer = VQLayer(4, 32, 0.25, -1.0, -1, distance=None)
    vectors = torch.randn(12, 32)
    with torch.no_grad():
        residual = layer.init_codebook(vectors, torch.device("cpu"))
        indices = torch.argmin(_direct(vectors, layer.get_code_embs()), dim=-1)
        expected = vectors - layer.embed_code(indices)
    error = float((residual - expected).abs().max())
    _add(
        "codebook_initialization_residual_uses_direct_argmin",
        "12 random vectors; four-codeword VQLayer.master KMeans initialization",
        "the returned residual is x minus the direct-nearest codeword",
        f"max residual error={error:.3e}",
        error, 1e-6, error <= 1e-6,
        dtype="float32",
    )


def check_export_reload():
    model = _model()
    first = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        tokens = model.get_indices(_inputs(), first_codes=first)
    state = {name: value.detach().clone()
             for name, value in model.state_dict().items()}
    fresh = _model()
    fresh.load_state_dict(state)
    fresh.eval()
    with torch.no_grad():
        reloaded = fresh.get_indices(_inputs(), first_codes=first)
    passed = (torch.equal(reloaded, tokens)
              and torch.equal(reloaded[:, 0], first))
    _add(
        "export_and_reload_keep_direct_hard_sid",
        "counterexample model; get_indices; state_dict reload into a fresh model",
        "the exported SID and the same-weight reloaded SID are identical and "
        "keep the forced first code",
        f"reload equal={torch.equal(reloaded, tokens)}; first forced="
        f"{torch.equal(reloaded[:, 0], first)}",
        0.0, 0.0, passed,
    )


def check_regressions():
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", f"{TREE_REL}/tests", "-q"],
        cwd=REPO, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_696_to_702_suite",
        "full candidate test suite from the repository root, including the new "
        "exact-distance test and #696-#702 regressions",
        "all tests pass",
        tail, 0.0, 0.0, passed,
        command=f"{sys.executable} -m pytest {TREE_REL}/tests -q (cwd=repo root)",
    )


def check_isolation():
    changed = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", BASE_COMMIT,
         "--", TREE_REL], text=True).strip().splitlines()
    expected = [
        f"{TREE_REL}/distances/__init__.py",
        f"{TREE_REL}/distances/distance.py",
        f"{TREE_REL}/tests/test_distance_exactness.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_distance_and_new_test_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only the Euclidean distance registry/module and the new test",
        ", ".join(changed),
        0.0, 0.0, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_counterexample()
    check_swap_and_tie()
    check_random_and_two_free_layers()
    check_initialization()
    check_export_reload()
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
            "equations": "sections 3.1-3.2 equation (1): free levels hard-select "
                         "by per-item squared Euclidean distance; direct "
                         "coordinate differences are the reference",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/distances/distance.py",
            "candidate_lines": "11-19",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue703/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue703.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
