#!/usr/bin/env python3
"""Issue #701 alignment evidence: the free-level STE forwards the exact hard code.

The old free-level STE computed ``x + (x_q - x).detach()``.  Float32 rounds the
difference before adding it back, so ``x=1`` and ``x_q=2^-26`` forwarded 0
instead of the looked-up codeword.  This checker builds a real RQVAE with that
counterexample and compares train/eval/no-grad/export paths with an independent
hard-select/lookup/residual-sum reference.  It also checks the local identity /
stop-gradient Jacobian and the full reconstruction gradients against a manual
STE reference.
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
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
TREE_REL = "stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq"
TREE = REPO / TREE_REL
BASE_COMMIT = "5fb9f6cc8963add99062c784c565cc15f453931b"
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
        "artifact": "results/research/issue701/REPORT.md",
    }
    payload.update(extra)
    BEHAVIORS.append(payload)
    print(("[PASS] " if passed else "[FAIL] ") + name)


def _counterexample_model():
    config = SimpleNamespace(hidden_sizes=[1], codebook_dim=1, codebook_num=3,
                             codebook_size=4, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=1)
    tiny = 2.0 ** -26
    with torch.no_grad():
        linears = [module for module in model.encoder.mlp
                   if isinstance(module, nn.Linear)]
        linears[0].weight.zero_()
        linears[0].bias.fill_(1.0)
        linears[1].weight.fill_(1.0)
        linears[1].bias.zero_()
        for module in model.decoder.mlp:
            if isinstance(module, nn.Linear):
                module.weight.fill_(1.0)
                module.bias.zero_()
        model.rq.vq_layers[0].embed.weight.zero_()
        model.rq.vq_layers[1].embed.weight.copy_(
            torch.tensor([[tiny], [3.0], [4.0], [5.0]]))
        model.rq.vq_layers[2].embed.weight.zero_()
    model.eval()
    return model


def _hard_reference(model, inputs, first_codes):
    encoded = model.encoder(inputs)
    residual = encoded
    total = torch.zeros_like(encoded)
    tokens = []
    codes = []
    residuals = [encoded]
    for level, layer in enumerate(model.rq.vq_layers):
        if level == 0:
            indices = first_codes
        else:
            indices = torch.argmin(layer._distances(residual.view(-1, layer.dim)),
                                   dim=-1)
        code = layer.embed_code(indices).view_as(encoded)
        tokens.append(indices)
        codes.append(code)
        total = total + code
        residual = residual - code
        residuals.append(residual)
    return {
        "tokens": torch.stack(tokens, dim=1),
        "codes": codes,
        "residuals": residuals,
        "total": total,
        "reconstruction": model.decoder(total),
    }


def check_forward_bits() -> None:
    model = _counterexample_model()
    inputs = torch.zeros(1, 1, dtype=torch.float32)
    first_codes = torch.zeros(1, dtype=torch.long)
    reference = _hard_reference(model, inputs, first_codes)
    model.train()
    train_out, _, _, train_tokens = model(inputs, first_codes=first_codes)
    model.eval()
    eval_out, _, _, eval_tokens = model(inputs, first_codes=first_codes)
    with torch.no_grad():
        no_grad_out, _, _, no_grad_tokens = model(inputs, first_codes=first_codes)
        export_tokens = model.get_indices(inputs, first_codes=first_codes)

    residual = model.encoder(inputs)
    layer_ok = True
    layer_values = []
    for level, layer in enumerate(model.rq.vq_layers):
        if level == 0:
            output, _, _, indices = layer(residual, forced_indices=first_codes)
        else:
            output, _, _, indices = layer(residual)
        hard = layer.embed_code(indices).view_as(residual)
        layer_ok = layer_ok and torch.equal(output, hard)
        layer_values.append(float(output[0, 0]))
        residual = residual - hard

    tokens_ok = (torch.equal(train_tokens, reference["tokens"])
                 and torch.equal(eval_tokens, reference["tokens"])
                 and torch.equal(no_grad_tokens, reference["tokens"])
                 and torch.equal(export_tokens, reference["tokens"]))
    forward_ok = (torch.equal(train_out, reference["reconstruction"])
                  and torch.equal(eval_out, reference["reconstruction"])
                  and torch.equal(no_grad_out, reference["reconstruction"]))
    active = float(reference["total"][0, 0])
    passed = (tokens_ok and forward_ok and layer_ok
              and active == 2.0 ** -26)
    _add(
        "free_level_ste_forwards_exact_hard_lookup",
        "real 1-D RQVAE: encoder=1, forced first code=0, layer-1 selected "
        "codeword=2^-26, other selected codewords=0; train/eval/no-grad/export",
        "independent hard argmin, lookup, exact residual subtraction and "
        "decoder-input sum; every free layer forwards the exact lookup value",
        f"tokens all match={tokens_ok}; forward all match={forward_ok}; "
        f"per-layer forward exact={layer_ok}; layer values={layer_values}; "
        f"active sum={active!r}",
        0.0, 0.0, passed,
        dtype="float32",
        active_value=active,
        layer_values=layer_values,
    )


def check_local_gradients() -> None:
    model = _counterexample_model()
    inputs = torch.zeros(1, 1, dtype=torch.float32)
    layer = model.rq.vq_layers[1]
    encoder_linears = [module for module in model.encoder.mlp
                       if isinstance(module, nn.Linear)]

    residual = model.encoder(inputs)
    output, _, _, _ = layer(residual)
    model.zero_grad(set_to_none=True)
    output.backward(torch.tensor([[2.0]]))
    identity_ok = bool(torch.isclose(encoder_linears[1].weight.grad,
                                     torch.tensor(2.0)))
    code_stop = layer.embed.weight.grad is None

    model.zero_grad(set_to_none=True)
    residual = model.encoder(inputs)
    _, parts, _, _ = layer(residual)
    parts[0].backward()
    commitment_encoder = any(param.grad is not None
                             for param in model.encoder.parameters())
    commitment_code_stop = layer.embed.weight.grad is None

    model.zero_grad(set_to_none=True)
    residual = model.encoder(inputs)
    _, parts, _, _ = layer(residual)
    parts[1].backward()
    codebook_grad = (layer.embed.weight.grad is not None
                     and int(torch.count_nonzero(layer.embed.weight.grad)) > 0)
    codebook_encoder_stop = all(param.grad is None
                                for param in model.encoder.parameters())
    passed = (identity_ok and code_stop and commitment_encoder
              and commitment_code_stop and codebook_grad
              and codebook_encoder_stop)
    _add(
        "ste_local_jacobian_identity_and_stop_gradients",
        "free layer 1; upstream output gradient 2.0; commitment and codebook "
        "components separated",
        "forward exact hard code; backward identity to the latent, stop to "
        "the code vector; commitment moves only the encoder, codebook loss "
        "only the selected code rows",
        f"encoder identity={identity_ok}; STE code stop={code_stop}; "
        f"commitment encoder={commitment_encoder}, code stop={commitment_code_stop}; "
        f"codebook rows={codebook_grad}, encoder stop={codebook_encoder_stop}",
        0.0, THRESHOLD, passed,
    )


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
    return torch.cat([base, base[:2]], dim=0)


def _first_codes():
    return torch.tensor([0, 1, 2, 1, 0, 1], dtype=torch.long)


def _grads(model):
    return {name: param.grad.detach().clone()
            for name, param in model.named_parameters() if param.grad is not None}


def _manual_ste_reference(model, inputs, first_codes):
    """Hard lookup with the intended STE Jacobian and the #697 direct edge."""
    encoded = model.encoder(inputs)
    residual = encoded
    quantized = torch.zeros_like(encoded)
    direct = torch.zeros_like(encoded)
    tokens = []
    for level, layer in enumerate(model.rq.vq_layers):
        if level == 0:
            indices = first_codes
        else:
            indices = torch.argmin(layer._distances(residual.view(-1, layer.dim)),
                                   dim=-1)
        code = layer.embed_code(indices).view_as(encoded)
        tokens.append(indices)
        if level == 0:
            quant = code
            residual = residual - code.detach()
        else:
            # Exact hard forward, identity edge to the latent, stop to the code.
            quant = code.detach() + (residual - residual.detach())
            direct = direct + code
            residual = residual - quant
        quantized = quantized + quant
    quantized = quantized + (direct - direct.detach())
    return model.decoder(quantized), torch.stack(tokens, dim=1)


def check_reconstruction_gradients() -> None:
    model = _model()
    inputs = _target()
    first_codes = _first_codes()
    criterion = build_loss(SimpleNamespace(beta=0.25))

    reconstructed, parts, _, tokens = model(inputs, first_codes=first_codes)
    _, components = criterion(reconstructed, inputs, parts)
    model.zero_grad(set_to_none=True)
    components["reconstruction"].backward(retain_graph=True)
    got = _grads(model)

    model.zero_grad(set_to_none=True)
    reference_recon, reference_tokens = _manual_ste_reference(
        model, inputs, first_codes)
    reference = _reference(reference_recon, inputs)
    reference.backward()
    expected = _grads(model)

    tokens_ok = torch.equal(tokens, reference_tokens)
    value_error = abs(float(components["reconstruction"]) - float(reference))
    errors = [float((got[name] - expected[name]).abs().max())
              for name in set(got) & set(expected)]
    error = max([value_error, *errors], default=float("inf"))
    codebook_errors = []
    unused_ok = True
    for level, layer in enumerate(model.rq.vq_layers):
        name = f"rq.vq_layers.{level}.embed.weight"
        codebook_errors.append(float((got[name] - expected[name]).abs().max()))
        unused = expected[name].abs().sum(dim=1) == 0
        unused_ok = unused_ok and int(torch.count_nonzero(got[name][unused])) == 0
    encoder_decoder = [name for name in set(got) & set(expected)
                       if name.startswith(("encoder.", "decoder."))]
    passed = (tokens_ok and error <= THRESHOLD and unused_ok
              and set(got) == set(expected) and len(encoder_decoder) > 0)
    _add(
        "reconstruction_gradients_match_manual_ste_reference",
        "six 8-D items (two duplicates), forced first codes, fixed three-layer "
        "codebooks; real RQVAE.forward and reconstruction component",
        "independent hard lookup, exact STE Jacobian, per-level residual, "
        "sum and Issue #697 direct codebook edge; compare all encoder/decoder "
        "parameters, selected code rows and unused rows",
        f"tokens match={tokens_ok}; value error={value_error:.3e}; max "
        f"gradient error={error:.3e}; codebook row errors={codebook_errors}; "
        f"unused rows zero={unused_ok}; encoder/decoder params={len(encoder_decoder)}",
        error, THRESHOLD, passed,
        dtype="float32",
    )


def check_regressions() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", f"{TREE_REL}/tests", "-q"],
        cwd=REPO, capture_output=True, text=True,
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    passed = proc.returncode == 0 and " passed" in tail and " failed" not in tail
    _add(
        "inherited_696_to_699_reconstruction_export_suite",
        "full candidate test suite from the repository root, including #696 "
        "per-item reconstruction, #697 direct edges, #698 forward bits, #699 "
        "chunk weights, the new exact STE tests, trie-merge, bucket "
        "initialization, checkpoint reload and SID export",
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
        f"{TREE_REL}/tests/test_ste_forward_value.py",
    ]
    passed = sorted(changed) == sorted(expected)
    _add(
        "only_vq_layer_and_new_test_changed",
        f"diff against the issue base {BASE_COMMIT[:12]}",
        "only model/layers.py and the new exact-STE test",
        ", ".join(changed),
        0.0, THRESHOLD, passed,
        changed_files=changed,
    )


def main() -> int:
    candidate = _candidate()
    check_forward_bits()
    check_local_gradients()
    check_reconstruction_gradients()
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
            "equations": "sections 3.1-3.2 and Figure 1: free levels hard-select "
                         "by squared Euclidean distance, subtract the real "
                         "codeword, and sum the selected codewords; the STE "
                         "specifies only the backward route",
        },
        "verdict": verdict,
        "alignment": {"path": "paper", "behaviors": BEHAVIORS},
        "deviation": {} if not failed else {
            "candidate_file": f"{TREE_REL}/model/layers.py",
            "candidate_lines": "52-68, 163-172",
            "deviation": "failed behaviours: " + ", ".join(failed),
            "check": "results/research/issue701/alignment_check.py",
        },
        "gap": "",
        "checked_at": now,
    }
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    name = (f"{candidate['commit'][:12]}__"
            f"{candidate['config_sha256'][:12]}__issue701.json")
    path = EVIDENCE_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(f"evidence: {path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
