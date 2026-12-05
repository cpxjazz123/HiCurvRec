#!/usr/bin/env python3
"""Issue #667 alignment evidence for the L3 commitment term.

The reference is the author's commitment ``MSE(r_l, sg(q_l))`` on the local
latent that enters each level, evaluated along the true residual recursion
``r_{l+1} = r_l - RotationSTE(r_l, q_l)``.  The removed #652 branch rewrote L3
on the encoder output; the evidence records both the old deviation and the
fixed equality, then re-runs the #655 operator and #666 reconstruction checks.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

TOLERANCE = 1e-6
BEFORE_TREE_COMMIT = "f795cdcb90955b971c67756de27286edb98a89c1"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if all((parent / marker).is_dir()
               for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return parent
    raise RuntimeError("cannot locate the repository root above " + str(here))


REPO = _repo_root()
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq"
sys.path.insert(0, str(TREE))

from model.model import RQVAE  # noqa: E402
from model.rot import RotationSTE  # noqa: E402
import train_rqvae as entry  # noqa: E402


def _audit_module():
    path = REPO / ".agent/skills/ten-mechanism-repro/scripts/audit_ten.py"
    spec = importlib.util.spec_from_file_location("audit_ten", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _model_and_encoded(seed: int = 31):
    torch.manual_seed(seed)
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.eval()
    x = torch.randn(8, 768)
    with torch.no_grad():
        encoded = model.encoder(x)
    return model, encoded


def _nearest_code(layer, latent):
    with torch.no_grad():
        index = torch.cdist(latent.detach(), layer.get_code_embs()).argmin(-1)
        return F.embedding(index, layer.get_code_embs()), index


def _true_recursion_vjp(model, encoded, stop_level):
    e = encoded.detach().clone().requires_grad_(True)
    residual = e
    for level, layer in enumerate(model.rq.vq_layers):
        code, _ = _nearest_code(layer, residual)
        if level == stop_level:
            loss = F.mse_loss(residual, code.detach())
            return torch.autograd.grad(loss, e)[0]
        residual = residual - RotationSTE.apply(residual, code.detach())
    raise AssertionError(f"level {stop_level} outside the RQ stack")


def _commitment_vjps(model, encoded):
    e = encoded.detach().clone().requires_grad_(True)
    parts = model.rq(e)[1]
    return [torch.autograd.grad(commit, e, retain_graph=True)[0]
            for commit, _ in parts]


def _old_l3_vjp(model, encoded):
    e = encoded.detach().clone().requires_grad_(True)
    residual = encoded.detach()
    codes = []
    for layer in model.rq.vq_layers:
        code, _ = _nearest_code(layer, residual)
        codes.append(code)
        residual = residual - code
    loss = F.mse_loss(e - codes[0] - codes[1], codes[2])
    return torch.autograd.grad(loss, e)[0]


def _author_reconstruction_vjp(model, x, grad):
    captured = {}
    enc_hook = model.encoder.register_forward_hook(
        lambda module, inputs, output: captured.setdefault("e", output))
    dec_hook = model.decoder.register_forward_pre_hook(
        lambda module, inputs: captured.setdefault("d", inputs[0]))
    try:
        model(x)
    finally:
        enc_hook.remove()
        dec_hook.remove()
    candidate = torch.autograd.grad(captured["d"], captured["e"], grad)[0]
    e = captured["e"].detach().clone().requires_grad_(True)
    with torch.no_grad():
        q = model.rq(e.detach())[0]
    eps = 1e-6
    ne = e.norm(dim=-1, keepdim=True)
    nq = q.norm(dim=-1, keepdim=True)
    u = e / (ne + eps)
    qn = q / (nq + eps)
    w = ((u + qn) / (u + qn).norm(dim=-1, keepdim=True)).detach()
    pre = (e - 2 * (e * w).sum(-1, keepdim=True) * w
           + 2 * (e * u.detach()).sum(-1, keepdim=True) * qn)
    out = pre * (nq / (ne + eps)).detach()
    reference = torch.autograd.grad(out, e, grad)[0]
    return candidate, reference, q


def _analytic_rotation_vjp(e_value, q_value, grad):
    eps = 1e-6
    u = e_value / (e_value.norm(dim=-1, keepdim=True) + eps)
    qn = q_value / (q_value.norm(dim=-1, keepdim=True) + eps)
    ns = (u + qn).norm(dim=-1, keepdim=True)
    w = torch.where(ns > 0, (u + qn) / ns.clamp_min(torch.finfo(u.dtype).tiny),
                    torch.zeros_like(u))
    scale = q_value.norm(dim=-1, keepdim=True) / (e_value.norm(dim=-1, keepdim=True) + eps)
    g = grad - 2 * (grad * w).sum(-1, keepdim=True) * w
    g = g + 2 * (grad * qn).sum(-1, keepdim=True) * u
    return scale * g


def _operator_regressions():
    torch.manual_seed(4)
    e = torch.randn(6, 8, requires_grad=True)
    q = torch.randn(6, 8)
    grad = torch.randn(6, 8)
    RotationSTE.apply(e, q).backward(grad)
    normal_error = float((e.grad - _analytic_rotation_vjp(e.detach(), q, grad)).abs().max())

    e_small = torch.randn(1, 8).detach()
    e_small = (e_small / e_small.norm() * 1e-7).requires_grad_(True)
    q_small = torch.randn(1, 8) * 1e-9
    grad_small = torch.randn(1, 8)
    RotationSTE.apply(e_small, q_small).backward(grad_small)
    small_error = float((e_small.grad - _analytic_rotation_vjp(
        e_small.detach(), q_small, grad_small)).abs().max())

    e_anti = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
    q_anti = torch.tensor([[-1.0, 0.0, 0.0, 0.0]])
    grad_anti = torch.tensor([[0.3, 0.7, 0.2, 0.0]])
    RotationSTE.apply(e_anti, q_anti).backward(grad_anti)
    scale = 1.0 / (1.0 + 1e-6)
    expected = scale * torch.tensor([[-0.3, -0.7, 0.2, 0.0]])
    antipodal_error = float((e_anti.grad - expected).abs().max())

    q_stop = torch.randn(2, 8, requires_grad=True)
    e_stop = torch.randn(2, 8, requires_grad=True)
    RotationSTE.apply(e_stop, q_stop).sum().backward()
    stop_gradient = q_stop.grad is None
    return normal_error, small_error, antipodal_error, stop_gradient


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before-commit", default=BEFORE_TREE_COMMIT)
    args = parser.parse_args()

    audit = _audit_module()
    config_sha, config, config_path = audit.config_info(TREE)
    candidate = {
        "arm": "TIGER_2018_rot2_rq",
        "tree": str(TREE.relative_to(REPO)),
        "commit": audit.candidate_commit(str(REPO), TREE),
        "source_digest": audit.source_digest(TREE),
        "config_sha256": config_sha,
        "config": config,
        "config_path": str(config_path),
    }

    md_path = REPO / "reprodce_data/md/09_RotationTrick.md"
    code_path = REPO / "reprodce_data/code/rotation_trick/src/models/vq_vae.py"
    reference = {
        "id": "arXiv:2410.06424v2 + cfifty/rotation_trick@99104924",
        "artifacts": [
            {"path": str(md_path.relative_to(REPO)), "sha256": _sha(md_path)},
            {"path": str(code_path.relative_to(REPO)), "sha256": _sha(code_path)},
        ],
    }

    model, encoded = _model_and_encoded()
    references = {level: _true_recursion_vjp(model, encoded, level) for level in (0, 1, 2)}
    commitments = _commitment_vjps(model, encoded)
    l3_error = float((commitments[2] - references[2]).abs().max())
    l1_error = float((commitments[0] - references[0]).abs().max())
    l2_error = float((commitments[1] - references[1]).abs().max())
    old_l3 = _old_l3_vjp(model, encoded)
    old_deviation = float((old_l3 - references[2]).abs().max())

    with torch.no_grad():
        tokens = model.rq(encoded)[3]
        residual = encoded
        expected = []
        for layer in model.rq.vq_layers:
            index = torch.cdist(residual, layer.get_code_embs()).argmin(-1)
            expected.append(index)
            residual = residual - F.embedding(index, layer.get_code_embs())
    tokens_ok = all(torch.equal(tokens[:, level], index)
                    for level, index in enumerate(expected))

    layers = list(model.rq.vq_layers)
    codebooks = [layer.get_code_embs() for layer in layers]
    e = encoded.detach().clone().requires_grad_(True)
    parts = model.rq(e)[1]
    commitment = sum(commit for commit, _ in parts)
    codebook = sum(entry_loss for _, entry_loss in parts)
    commitment_grads = torch.autograd.grad(
        commitment, codebooks, allow_unused=True, retain_graph=True)
    commitment_codebook_grad = max(
        [float(g.abs().sum()) for g in commitment_grads if g is not None] or [0.0])
    candidate_codebook = torch.autograd.grad(codebook, codebooks)
    residual = encoded.detach()
    reference_codebook = 0.0
    for layer in layers:
        with torch.no_grad():
            index = torch.cdist(residual, layer.get_code_embs()).argmin(-1)
        code = F.embedding(index, layer.get_code_embs())
        reference_codebook = reference_codebook + F.mse_loss(code, residual)
        residual = residual - code.detach()
    reference_codebook_grads = torch.autograd.grad(reference_codebook, codebooks)
    codebook_error = max(
        float((a - b).abs().max())
        for a, b in zip(candidate_codebook, reference_codebook_grads))

    model32, encoded32 = _model_and_encoded(seed=53)
    x = torch.randn(8, 768, generator=torch.Generator().manual_seed(667))
    with torch.no_grad():
        q = model32.rq(encoded32)[0]
    grad = torch.randn(q.shape, generator=torch.Generator().manual_seed(668))
    candidate_recon, reference_recon, _ = _author_reconstruction_vjp(model32, x, grad)
    recon_error = float((candidate_recon - reference_recon).abs().max())
    recon_limit = TOLERANCE * max(1.0, float(reference_recon.abs().max()))

    model64 = RQVAE(entry._tokenizer_config(), in_dim=768).double()
    model64.eval()
    x64 = torch.randn(8, 768, dtype=torch.float64,
                      generator=torch.Generator().manual_seed(669))
    with torch.no_grad():
        encoded64 = model64.encoder(x64)
        q64 = model64.rq(encoded64)[0]
    grad64 = torch.randn(q64.shape, dtype=torch.float64,
                         generator=torch.Generator().manual_seed(670))
    candidate64, reference64, _ = _author_reconstruction_vjp(model64, x64, grad64)
    recon_float64_error = float((candidate64 - reference64).abs().max())

    normal_error, small_error, antipodal_error, stop_gradient = _operator_regressions()

    behaviors = [
        {
            "name": "l3_commitment_vjp_matches_the_true_recursion",
            "input": "real RQVAE config, fixed seed 31, 8x768 input",
            "reference": "autograd of MSE(r3, sg(q3)) with r3 = e - rot(r1,q0) - rot(r2,q1)",
            "candidate": f"max_abs_error={l3_error:.3e}",
            "max_abs_error": l3_error,
            "threshold": TOLERANCE,
            "passed": l3_error <= TOLERANCE,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "old_l3_special_case_deviated_from_the_true_recursion",
            "input": "the removed #652 branch MSE(e - sg(q0) - sg(q1), sg(q2))",
            "reference": "true-recursion L3 commitment VJP",
            "candidate": f"max_abs_deviation={old_deviation:.3e}",
            "max_abs_error": old_deviation,
            "threshold": TOLERANCE,
            "passed": old_deviation > TOLERANCE,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "l1_commitment_vjp_matches_the_true_recursion",
            "input": "the same real path",
            "reference": "autograd of MSE(r1, sg(q1))",
            "candidate": f"max_abs_error={l1_error:.3e}",
            "max_abs_error": l1_error,
            "threshold": TOLERANCE,
            "passed": l1_error <= TOLERANCE,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "l2_commitment_vjp_matches_the_true_recursion",
            "input": "the same real path",
            "reference": "autograd of MSE(r2, sg(q2)) with r2 = e - rot(r1,q0)",
            "candidate": f"max_abs_error={l2_error:.3e}",
            "max_abs_error": l2_error,
            "threshold": TOLERANCE,
            "passed": l2_error <= TOLERANCE,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "hard_codes_and_sid_are_unchanged",
            "input": "the same batch",
            "reference": "per-level Euclidean argmin on the residual recursion",
            "candidate": f"tokens_equal={tokens_ok}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": bool(tokens_ok),
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "commitment_sends_no_gradient_to_the_codebooks",
            "input": "sum of the three commitment terms",
            "reference": "the commitment target is stop-gradient",
            "candidate": f"codebook commitment grad={commitment_codebook_grad:.3e}",
            "max_abs_error": commitment_codebook_grad,
            "threshold": 0.0,
            "passed": commitment_codebook_grad == 0.0,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "codebook_gradients_match_the_standalone_recursion",
            "input": "sum of the three codebook terms",
            "reference": "independent MSE(q_l, sg(r_l)) recursion over the same codebooks",
            "candidate": f"max_abs_error={codebook_error:.3e}",
            "max_abs_error": codebook_error,
            "threshold": TOLERANCE,
            "passed": codebook_error <= TOLERANCE,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "single_reconstruction_rotation_still_matches_the_author",
            "input": "real RQVAE.forward with a fixed decoder upstream gradient",
            "reference": "autograd of the author single rotation + scale (#666)",
            "candidate": f"float32 max_abs_error={recon_error:.3e}; "
                         f"float64 max_abs_error={recon_float64_error:.3e}",
            "max_abs_error": recon_error,
            "threshold": recon_limit,
            "passed": recon_error <= recon_limit and recon_float64_error <= 1e-12,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "regression_normal_branch_matches_the_author",
            "input": "six random float32 rows",
            "reference": "analytic author VJP",
            "candidate": f"max_abs_error={normal_error:.3e}",
            "max_abs_error": normal_error,
            "threshold": TOLERANCE,
            "passed": normal_error <= TOLERANCE,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "regression_tiny_norm_branch_matches_the_author",
            "input": "||e||=1e-7, additive 1e-6 denominator",
            "reference": "analytic author VJP",
            "candidate": f"max_abs_error={small_error:.3e}",
            "max_abs_error": small_error,
            "threshold": TOLERANCE,
            "passed": small_error <= TOLERANCE,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "regression_exact_antipodal_plane_rotation",
            "input": "e=(1,0,0,0), q=-e, g=(0.3,0.7,0.2,0)",
            "reference": "180-degree plane flip with the true unit axis (#655)",
            "candidate": f"max_abs_error={antipodal_error:.3e}",
            "max_abs_error": antipodal_error,
            "threshold": TOLERANCE,
            "passed": antipodal_error <= TOLERANCE,
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
        {
            "name": "regression_stop_gradient_at_the_code",
            "input": "RotationSTE.apply(e, q).sum().backward()",
            "reference": "the code receives no gradient",
            "candidate": f"q.grad is None: {stop_gradient}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": bool(stop_gradient),
            "artifact": "results/research/issue667/l3_commitment_alignment.md",
        },
    ]

    passed = all(behavior["passed"] for behavior in behaviors)
    evidence = {
        "candidate": candidate,
        "reference": reference,
        "verdict": "ALIGNED" if passed else "MISALIGNED",
        "alignment": {
            "path": "code",
            "behaviors": behaviors,
            "adaptations": [
                "The author code is single-level; the RQ stack applies the "
                "commitment term MSE(r_l, sg(q_l)) on the residual that enters "
                "each level's quantiser (paper-unspecified multi-level "
                "adaptation, checked by the true-recursion VJP).",
                "The hard selection, residual forward and codebook term are "
                "unchanged; the decoder reconstruction is the #666 single "
                "stop-gradient rotation.",
            ],
        },
        "deviation": {},
        "gap": "",
        "history": {
            "before_tree_commit": args.before_commit,
            "before_main": "f4dd0aadc089e7f7dcf8fd87a9ece6d6e5fe5c29",
            "after_candidate_commit": candidate["commit"],
            "old_l3_special_case_max_abs_deviation": old_deviation,
        },
        "experiment_records": {},
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

    short_commit = candidate["commit"][:12] or "nocmt"
    short_config = (candidate["config_sha256"] or "noconfig")[:12]
    evidence_path = (REPO / "results/research/issue354/mechanism_evidence"
                     / "TIGER_2018_rot2_rq/alignment"
                     / f"{short_commit}__{short_config}__issue667.json")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_path = REPO / "results/research/issue667/l3_commitment_alignment.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(
        f"| {behavior['name']} | {behavior['max_abs_error']:.3e} | "
        f"{behavior['threshold']:.0e} | {'PASS' if behavior['passed'] else 'FAIL'} |"
        for behavior in behaviors)
    report_path.write_text(
        "# Issue #667 L3 commitment alignment\n\n"
        f"- candidate tree: `{candidate['tree']}`\n"
        f"- before tree commit (#666): `{args.before_commit}`\n"
        f"- after commit: `{candidate['commit']}`\n"
        f"- source digest: `{candidate['source_digest']}`\n"
        f"- config sha256: `{candidate['config_sha256']}`\n"
        f"- reference: `{reference['id']}`\n"
        f"- verdict: **{evidence['verdict']}**\n\n"
        f"Command: `{sys.executable} results/research/issue667/"
        "l3_commitment_alignment.py`\n\n"
        "| behavior | max abs error | threshold | result |\n"
        "|---|---:|---:|---|\n"
        f"{rows}\n\n"
        "The removed #652 branch used `MSE(e - sg(q0) - sg(q1), sg(q2))`; the\n"
        "fixed L3 term is `MSE(r3, sg(q3))` with `r3` taken from the true\n"
        "rotation-based residual recursion.\n",
        encoding="utf-8")

    print(f"verdict: {evidence['verdict']}")
    print(f"evidence: {evidence_path.relative_to(REPO)}")
    print(f"report: {report_path.relative_to(REPO)}")
    for behavior in behaviors:
        print(f"[{'PASS' if behavior['passed'] else 'FAIL'}] {behavior['name']}: "
              f"{behavior['max_abs_error']:.3e}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
