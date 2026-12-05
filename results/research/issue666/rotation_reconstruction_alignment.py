#!/usr/bin/env python3
"""Issue #666 alignment evidence for the Rotation Trick reconstruction path.

Runs on the real ``RQVAE.forward`` of
``stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq`` with the production config,
fixed weights, fixed input and a fixed decoder-input upstream gradient.  The
reference is the author's single stop-gradient rotation + scale, computed by an
independent autograd expression over the same ``(e, Q, grad)``.

Writes the alignment JSON under the #354 evidence directory and a readable
Markdown record under ``results/research/issue666/``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

TOLERANCE = 1e-6
BEFORE_COMMIT = "14f414c64696240ef26e726c7096db6afb844a15"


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


def _model_and_inputs(seed: int = 17, dtype=torch.float32):
    torch.manual_seed(seed)
    model = RQVAE(entry._tokenizer_config(), in_dim=768).to(dtype)
    model.eval()
    x = torch.randn(8, 768, dtype=dtype)
    return model, x


def _decoder_input_vjp(model, x, grad):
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
    vjp = torch.autograd.grad(captured["d"], captured["e"], grad)[0]
    return vjp, captured["d"], captured["e"]


def _author_vjp(e, q, grad):
    e = e.detach().clone().requires_grad_(True)
    q = q.detach()
    eps = 1e-6
    ne = e.norm(dim=-1, keepdim=True)
    nq = q.norm(dim=-1, keepdim=True)
    u = e / (ne + eps)
    qn = q / (nq + eps)
    w = ((u + qn) / (u + qn).norm(dim=-1, keepdim=True)).detach()
    pre = (e - 2 * (e * w).sum(-1, keepdim=True) * w
           + 2 * (e * u.detach()).sum(-1, keepdim=True) * qn)
    out = pre * (nq / (ne + eps)).detach()
    return torch.autograd.grad(out, e, grad)[0]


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

    e_small = (torch.randn(1, 8) / 1.0).detach()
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
    parser.add_argument("--before-commit", default=BEFORE_COMMIT)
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

    model, x = _model_and_inputs()
    with torch.no_grad():
        encoded = model.encoder(x)
        quantized = model.rq(encoded)[0]
    generator = torch.Generator().manual_seed(666)
    grad = torch.randn(quantized.shape, generator=generator)

    candidate_vjp, decoder_input, e_cap = _decoder_input_vjp(model, x, grad)
    reference_vjp = _author_vjp(e_cap, quantized, grad)
    reconstruction_error = float((candidate_vjp - reference_vjp).abs().max())
    reconstruction_magnitude = float(reference_vjp.abs().max())
    reconstruction_limit = TOLERANCE * max(1.0, reconstruction_magnitude)

    model64, x64 = _model_and_inputs(dtype=torch.float64)
    with torch.no_grad():
        encoded64 = model64.encoder(x64)
        quantized64 = model64.rq(encoded64)[0]
    grad64 = torch.randn(quantized64.shape, generator=torch.Generator().manual_seed(666),
                          dtype=torch.float64)
    candidate64, _, e64 = _decoder_input_vjp(model64, x64, grad64)
    reference64 = _author_vjp(e64, quantized64, grad64)
    float64_error = float((candidate64 - reference64).abs().max())

    e_old = encoded.detach().clone().requires_grad_(True)
    q_graph = model.rq(e_old)[0]
    old_input = (RotationSTE.apply(e_old, q_graph.detach())
                 + (q_graph - q_graph.detach()))
    old_vjp = torch.autograd.grad(old_input, e_old, grad)[0]
    e_chain = encoded.detach().clone().requires_grad_(True)
    chain = torch.autograd.grad(model.rq(e_chain)[0], e_chain, grad)[0]
    chain_max = float(chain.abs().max())
    old_deviation = float((old_vjp - reference_vjp).abs().max())
    old_chain_identity = float((old_vjp - (reference_vjp + chain)).abs().max())

    with torch.no_grad():
        quantized_value = model.rq(encoded)[0]
        reconstructed = model(x)[0]
        decoder_value_error = float((reconstructed - model.decoder(quantized_value)).abs().max())
        tokens_forward = model(x)[3]
        tokens_rq = model.rq(encoded)[3]
        tokens_sid = model.get_indices(x)

    codebooks = [layer.get_code_embs() for layer in model.rq.vq_layers]
    reconstructed_graph = model(x)[0]
    codebook_grads = torch.autograd.grad(
        reconstructed_graph.sum(), codebooks, allow_unused=True)
    codebook_recon_grad = max(
        [float(g.abs().sum()) for g in codebook_grads if g is not None] or [0.0])

    parts_full = model(x)[1]
    with torch.no_grad():
        parts_rq = model.rq(encoded)[1]
    parts_error = max(
        float((a - b).abs().max())
        for full, rq in zip(parts_full, parts_rq) for a, b in zip(full, rq))

    normal_error, small_error, antipodal_error, stop_gradient = _operator_regressions()

    behaviors = [
        {
            "name": "real_reconstruction_vjp_matches_author_single_rotation",
            "input": "RQVAE real config, fixed seed 17, 8x768 input; fixed decoder-input gradient",
            "reference": "autograd of e - 2(e.w)w + 2(e.u_det)q_hat_det, scaled by ||Q||/(||e||+1e-6)",
            "candidate": f"reconstruction VJP max_abs_error={reconstruction_error:.3e}; "
                         f"|VJP|max={reconstruction_magnitude:.3e}; float64_max_abs={float64_error:.3e}",
            "max_abs_error": reconstruction_error,
            "threshold": reconstruction_limit,
            "passed": reconstruction_error <= reconstruction_limit and float64_error <= 1e-12,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "float64_reconstruction_vjp_matches_the_author",
            "input": "the same real RQVAE path cast to float64",
            "reference": "autograd of the author's single rotation + scale",
            "candidate": f"max_abs_error={float64_error:.3e}",
            "max_abs_error": float64_error,
            "threshold": 1e-12,
            "passed": float64_error <= 1e-12,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "old_parallel_chain_term_was_nonzero",
            "input": "the same encoder output and upstream gradient",
            "reference": "per-level residual-chain VJP d(sum(quant_l))/de",
            "candidate": f"chain max_abs={chain_max:.3e}",
            "max_abs_error": chain_max,
            "threshold": 0.0,
            "passed": chain_max > 0.0,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "old_full_path_deviated_from_the_author",
            "input": "old decoder input single + (quantized - quantized.detach())",
            "reference": "author single-rotation VJP",
            "candidate": f"deviation max_abs={old_deviation:.3e}; |old-(rot+chain)|={old_chain_identity:.3e}",
            "max_abs_error": old_deviation,
            "threshold": 1e-5,
            "passed": old_deviation > 1e-5 and old_chain_identity <= 1e-5,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "decoder_forward_is_the_hard_cumulative_q",
            "input": "the real forward output",
            "reference": "decoder(Q) with Q the per-level hard code sum",
            "candidate": f"max_abs_error={decoder_value_error:.3e}",
            "max_abs_error": decoder_value_error,
            "threshold": TOLERANCE,
            "passed": decoder_value_error <= TOLERANCE,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "hard_tokens_and_sid_are_unchanged",
            "input": "the same batch",
            "reference": "model.rq(argmin) tokens and model.get_indices",
            "candidate": "tokens equal across forward, rq and get_indices",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": bool(torch.equal(tokens_forward, tokens_rq)
                           and torch.equal(tokens_forward, tokens_sid)),
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "reconstruction_sends_no_gradient_to_the_codebooks",
            "input": "reconstructed.sum() backward",
            "reference": "codebooks update only through the VQ losses",
            "candidate": f"codebook reconstruction grad={codebook_recon_grad:.3e}",
            "max_abs_error": codebook_recon_grad,
            "threshold": 0.0,
            "passed": codebook_recon_grad == 0.0,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "commitment_and_codebook_parts_match_the_standalone_rq",
            "input": "model.forward parts vs model.rq(encoded) parts",
            "reference": "the RQ stack reports the same commitment/codebook terms",
            "candidate": f"max_abs_error={parts_error:.3e}",
            "max_abs_error": parts_error,
            "threshold": TOLERANCE,
            "passed": parts_error <= TOLERANCE,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "regression_normal_branch_matches_the_author",
            "input": "six random float32 rows",
            "reference": "analytic author VJP",
            "candidate": f"max_abs_error={normal_error:.3e}",
            "max_abs_error": normal_error,
            "threshold": TOLERANCE,
            "passed": normal_error <= TOLERANCE,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "regression_tiny_norm_branch_matches_the_author",
            "input": "||e||=1e-7, additive 1e-6 denominator",
            "reference": "analytic author VJP",
            "candidate": f"max_abs_error={small_error:.3e}",
            "max_abs_error": small_error,
            "threshold": TOLERANCE,
            "passed": small_error <= TOLERANCE,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "regression_exact_antipodal_plane_rotation",
            "input": "e=(1,0,0,0), q=-e, g=(0.3,0.7,0.2,0)",
            "reference": "180-degree plane flip with the true unit axis (#655)",
            "candidate": f"max_abs_error={antipodal_error:.3e}",
            "max_abs_error": antipodal_error,
            "threshold": TOLERANCE,
            "passed": antipodal_error <= TOLERANCE,
            "artifact": "results/research/issue666/rotation_alignment.md",
        },
        {
            "name": "regression_stop_gradient_at_the_code",
            "input": "RotationSTE.apply(e, q).sum().backward()",
            "reference": "the code receives no gradient",
            "candidate": f"q.grad is None: {stop_gradient}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": bool(stop_gradient),
            "artifact": "results/research/issue666/rotation_alignment.md",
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
                "The author code is single-level; the RQ stack applies one "
                "stop-gradient rotation at the decoder boundary with the "
                "cumulative hard Q = q0+q1+q2 (paper-unspecified multi-level "
                "adaptation).  The per-level residual chain no longer adds a "
                "parallel reconstruction VJP (issue #666).",
                "The exact-antipodal fallback and the additive 1e-6 "
                "denominators are the verified #655 operator behaviour.",
            ],
        },
        "deviation": {},
        "gap": "",
        "history": {
            "before_candidate_commit": args.before_commit,
            "after_candidate_commit": candidate["commit"],
            "old_reconstruction_vjp_max_abs_error": old_deviation,
            "chain_vjp_max_abs": chain_max,
        },
        "experiment_records": {},
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

    short_commit = candidate["commit"][:12] or "nocmt"
    short_config = (candidate["config_sha256"] or "noconfig")[:12]
    evidence_path = (REPO / "results/research/issue354/mechanism_evidence"
                     / "TIGER_2018_rot2_rq/alignment"
                     / f"{short_commit}__{short_config}__issue666.json")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_path = REPO / "results/research/issue666/rotation_alignment.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(
        f"| {behavior['name']} | {behavior['max_abs_error']:.3e} | "
        f"{behavior['threshold']:.0e} | {'PASS' if behavior['passed'] else 'FAIL'} |"
        for behavior in behaviors)
    report_path.write_text(
        "# Issue #666 Rotation Trick reconstruction path\n\n"
        f"- candidate tree: `{candidate['tree']}`\n"
        f"- before commit: `{args.before_commit}`\n"
        f"- after commit: `{candidate['commit']}`\n"
        f"- source digest: `{candidate['source_digest']}`\n"
        f"- config sha256: `{candidate['config_sha256']}`\n"
        f"- reference: `{reference['id']}`\n"
        f"- verdict: **{evidence['verdict']}**\n\n"
        f"Command: `{sys.executable} results/research/issue666/"
        "rotation_reconstruction_alignment.py`\n\n"
        "| behavior | max abs error | threshold | result |\n"
        "|---|---:|---:|---|\n"
        f"{rows}\n\n"
        "The old decoder entry `single + (quantized - quantized.detach())`\n"
        "kept the author rotation and added the per-level residual-chain VJP;\n"
        "the fixed entry is `RotationSTE.apply(encoded, quantized.detach())`.\n",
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
