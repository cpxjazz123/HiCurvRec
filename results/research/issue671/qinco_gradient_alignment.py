#!/usr/bin/env python3
"""Issue #671 alignment evidence for the QINCo training gradient.

The author trains QINCo codebooks/conditional networks through the prefix
reconstruction sum only.  The trainer's full loss also carries the local
codebook term; this evidence compares every QINCo parameter's gradient from
the full loss with the independent prefix-only reference.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TOLERANCE = 1e-6
BEFORE_COMMIT = "37324044e5d480cbea2df22a267ae7808b1bb304"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if all((parent / marker).is_dir()
               for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return parent
    raise RuntimeError("cannot locate the repository root above " + str(here))


REPO = _repo_root()
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq"
sys.path.insert(0, str(TREE))

from model.layers import RQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402
from model.qinco import QincoLayer  # noqa: E402
from losses import build_loss  # noqa: E402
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


def _small_config():
    return SimpleNamespace(
        codebook_num=3, codebook_dim=8, codebook_size=16, vq_type="qinco",
        beta=0.25, sk_epsilon=-1.0, sk_iters=-1, fix_code_embs=False,
        ema_decay=0.99)


def _qinco_params(rq: RQLayer):
    params = {"l0.embed": rq.vq_layers[0].embed.weight}
    for level, layer in enumerate(rq.vq_layers[1:], 1):
        params[f"l{level}.base"] = layer.cond.base.weight
        params[f"l{level}.proj"] = layer.cond.proj.weight
        params[f"l{level}.proj_bias"] = layer.cond.proj.bias
        for index, block in enumerate(layer.cond.blocks):
            params[f"l{level}.b{index}.w1"] = block.mlp[0].weight
            params[f"l{level}.b{index}.w2"] = block.mlp[2].weight
    return params


def _grads(loss, params):
    grads = torch.autograd.grad(
        loss, list(params.values()), retain_graph=True, allow_unused=True)
    return {name: (torch.zeros_like(param) if grad is None else grad)
            for (name, param), grad in zip(params.items(), grads)}


def _losses(rq: RQLayer, config, x: torch.Tensor):
    reconstructed, parts, _, tokens = rq(x)
    criterion = build_loss(config)
    total, components = criterion(reconstructed, x, parts)
    latent = rq.qinco_latent
    prefix = sum(F.mse_loss(item, latent) for item in rq.qinco_prefixes)
    commitment = float(config.beta) * sum(commit for commit, _ in parts) / len(parts)
    return total + prefix, prefix, components, commitment, reconstructed, tokens


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before-commit", default=BEFORE_COMMIT)
    args = parser.parse_args()

    audit = _audit_module()
    config_sha, config, config_path = audit.config_info(TREE)
    candidate_info = {
        "arm": "TIGER_2018_qinco3_rq",
        "tree": str(TREE.relative_to(REPO)),
        "commit": audit.candidate_commit(str(REPO), TREE),
        "source_digest": audit.source_digest(TREE),
        "config_sha256": config_sha,
        "config": config,
        "config_path": str(config_path),
    }
    md_path = REPO / "reprodce_data/md/10_QINCo.md"
    code_path = REPO / "reprodce_data/code/Qinco/qinco_v1/model_qinco.py"
    train_path = REPO / "reprodce_data/code/Qinco/qinco_v1/train_qinco.py"
    reference = {
        "id": "arXiv:2401.14732 + facebookresearch/Qinco@5a324954",
        "artifacts": [
            {"path": str(md_path.relative_to(REPO)), "sha256": _sha(md_path)},
            {"path": str(code_path.relative_to(REPO)), "sha256": _sha(code_path)},
            {"path": str(train_path.relative_to(REPO)), "sha256": _sha(train_path)},
        ],
    }

    torch.manual_seed(0)
    rq = RQLayer(_small_config())
    x = torch.randn(32, 8)
    full, prefix, components, _, _, _ = _losses(rq, _small_config(), x)
    params = _qinco_params(rq)
    full_grads = _grads(full, params)
    prefix_grads = _grads(prefix, params)
    small_error = max(float((full_grads[name] - prefix_grads[name]).abs().max())
                      for name in params)

    torch.manual_seed(1)
    rq_local = RQLayer(_small_config())
    x_local = torch.randn(32, 8).requires_grad_(True)
    _, _, local_components, _, _, _ = _losses(rq_local, _small_config(), x_local)
    local_parts = rq_local(x_local)[1]
    codebook_graph_free = not local_parts[-1][1].requires_grad
    local_grads = _grads(local_components["quantization"], _qinco_params(rq_local))
    local_grad_max = max(float(grad.abs().max()) for grad in local_grads.values())

    torch.manual_seed(2)
    rq_prefix = RQLayer(_small_config())
    x_prefix = torch.randn(32, 8)
    _, prefix_only, _, _, _, _ = _losses(rq_prefix, _small_config(), x_prefix)
    prefix_only_grads = _grads(prefix_only, _qinco_params(rq_prefix))
    later_to_earlier = float(prefix_only_grads["l1.proj"].abs().max())

    torch.manual_seed(3)
    real_config = entry._tokenizer_config()
    real_rq = RQLayer(real_config)
    real_x = torch.randn(8, int(real_config.codebook_dim))
    real_full, real_prefix, _, _, _, real_tokens = _losses(real_rq, real_config, real_x)
    real_params = _qinco_params(real_rq)
    real_full_grads = _grads(real_full, real_params)
    real_prefix_grads = _grads(real_prefix, real_params)
    real_error = max(float((real_full_grads[name] - real_prefix_grads[name]).abs().max())
                     for name in real_params)

    torch.manual_seed(4)
    model = RQVAE(real_config, in_dim=768)
    embeddings = torch.randn(8, 768)
    reconstructed, parts, _, model_tokens = model(embeddings)
    criterion = build_loss(real_config)
    total, comps = criterion(reconstructed, embeddings, parts)
    model_prefix = sum(F.mse_loss(item, model.rq.qinco_latent)
                       for item in model.rq.qinco_prefixes)
    model_full = total + model_prefix
    model_commit = float(real_config.beta) * sum(commit for commit, _ in parts) / len(parts)
    framework = comps["reconstruction"] + model_commit + model_prefix
    flat = {}
    for group, values in (("encoder", model.encoder.parameters()),
                          ("decoder", model.decoder.parameters())):
        for index, param in enumerate(values):
            flat[f"{group}.{index}"] = param
    full_framework_grads = _grads(model_full, flat)
    reference_framework_grads = _grads(framework, flat)
    framework_error = max(
        float((full_framework_grads[name] - reference_framework_grads[name]).abs().max())
        for name in flat)

    bias_free = all(
        layer.cond.blocks[0].mlp[0].bias is None and layer.cond.blocks[0].mlp[2].bias is None
        for layer in model.rq.vq_layers[1:])
    cond = model.rq.vq_layers[1].cond
    previous = torch.randn(4, int(model.rq.codebook_dim))
    candidates = cond.candidate_vectors(previous)
    author = _author_vectors(cond, previous)
    order_error = float((candidates - author).abs().max())
    order_limit = TOLERANCE * max(1.0, float(author.abs().max()))

    reload_path = REPO / "results/research/issue671_reload.pt"
    torch.save(model.rq.state_dict(), reload_path)
    other = RQVAE(real_config, in_dim=768)
    other.rq.load_state_dict(torch.load(reload_path))
    with torch.no_grad():
        encoded = model.encoder(embeddings)
        reload_ok = bool(torch.equal(other.rq(encoded)[3], model.rq(encoded)[3]))
    reload_path.unlink()

    behaviors = [
        {
            "name": "full_training_gradient_matches_the_prefix_reference",
            "input": "three-level QINCo stack, 32x8 input, full trainer loss",
            "reference": "prefix reconstruction sum gradients per QINCo parameter",
            "candidate": f"max_abs_error={small_error:.3e}",
            "max_abs_error": small_error,
            "threshold": TOLERANCE,
            "passed": small_error <= TOLERANCE,
            "artifact": "results/research/issue671/qinco_gradient_alignment.md",
        },
        {
            "name": "local_codebook_term_has_no_qinco_parameter_gradient",
            "input": "the same stack with an input that requires grad",
            "reference": "the local codebook value has no codeword-side graph",
            "candidate": f"graph_free={codebook_graph_free}; param_grad_max={local_grad_max:.3e}",
            "max_abs_error": local_grad_max,
            "threshold": 0.0,
            "passed": codebook_graph_free and local_grad_max == 0.0,
            "artifact": "results/research/issue671/qinco_gradient_alignment.md",
        },
        {
            "name": "later_prefix_still_reaches_earlier_levels",
            "input": "prefix-only loss on a fresh stack",
            "reference": "level-1 conditional projection receives a nonzero gradient",
            "candidate": f"level1_proj_grad_max={later_to_earlier:.3e}",
            "max_abs_error": later_to_earlier,
            "threshold": 0.0,
            "passed": later_to_earlier > 0.0,
            "artifact": "results/research/issue671/qinco_gradient_alignment.md",
        },
        {
            "name": "real_config_full_gradient_matches_the_prefix_reference",
            "input": "real RQVAE qinco config, 8x32 latent",
            "reference": "prefix reconstruction sum gradients",
            "candidate": f"max_abs_error={real_error:.3e}",
            "max_abs_error": real_error,
            "threshold": TOLERANCE,
            "passed": real_error <= TOLERANCE,
            "artifact": "results/research/issue671/qinco_gradient_alignment.md",
        },
        {
            "name": "encoder_decoder_keep_framework_gradients",
            "input": "real RQVAE, reconstruction + beta*commitment + prefix",
            "reference": "the same full loss without the local codebook term",
            "candidate": f"max_abs_error={framework_error:.3e}",
            "max_abs_error": framework_error,
            "threshold": TOLERANCE,
            "passed": framework_error <= TOLERANCE,
            "artifact": "results/research/issue671/qinco_gradient_alignment.md",
        },
        {
            "name": "base_first_bias_free_and_reload_still_hold",
            "input": "real model after the fix",
            "reference": "#668 order + #669 bias-free blocks + reload SID",
            "candidate": f"order_error={order_error:.3e}; "
                         f"|vectors|max={float(author.abs().max()):.3e}; "
                         f"bias_free={bias_free}; reload={reload_ok}",
            "max_abs_error": order_error,
            "threshold": order_limit,
            "passed": order_error <= order_limit and bias_free and reload_ok,
            "artifact": "results/research/issue671/qinco_gradient_alignment.md",
        },
    ]

    passed = all(behavior["passed"] for behavior in behaviors)
    evidence = {
        "candidate": candidate_info,
        "reference": reference,
        "verdict": "ALIGNED" if passed else "MISALIGNED",
        "alignment": {
            "path": "code",
            "behaviors": behaviors,
            "adaptations": [
                "The author has fixed embeddings and trains the quantizer "
                "through the prefix sum; the project's local codebook term is "
                "kept as a reported value but its codeword-side graph is "
                "detached so QINCo parameters see only the prefix objective.",
                "Reconstruction and beta*commitment keep their framework "
                "gradients to the encoder/decoder; the #668 order, #669 "
                "bias-free blocks and #670 init isolation are unchanged.",
            ],
        },
        "deviation": {},
        "gap": "",
        "history": {
            "before_commit": args.before_commit,
            "after_candidate_commit": candidate_info["commit"],
        },
        "experiment_records": {
            "note": "Issue #671 explicitly forbids full Stage2/Stage3 runs; "
                    "this record contains mechanism and regression evidence only.",
        },
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

    short_commit = candidate_info["commit"][:12] or "nocmt"
    short_config = (candidate_info["config_sha256"] or "noconfig")[:12]
    evidence_path = (REPO / "results/research/issue354/mechanism_evidence"
                     / "TIGER_2018_qinco3_rq/alignment"
                     / f"{short_commit}__{short_config}__issue671.json")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_path = REPO / "results/research/issue671/qinco_gradient_alignment.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(
        f"| {behavior['name']} | {behavior['max_abs_error']:.3e} | "
        f"{behavior['threshold']:.0e} | {'PASS' if behavior['passed'] else 'FAIL'} |"
        for behavior in behaviors)
    report_path.write_text(
        "# Issue #671 QINCo training gradient\n\n"
        f"- candidate tree: `{candidate_info['tree']}`\n"
        f"- before commit: `{args.before_commit}`\n"
        f"- after commit: `{candidate_info['commit']}`\n"
        f"- source digest: `{candidate_info['source_digest']}`\n"
        f"- config sha256: `{candidate_info['config_sha256']}`\n"
        f"- reference: `{reference['id']}`\n"
        f"- verdict: **{evidence['verdict']}**\n\n"
        f"Command: `{sys.executable} results/research/issue671/"
        "qinco_gradient_alignment.py`\n\n"
        "| behavior | max abs error | threshold | result |\n"
        "|---|---:|---:|---|\n"
        f"{rows}\n\n"
        "QINCo codebooks/conditional networks now train only through the "
        "prefix reconstruction sum; the local codebook value carries no "
        "codeword-side graph.\n",
        encoding="utf-8")

    print(f"verdict: {evidence['verdict']}")
    print(f"evidence: {evidence_path.relative_to(REPO)}")
    print(f"report: {report_path.relative_to(REPO)}")
    for behavior in behaviors:
        print(f"[{'PASS' if behavior['passed'] else 'FAIL'}] {behavior['name']}: "
              f"{behavior['max_abs_error']:.3e}")
    return 0 if passed else 1


def _author_vectors(cond: QincoLayer, previous: torch.Tensor) -> torch.Tensor:
    dim = cond.dim
    base = cond.base.weight.unsqueeze(0).expand(previous.shape[0], -1, -1)
    weight = torch.cat([cond.proj.weight[:, dim:], cond.proj.weight[:, :dim]], dim=1)
    cc = torch.cat([base, previous.unsqueeze(1).expand_as(base)], dim=-1)
    h = base + F.linear(cc, weight, cond.proj.bias)
    for block in cond.blocks:
        first, second = block.mlp[0], block.mlp[2]
        h = h + F.linear(F.relu(F.linear(h, first.weight, None)), second.weight, None)
    return h


if __name__ == "__main__":
    raise SystemExit(main())
