#!/usr/bin/env python3
"""Issue #669 alignment evidence for the QINCo residual-MLP biases.

Author QINCoStep uses bias=False in both residual-MLP linears and keeps the
bias only in the concatenation projection.  The reference here uses the
candidate's weights with the author's bias-free residual MLPs.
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
BEFORE_COMMIT = "a230045e752afc55dcecb6d16deaa80af3668319"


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

from model.model import RQVAE  # noqa: E402
from model.qinco import QincoLayer, ResidualBlock  # noqa: E402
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


def _author_block(block: ResidualBlock, x: torch.Tensor) -> torch.Tensor:
    first, second = block.mlp[0], block.mlp[2]
    return x + F.linear(F.relu(F.linear(x, first.weight, None)), second.weight, None)


def _model_and_latent(seed: int = 91, dtype=torch.float32):
    torch.manual_seed(seed)
    model = RQVAE(entry._tokenizer_config(), in_dim=768).to(dtype)
    model.eval()
    latent = torch.randn(8, int(model.rq.codebook_dim), dtype=dtype)
    return model, latent


def _reference_stack(rq, latent: torch.Tensor):
    residual = latent.clone()
    cumulative = torch.zeros_like(latent)
    tokens = []
    with torch.no_grad():
        for level, layer in enumerate(rq.vq_layers):
            if level == 0:
                index = torch.cdist(residual, layer.get_code_embs()).argmin(-1)
                quant = F.embedding(index, layer.get_code_embs())
            else:
                vectors = _author_vectors(layer.cond, cumulative)
                if layer.use_sk:
                    distances = torch.cdist(residual.unsqueeze(1), vectors).squeeze(1)
                    centered = layer.center_distance(distances).double()
                    soft = layer.sinkhorn(centered, layer.sk_epsilon, layer.sk_iters)
                    index = torch.argmax(soft, dim=-1)
                else:
                    index = torch.cdist(
                        residual.unsqueeze(1), vectors).squeeze(1).argmin(-1)
                quant = vectors[torch.arange(latent.shape[0]), index]
            tokens.append(index)
            residual = residual - quant
            cumulative = cumulative + quant
    return torch.stack(tokens, dim=1), cumulative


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
    reference = {
        "id": "arXiv:2401.14732 + facebookresearch/Qinco@5a324954",
        "artifacts": [
            {"path": str(md_path.relative_to(REPO)), "sha256": _sha(md_path)},
            {"path": str(code_path.relative_to(REPO)), "sha256": _sha(code_path)},
        ],
    }

    block = ResidualBlock(8, 16)
    biases_free = block.mlp[0].bias is None and block.mlp[2].bias is None
    torch.manual_seed(0)
    x = torch.randn(4, 8)
    first, second = block.mlp[0], block.mlp[2]
    output_bias = torch.randn(8)
    old_witness = x + F.linear(
        F.relu(F.linear(x, first.weight, torch.zeros(16))), second.weight, output_bias)
    author_witness = _author_block(block, x)
    witness_deviation = float((old_witness - author_witness).abs().max())
    block_error = float((block(x) - author_witness).abs().max())

    cond = QincoLayer(16, 8)
    projection_bias = cond.proj.bias is not None
    previous = torch.randn(4, 8)
    candidate_input = previous.detach().clone().requires_grad_(True)
    candidate = cond.candidate_vectors(candidate_input)
    reference_input = previous.detach().clone().requires_grad_(True)
    author_vectors = _author_vectors(cond, reference_input)
    rows = torch.arange(4)
    index = rows % cond.size
    candidate_grad = torch.autograd.grad(
        candidate[rows, index].sum(), candidate_input)[0]
    reference_grad = torch.autograd.grad(
        author_vectors[rows, index].sum(), reference_input)[0]
    value_error = float((candidate - author_vectors).abs().max())
    gradient_error = float((candidate_grad - reference_grad).abs().max())

    model, latent = _model_and_latent()
    output, parts, _, tokens = model.rq(latent)
    reference_tokens, reference_cumulative = _reference_stack(model.rq, latent)
    tokens_match = bool(torch.equal(tokens, reference_tokens))
    reconstruction_error = float((output - reference_cumulative).abs().max())
    reconstruction_limit = TOLERANCE * max(1.0, float(reference_cumulative.abs().max()))

    model64, latent64 = _model_and_latent(dtype=torch.float64)
    output64, _, _, tokens64 = model64.rq(latent64)
    reference_tokens64, reference_cumulative64 = _reference_stack(model64.rq, latent64)
    float64_error = float((output64 - reference_cumulative64).abs().max())
    tokens64_match = bool(torch.equal(tokens64, reference_tokens64))

    with torch.no_grad():
        first_layer = torch.cdist(latent, model.rq.vq_layers[0].get_code_embs()).argmin(-1)
    first_layer_ok = bool(torch.equal(tokens[:, 0], first_layer))

    reload_path = REPO / "results/research/issue669_reload.pt"
    torch.save(model.rq.state_dict(), reload_path)
    other, _ = _model_and_latent(seed=92)
    other.rq.load_state_dict(torch.load(reload_path))
    with torch.no_grad():
        reload_ok = bool(torch.equal(other.rq(latent)[3], tokens))
    reload_path.unlink()

    model2, latent2 = _model_and_latent(seed=93)
    output2, parts2, _, _ = model2.rq(latent2)
    (output2.sum() + 0.25 * sum(parts2[-1])).backward()
    prefix_grad_ok = all(
        layer.cond.proj.weight.grad is not None
        and float(layer.cond.proj.weight.grad.abs().sum()) > 0
        for layer in model2.rq.vq_layers[1:])

    behaviors = [
        {
            "name": "residual_mlp_linears_are_bias_free",
            "input": "ResidualBlock(d=8, h=16)",
            "reference": "author QINCoStep: Linear(d,h,bias=False) and Linear(h,d,bias=False)",
            "candidate": f"biases_absent={biases_free}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": bool(biases_free),
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "projection_keeps_its_bias",
            "input": "QincoLayer(K=16, D=8)",
            "reference": "author MLPconcat keeps its bias",
            "candidate": f"projection_bias_present={projection_bias}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": bool(projection_bias),
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "old_output_bias_witness_deviates_from_the_author",
            "input": "the same block weights with a nonzero second-linear bias",
            "reference": "the author bias-free block",
            "candidate": f"max_abs_deviation={witness_deviation:.3e}",
            "max_abs_error": witness_deviation,
            "threshold": TOLERANCE,
            "passed": witness_deviation > TOLERANCE,
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "candidate_block_matches_the_author_block",
            "input": "the same block and input",
            "reference": "the author bias-free block",
            "candidate": f"max_abs_error={block_error:.3e}",
            "max_abs_error": block_error,
            "threshold": TOLERANCE,
            "passed": block_error <= TOLERANCE,
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "conditional_network_values_match_the_author",
            "input": "QincoLayer, four random previous reconstructions",
            "reference": "base-first step with bias-free residual MLPs and biased projection",
            "candidate": f"max_abs_error={value_error:.3e}",
            "max_abs_error": value_error,
            "threshold": TOLERANCE,
            "passed": value_error <= TOLERANCE,
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "conditional_network_vjp_matches_the_author",
            "input": "fixed selected indices, differentiation to xhat",
            "reference": "autograd through the author bias-free expression",
            "candidate": f"max_abs_error={gradient_error:.3e}",
            "max_abs_error": gradient_error,
            "threshold": TOLERANCE,
            "passed": gradient_error <= TOLERANCE,
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "real_stack_selection_matches_the_author",
            "input": "real RQVAE qinco config, fixed seed 91, 8x32 latent",
            "reference": "author base-first, bias-free blocks + baseline argmin/Sinkhorn",
            "candidate": f"tokens_equal={tokens_match}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": tokens_match,
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "real_stack_cumulative_reconstruction_matches_the_author",
            "input": "the same real stack",
            "reference": "sum of the author-order, bias-free selected candidates",
            "candidate": f"max_abs_error={reconstruction_error:.3e}; "
                         f"float64_max_abs={float64_error:.3e}",
            "max_abs_error": reconstruction_error,
            "threshold": reconstruction_limit,
            "passed": (reconstruction_error <= reconstruction_limit
                       and float64_error <= 1e-12 and tokens64_match),
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "first_level_is_the_base_codebook_identity",
            "input": "the same real stack",
            "reference": "level-0 Euclidean argmin over the base codebook",
            "candidate": f"tokens_equal={first_layer_ok}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": first_layer_ok,
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "checkpoint_reload_reproduces_the_sid",
            "input": "save/load the real RQ stack state dict",
            "reference": "the pre-save tokens",
            "candidate": f"tokens_equal={reload_ok}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": reload_ok,
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
        },
        {
            "name": "prefix_gradients_still_reach_earlier_conditional_layers",
            "input": "real stack, last-level loss + decoder path",
            "reference": "cond.proj gradients on all conditional levels are nonzero",
            "candidate": f"nonzero={prefix_grad_ok}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": prefix_grad_ok,
            "artifact": "results/research/issue669/qinco_bias_alignment.md",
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
                "The candidate projects [xhat, base] while the author projects "
                "[base, xhat]; the reference reorders the projection weight "
                "columns instead of changing the trained layout.",
                "Only the residual-MLP linears are bias-free; the "
                "concatenation projection keeps its bias, and the base-first "
                "order from #668 is preserved.",
            ],
        },
        "deviation": {},
        "gap": "",
        "history": {
            "before_commit": args.before_commit,
            "after_candidate_commit": candidate_info["commit"],
            "old_output_bias_witness_max_abs_deviation": witness_deviation,
        },
        "experiment_records": {},
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

    short_commit = candidate_info["commit"][:12] or "nocmt"
    short_config = (candidate_info["config_sha256"] or "noconfig")[:12]
    evidence_path = (REPO / "results/research/issue354/mechanism_evidence"
                     / "TIGER_2018_qinco3_rq/alignment"
                     / f"{short_commit}__{short_config}__issue669.json")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_path = REPO / "results/research/issue669/qinco_bias_alignment.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows_text = "\n".join(
        f"| {behavior['name']} | {behavior['max_abs_error']:.3e} | "
        f"{behavior['threshold']:.0e} | {'PASS' if behavior['passed'] else 'FAIL'} |"
        for behavior in behaviors)
    report_path.write_text(
        "# Issue #669 QINCo residual-MLP biases\n\n"
        f"- candidate tree: `{candidate_info['tree']}`\n"
        f"- before commit: `{args.before_commit}`\n"
        f"- after commit: `{candidate_info['commit']}`\n"
        f"- source digest: `{candidate_info['source_digest']}`\n"
        f"- config sha256: `{candidate_info['config_sha256']}`\n"
        f"- reference: `{reference['id']}`\n"
        f"- verdict: **{evidence['verdict']}**\n\n"
        f"Command: `{sys.executable} results/research/issue669/"
        "qinco_bias_alignment.py`\n\n"
        "| behavior | max abs error | threshold | result |\n"
        "|---|---:|---:|---|\n"
        f"{rows_text}\n\n"
        "The fixed block is `x + Linear(h, d, bias=False)(ReLU(Linear(d, h, "
        "bias=False)x))`; only the projection keeps a bias.\n",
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
