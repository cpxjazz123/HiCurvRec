#!/usr/bin/env python3
"""Issue #668 alignment evidence for the QINCo base-codeword order.

The reference is the author's QINCoStep step output, with the candidate's
projection weights reordered from (xhat, base) to the author's (base, xhat):
    h = c + MLPconcat([c, xhat]); for block: h = h + MLP(block)(h).
The old candidate order c + F(P) is kept as the deviation check.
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
BEFORE_COMMIT = "1e4e91c63510166fd6fc5f97bd3cc2eea7309af4"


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
from model.qinco import QincoLayer  # noqa: E402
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


def _author_candidate_vectors(cond: QincoLayer, previous: torch.Tensor) -> torch.Tensor:
    dim = cond.dim
    base = cond.base.weight.unsqueeze(0).expand(previous.shape[0], -1, -1)
    weight = torch.cat([cond.proj.weight[:, dim:], cond.proj.weight[:, :dim]], dim=1)
    cc = torch.cat([base, previous.unsqueeze(1).expand_as(base)], dim=-1)
    h = base + F.linear(cc, weight, cond.proj.bias)
    for block in cond.blocks:
        h = h + block.mlp(h)
    return h


def _old_candidate_vectors(cond: QincoLayer, previous: torch.Tensor) -> torch.Tensor:
    base = cond.base.weight.unsqueeze(0).expand(previous.shape[0], -1, -1)
    pairs = torch.cat([previous.unsqueeze(1).expand_as(base), base], dim=-1)
    h = cond.proj(pairs.reshape(-1, 2 * cond.dim)).view(*base.shape)
    for block in cond.blocks:
        h = block(h)
    return base + h


def _model_and_latent(seed: int = 71, dtype=torch.float32):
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
                vectors = _author_candidate_vectors(layer.cond, cumulative)
                if layer.use_sk:
                    distances = torch.cdist(residual.unsqueeze(1), vectors).squeeze(1)
                    centered = layer.center_distance(distances).double()
                    soft = layer.sinkhorn(centered, layer.sk_epsilon, layer.sk_iters)
                    index = torch.argmax(soft, dim=-1)
                else:
                    distances = torch.cdist(residual.unsqueeze(1), vectors).squeeze(1)
                    index = torch.argmin(distances, dim=-1)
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

    torch.manual_seed(0)
    cond = QincoLayer(16, 8)
    previous = torch.randn(4, 8)
    author_vectors = _author_candidate_vectors(cond, previous)
    old_vectors = _old_candidate_vectors(cond, previous)
    candidate_vectors = cond.candidate_vectors(previous)
    standalone_error = float((candidate_vectors - author_vectors).abs().max())
    old_deviation = float((old_vectors - author_vectors).abs().max())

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

    grad_cond = model.rq.vq_layers[1].cond
    previous = torch.randn(4, int(model.rq.codebook_dim))
    index = torch.arange(previous.shape[0]) % grad_cond.size
    rows = torch.arange(previous.shape[0])
    candidate_input = previous.detach().clone().requires_grad_(True)
    candidate = grad_cond.candidate_vectors(candidate_input)
    candidate_grad = torch.autograd.grad(
        candidate[rows, index].sum(), candidate_input)[0]
    reference_input = previous.detach().clone().requires_grad_(True)
    reference_candidate = _author_candidate_vectors(grad_cond, reference_input)
    reference_grad = torch.autograd.grad(
        reference_candidate[rows, index].sum(), reference_input)[0]
    gradient_error = float((candidate_grad - reference_grad).abs().max())

    with torch.no_grad():
        first_layer = torch.cdist(latent, model.rq.vq_layers[0].get_code_embs()).argmin(-1)
    first_layer_ok = bool(torch.equal(tokens[:, 0], first_layer))

    reload_path = REPO / "results/research/issue668_reload.pt"
    torch.save(model.rq.state_dict(), reload_path)
    other, _ = _model_and_latent(seed=80)
    other.rq.load_state_dict(torch.load(reload_path))
    with torch.no_grad():
        reload_tokens = other.rq(latent)[3]
    reload_ok = bool(torch.equal(reload_tokens, tokens))
    reload_path.unlink()

    # Prefix gradients remain: the last level reaches earlier conditional params.
    model2, latent2 = _model_and_latent(seed=83)
    output2, parts2, _, _ = model2.rq(latent2)
    (output2.sum() + 0.25 * sum(parts2[-1])).backward()
    prefix_grad_ok = all(
        layer.cond.proj.weight.grad is not None
        and float(layer.cond.proj.weight.grad.abs().sum()) > 0
        for layer in model2.rq.vq_layers[1:])

    behaviors = [
        {
            "name": "candidate_vectors_match_the_author_base_first_order",
            "input": "QincoLayer(K=16, D=8), four random previous reconstructions",
            "reference": "h = c + MLPconcat([c, xhat]); h = h + MLP_block(h) over 4 blocks",
            "candidate": f"max_abs_error={standalone_error:.3e}",
            "max_abs_error": standalone_error,
            "threshold": TOLERANCE,
            "passed": standalone_error <= TOLERANCE,
            "artifact": "results/research/issue668/qinco_order_alignment.md",
        },
        {
            "name": "old_base_last_order_deviated_from_the_author",
            "input": "the removed c + F(P) order on the same weights/input",
            "reference": "the author base-first order",
            "candidate": f"max_abs_deviation={old_deviation:.3e}",
            "max_abs_error": old_deviation,
            "threshold": TOLERANCE,
            "passed": old_deviation > TOLERANCE,
            "artifact": "results/research/issue668/qinco_order_alignment.md",
        },
        {
            "name": "real_stack_selection_matches_the_author_order",
            "input": "real RQVAE qinco config, fixed seed 71, 8x32 latent",
            "reference": "layer-wise author candidates + baseline argmin/Sinkhorn assignment",
            "candidate": f"tokens_equal={tokens_match}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": tokens_match,
            "artifact": "results/research/issue668/qinco_order_alignment.md",
        },
        {
            "name": "real_stack_cumulative_reconstruction_matches_the_author_order",
            "input": "the same real stack",
            "reference": "sum of the author-order selected candidates",
            "candidate": f"max_abs_error={reconstruction_error:.3e}; "
                         f"|cumulative|max={float(reference_cumulative.abs().max()):.3e}; "
                         f"float64_max_abs={float64_error:.3e}",
            "max_abs_error": reconstruction_error,
            "threshold": reconstruction_limit,
            "passed": (reconstruction_error <= reconstruction_limit
                       and float64_error <= 1e-12 and tokens64_match),
            "artifact": "results/research/issue668/qinco_order_alignment.md",
        },
        {
            "name": "selected_candidate_gradient_matches_the_author_order",
            "input": "real conditional layer, fixed selected indices, differentiation to xhat",
            "reference": "autograd through the author base-first expression",
            "candidate": f"max_abs_error={gradient_error:.3e}",
            "max_abs_error": gradient_error,
            "threshold": TOLERANCE,
            "passed": gradient_error <= TOLERANCE,
            "artifact": "results/research/issue668/qinco_order_alignment.md",
        },
        {
            "name": "first_level_is_the_base_codebook_identity",
            "input": "the same real stack",
            "reference": "level-0 Euclidean argmin over the base codebook",
            "candidate": f"tokens_equal={first_layer_ok}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": first_layer_ok,
            "artifact": "results/research/issue668/qinco_order_alignment.md",
        },
        {
            "name": "checkpoint_reload_reproduces_the_sid",
            "input": "save/load the real RQ stack state dict",
            "reference": "the pre-save tokens",
            "candidate": f"tokens_equal={reload_ok}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": reload_ok,
            "artifact": "results/research/issue668/qinco_order_alignment.md",
        },
        {
            "name": "prefix_gradients_still_reach_earlier_conditional_layers",
            "input": "real stack, last-level loss + decoder path",
            "reference": "cond.proj gradients on all conditional levels are nonzero",
            "candidate": f"nonzero={prefix_grad_ok}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": prefix_grad_ok,
            "artifact": "results/research/issue668/qinco_order_alignment.md",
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
                "[base, xhat]; the reference reorders the first affine weight "
                "columns to the author order instead of changing the trained "
                "parameter layout.",
                "The RQ stack applies the step to the cumulative reconstruction "
                "and selects with the baseline argmin/Sinkhorn assignment; the "
                "two-segment forward and prefix gradients are unchanged.",
            ],
        },
        "deviation": {},
        "gap": "",
        "history": {
            "before_commit": args.before_commit,
            "after_candidate_commit": candidate_info["commit"],
            "old_base_last_max_abs_deviation": old_deviation,
        },
        "experiment_records": {},
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

    short_commit = candidate_info["commit"][:12] or "nocmt"
    short_config = (candidate_info["config_sha256"] or "noconfig")[:12]
    evidence_path = (REPO / "results/research/issue354/mechanism_evidence"
                     / "TIGER_2018_qinco3_rq/alignment"
                     / f"{short_commit}__{short_config}__issue668.json")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_path = REPO / "results/research/issue668/qinco_order_alignment.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(
        f"| {behavior['name']} | {behavior['max_abs_error']:.3e} | "
        f"{behavior['threshold']:.0e} | {'PASS' if behavior['passed'] else 'FAIL'} |"
        for behavior in behaviors)
    report_path.write_text(
        "# Issue #668 QINCo base-codeword order\n\n"
        f"- candidate tree: `{candidate_info['tree']}`\n"
        f"- before commit: `{args.before_commit}`\n"
        f"- after commit: `{candidate_info['commit']}`\n"
        f"- source digest: `{candidate_info['source_digest']}`\n"
        f"- config sha256: `{candidate_info['config_sha256']}`\n"
        f"- reference: `{reference['id']}`\n"
        f"- verdict: **{evidence['verdict']}**\n\n"
        f"Command: `{sys.executable} results/research/issue668/"
        "qinco_order_alignment.py`\n\n"
        "| behavior | max abs error | threshold | result |\n"
        "|---|---:|---:|---|\n"
        f"{rows}\n\n"
        "The fixed step is `h = c + P; h = block(h)` (base-first), not\n"
        "`c + blocks(P)`.\n",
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
