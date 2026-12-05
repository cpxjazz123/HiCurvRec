#!/usr/bin/env python3
"""Issue #670 alignment evidence for the QINCo codebook initialization.

The author first fits a conventional residual quantizer and writes its tables
into QINCo; the conditional networks do not participate.  The reference here
is an independent traditional RQ (KMeans -> nearest raw codeword -> subtract)
computed with the same seed and input.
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
from sklearn.cluster import KMeans

TOLERANCE = 1e-6
BEFORE_COMMIT = "d5b48392f9d58568808f839cbfa9d2b1251be045"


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
from model.layers import RQLayer  # noqa: E402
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


def _traditional(rq, latent):
    tables = []
    residual = latent.detach().clone()
    for layer in rq.vq_layers:
        kmeans = KMeans(n_clusters=layer.n_embed, n_init="auto", random_state=42)
        centers = torch.tensor(
            kmeans.fit(residual.detach().cpu().numpy()).cluster_centers_,
            dtype=torch.float32)
        tables.append(centers)
        index = torch.cdist(residual, centers).argmin(-1)
        residual = residual - centers[index]
    return tables, residual


def _old_init(rq, latent):
    residual = latent.detach().clone()
    for layer in rq.vq_layers:
        kmeans = KMeans(n_clusters=layer.n_embed, n_init="auto", random_state=42)
        centers = torch.tensor(
            kmeans.fit(residual.detach().cpu().numpy()).cluster_centers_,
            dtype=torch.float32)
        table = layer.cond.base.weight if layer.conditional else layer.embed.weight
        table.data.copy_(centers)
        if layer.conditional:
            vectors = layer.cond.candidate_vectors(residual)
            index = torch.cdist(residual.unsqueeze(1), vectors).squeeze(1).argmin(-1)
            quant = vectors[torch.arange(residual.shape[0]), index]
        else:
            quant = centers[torch.cdist(residual, centers).argmin(-1)]
        residual = (residual - quant).detach()
    return residual


def _small_stack(seed: int = 101):
    from types import SimpleNamespace
    torch.manual_seed(seed)
    config = SimpleNamespace(
        codebook_num=3, codebook_dim=8, codebook_size=16, vq_type="qinco",
        beta=0.25, sk_epsilon=-1.0, sk_iters=-1, fix_code_embs=False,
        ema_decay=0.99)
    return RQLayer(config), torch.randn(128, 8)


def _real_model(seed: int = 103):
    torch.manual_seed(seed)
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.eval()
    return model, torch.randn(512, 768)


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
    code_path = REPO / "reprodce_data/code/Qinco/qinco_v1/train_qinco.py"
    reference = {
        "id": "arXiv:2401.14732 + facebookresearch/Qinco@5a324954",
        "artifacts": [
            {"path": str(md_path.relative_to(REPO)), "sha256": _sha(md_path)},
            {"path": str(code_path.relative_to(REPO)), "sha256": _sha(code_path)},
        ],
    }

    rq, latent = _small_stack()
    reference_tables, reference_residual = _traditional(rq, latent)
    residual = rq.init_codebook(latent, torch.device("cpu"))
    residual_error = float((residual - reference_residual).abs().max())
    table_errors = []
    for layer, table in zip(rq.vq_layers, reference_tables):
        actual = layer.cond.base.weight.detach() if layer.conditional else layer.embed.weight.detach()
        table_errors.append(float((actual - table).abs().max()))
    rq_old_a, latent_old = _small_stack(seed=105)
    rq_old_b, _ = _small_stack(seed=106)
    with torch.no_grad():
        for layer in rq_old_b.vq_layers[1:]:
            layer.cond.proj.weight.mul_(0.5)
    old_residual_a = _old_init(rq_old_a, latent_old)
    old_residual_b = _old_init(rq_old_b, latent_old)
    old_deviation = float((old_residual_a - old_residual_b).abs().max())

    rq_a, latent_a = _small_stack(seed=107)
    rq_b, _ = _small_stack(seed=108)
    with torch.no_grad():
        for layer in rq_b.vq_layers[1:]:
            layer.cond.proj.weight.mul_(0.5)
    rq_a.init_codebook(latent_a, torch.device("cpu"))
    rq_b.init_codebook(latent_a, torch.device("cpu"))
    independence_error = 0.0
    for layer_a, layer_b in zip(rq_a.vq_layers, rq_b.vq_layers):
        table_a = layer_a.cond.base.weight if layer_a.conditional else layer_a.embed.weight
        table_b = layer_b.cond.base.weight if layer_b.conditional else layer_b.embed.weight
        independence_error = max(independence_error,
                                 float((table_a - table_b).abs().max()))

    model, embeddings = _real_model()
    with torch.no_grad():
        encoded = model.encoder(embeddings)
    real_tables, _ = _traditional(model.rq, encoded)
    model.init_codebook(embeddings)
    real_errors = []
    for layer, table in zip(model.rq.vq_layers, real_tables):
        actual = layer.cond.base.weight.detach() if layer.conditional else layer.embed.weight.detach()
        real_errors.append(float((actual - table).abs().max()))
    real_error = max(real_errors)

    model2, embeddings2 = _real_model(seed=109)
    for layer in model2.rq.vq_layers[1:]:
        def _forbidden(*_args, **_kwargs):
            raise AssertionError("init must not call cond.candidate_vectors")
        layer.cond.candidate_vectors = _forbidden
    model2.init_codebook(embeddings2)

    cond = model.rq.vq_layers[1].cond
    previous = torch.randn(4, int(model.rq.codebook_dim))
    candidates = cond.candidate_vectors(previous)
    author = _author_vectors(cond, previous)
    candidate_error = float((candidates - author).abs().max())
    bias_free = all(
        layer.cond.blocks[0].mlp[0].bias is None and layer.cond.blocks[0].mlp[2].bias is None
        for layer in model.rq.vq_layers[1:])

    with torch.no_grad():
        output, _, _, tokens = model.rq(encoded)
    finite = bool(torch.isfinite(output).all())
    reload_path = REPO / "results/research/issue670_reload.pt"
    torch.save(model.rq.state_dict(), reload_path)
    other, _ = _real_model(seed=110)
    other.rq.load_state_dict(torch.load(reload_path))
    with torch.no_grad():
        reload_ok = bool(torch.equal(other.rq(encoded)[3], tokens))
    reload_path.unlink()

    model3, embeddings3 = _real_model(seed=111)
    model3.init_codebook(embeddings3)
    with torch.no_grad():
        encoded3 = model3.encoder(embeddings3)
    output3, parts3, _, _ = model3.rq(encoded3)
    (output3.sum() + 0.25 * sum(parts3[-1])).backward()
    prefix_grad_ok = all(
        layer.cond.proj.weight.grad is not None
        and float(layer.cond.proj.weight.grad.abs().sum()) > 0
        for layer in model3.rq.vq_layers[1:])

    behaviors = [
        {
            "name": "init_matches_traditional_residual_kmeans",
            "input": "three-level QINCo stack, 128x8 latent, seed 42 KMeans",
            "reference": "independent conventional RQ: KMeans -> nearest raw codeword -> subtract",
            "candidate": f"residual_error={residual_error:.3e}; table_errors={table_errors}",
            "max_abs_error": max([residual_error, *table_errors]),
            "threshold": TOLERANCE,
            "passed": residual_error <= TOLERANCE and max(table_errors) <= TOLERANCE,
            "artifact": "results/research/issue670/qinco_init_alignment.md",
        },
        {
            "name": "old_init_depended_on_the_conditional_network",
            "input": "the removed conditional-candidate subtraction with two cond weight draws",
            "reference": "the old residual differs when cond.proj changes",
            "candidate": f"max_abs_deviation={old_deviation:.3e}",
            "max_abs_error": old_deviation,
            "threshold": TOLERANCE,
            "passed": old_deviation > TOLERANCE,
            "artifact": "results/research/issue670/qinco_init_alignment.md",
        },
        {
            "name": "init_is_independent_of_the_conditional_network_weights",
            "input": "two three-level stacks with different cond.proj weights",
            "reference": "the fixed tables are identical",
            "candidate": f"max_abs_error={independence_error:.3e}",
            "max_abs_error": independence_error,
            "threshold": TOLERANCE,
            "passed": independence_error <= TOLERANCE,
            "artifact": "results/research/issue670/qinco_init_alignment.md",
        },
        {
            "name": "real_entry_writes_the_traditional_tables",
            "input": "real RQVAE config, 512x768 embeddings, production init_codebook",
            "reference": "independent traditional RQ over the encoder output",
            "candidate": f"max_abs_error={real_error:.3e}; levels={len(real_errors)}",
            "max_abs_error": real_error,
            "threshold": TOLERANCE,
            "passed": real_error <= TOLERANCE,
            "artifact": "results/research/issue670/qinco_init_alignment.md",
        },
        {
            "name": "real_entry_init_does_not_call_candidate_vectors",
            "input": "conditional candidate_vectors replaced by a raising stub",
            "reference": "the production init completes without calling it",
            "candidate": "completed",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": True,
            "artifact": "results/research/issue670/qinco_init_alignment.md",
        },
        {
            "name": "base_first_order_and_bias_free_blocks_still_hold",
            "input": "real conditional layer after the init",
            "reference": "#668 base-first order + #669 bias-free residual MLPs",
            "candidate": f"vector_error={candidate_error:.3e}; bias_free={bias_free}",
            "max_abs_error": candidate_error,
            "threshold": TOLERANCE,
            "passed": candidate_error <= TOLERANCE and bias_free,
            "artifact": "results/research/issue670/qinco_init_alignment.md",
        },
        {
            "name": "post_init_forward_reload_and_prefix_gradients",
            "input": "real stack after production init_codebook",
            "reference": "finite forward, reload reproduces tokens, prefix grads nonzero",
            "candidate": f"finite={finite}; reload={reload_ok}; prefix_grads={prefix_grad_ok}",
            "max_abs_error": 0.0,
            "threshold": 0.0,
            "passed": finite and reload_ok and prefix_grad_ok,
            "artifact": "results/research/issue670/qinco_init_alignment.md",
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
                "The project keeps its conventional residual KMeans as the base "
                "table source; the fit and subtraction now use only the table "
                "rows, and the tables are written to embed/cond.base.",
                "The conditional network, the base-first order and the "
                "bias-free residual MLPs are untouched; post-init forward, "
                "prefix gradients and reload still hold.",
            ],
        },
        "deviation": {},
        "gap": "",
        "history": {
            "before_commit": args.before_commit,
            "after_candidate_commit": candidate_info["commit"],
            "old_init_conditional_weight_max_abs_deviation": old_deviation,
        },
        "experiment_records": {
            "note": "Issue #670 explicitly forbids full Stage2/Stage3 runs; "
                    "this record contains mechanism and regression evidence only.",
        },
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

    short_commit = candidate_info["commit"][:12] or "nocmt"
    short_config = (candidate_info["config_sha256"] or "noconfig")[:12]
    evidence_path = (REPO / "results/research/issue354/mechanism_evidence"
                     / "TIGER_2018_qinco3_rq/alignment"
                     / f"{short_commit}__{short_config}__issue670.json")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_path = REPO / "results/research/issue670/qinco_init_alignment.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(
        f"| {behavior['name']} | {behavior['max_abs_error']:.3e} | "
        f"{behavior['threshold']:.0e} | {'PASS' if behavior['passed'] else 'FAIL'} |"
        for behavior in behaviors)
    report_path.write_text(
        "# Issue #670 QINCo codebook initialization\n\n"
        f"- candidate tree: `{candidate_info['tree']}`\n"
        f"- before commit: `{args.before_commit}`\n"
        f"- after commit: `{candidate_info['commit']}`\n"
        f"- source digest: `{candidate_info['source_digest']}`\n"
        f"- config sha256: `{candidate_info['config_sha256']}`\n"
        f"- reference: `{reference['id']}`\n"
        f"- verdict: **{evidence['verdict']}**\n\n"
        f"Command: `{sys.executable} results/research/issue670/"
        "qinco_init_alignment.py`\n\n"
        "| behavior | max abs error | threshold | result |\n"
        "|---|---:|---:|---|\n"
        f"{rows}\n\n"
        "The fixed init fits each level's raw base table, selects the nearest "
        "raw codeword and subtracts it; the conditional network is not used.\n",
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
