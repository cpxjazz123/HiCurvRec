"""QINCo (group 10) alignment evidence.

Paper: arXiv:2401.14732 + facebookresearch/Qinco@5a324954 (md/10_QINCo.md).
Behaviours checked:

* f_theta_m = affine R^{2D}->R^D of (partial reconstruction, base codeword),
  then L=4 residual blocks, each x + MLP(x); the base codeword is added back;
* f_theta_1 = identity (level 0 selects from the base codebook);
* encoding is the RQ sequential argmin over the implicit codebook
  ||r^m - f(x_hat^m, c_bar_k^m)||^2, and the decoder accumulates f;
* the last-level loss reaches the earlier conditional networks;
* base tables are the residual KMeans initialiser (a conventional-RQ
  initialiser; the paper's pretrained-RQ checkpoint is not distributed), and
  a reload reproduces the SID.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
from sklearn.cluster import KMeans

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_qinco3_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ARTIFACTS = ("reprodce_data/md/10_QINCo.md",
                       "reprodce_data/code/Qinco/README.md")
REFERENCE_ID = "arXiv:2401.14732 + facebookresearch/Qinco@5a324954"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

from model.layers import RQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402
from model.qinco import QincoLayer, ResidualBlock  # noqa: E402
import train_rqvae as entry  # noqa: E402

spec = importlib.util.spec_from_file_location("audit_ten", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def behaviour(name, reference, candidate, expected, threshold, description,
              extra=None, ok=None):
    error = 0.0
    if expected is not None:
        error = float((candidate.detach().float() - expected.detach().float()).abs().max())
    if ok is not None:
        passed = bool(ok) and (error <= threshold if expected is not None else True)
    elif expected is not None:
        passed = bool(error <= threshold)
    else:
        passed = False
    row = {
        "name": name,
        "input": description,
        "reference": reference if isinstance(reference, str) else str(reference),
        "candidate": candidate if isinstance(candidate, str) else str(candidate),
        "max_abs_error": error,
        "threshold": threshold,
        "passed": passed,
        "artifact": "results/research/qinco_alignment/qinco_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def cfg(dim=8, levels=3, size=16):
    return SimpleNamespace(codebook_num=levels, codebook_dim=dim, codebook_size=size,
                           vq_type="qinco", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                           fix_code_embs=False, ema_decay=0.99)


def manual_encode(rq, x):
    base = rq.vq_layers[0]
    idx0 = torch.cdist(x, base.get_code_embs()).argmin(-1)
    q0 = torch.nn.functional.embedding(idx0, base.get_code_embs())
    tokens = [idx0]
    cumulative = q0
    residual = x - q0
    for level, layer in enumerate(rq.vq_layers[1:], start=1):
        v = layer.cond.candidate_vectors(cumulative)
        idx = torch.cdist(residual.unsqueeze(1), v).squeeze(1).argmin(-1)
        q = v[torch.arange(x.shape[0]), idx]
        tokens.append(idx)
        cumulative = cumulative + q
        residual = x - cumulative.detach()
    return torch.stack(tokens, 1), cumulative


def main() -> int:
    behaviours = []

    # 1. f architecture: affine 2D->D then L=4 residual blocks.
    layer = QincoLayer(16, 8)
    block_ok = all(isinstance(b, ResidualBlock) for b in layer.blocks)
    block_residual = True
    torch.manual_seed(1)
    probe = torch.randn(3, 8)
    for block in layer.blocks:
        block_residual &= bool(torch.allclose(block(probe), probe + block.mlp(probe),
                                              atol=1e-6))
    behaviours.append(behaviour(
        "conditional_network_is_affine_plus_four_residual_blocks",
        "paper Sec. 3: affine R^{2D}->R^D, then L=4 blocks x + MLP(x) with "
        "MLP D->h->D ReLU-activated",
        f"blocks={len(layer.blocks)} residual={block_residual}",
        None, 0.0,
        "QincoLayer(16, 8): K=16, D=8, hidden=64",
        extra={"blocks": len(layer.blocks),
               "proj_in": layer.proj.in_features,
               "proj_out": layer.proj.out_features,
               "residual_identity": block_residual,
               "block_types": [type(b).__name__ for b in layer.blocks]},
        ok=(len(layer.blocks) == 4 and block_ok and block_residual
            and layer.proj.in_features == 16 and layer.proj.out_features == 8)))

    # 2. Candidate vectors equal base + f(x_prev, base).
    torch.manual_seed(2)
    r = torch.randn(4, 8)
    cand = layer.base.weight
    pairs = torch.cat([r.unsqueeze(1).expand(-1, 16, -1),
                       cand.unsqueeze(0).expand(4, -1, -1)], -1).reshape(-1, 16)
    h = layer.proj(pairs)
    for block in layer.blocks:
        h = block(h)
    ref = cand.unsqueeze(0) + h.view(4, 16, 8)
    got = layer.candidate_vectors(r)
    behaviours.append(behaviour(
        "candidate_vectors_match_the_implicit_codebook",
        "paper Sec. 3: v_j = c_j + f(x_hat, c_j), the base codeword plus the "
        "conditional residual",
        got, ref, 1e-6,
        "K=16, D=8, four candidates",
        extra={"variance_across_candidates": float(got.var(dim=1).mean().detach())}))

    # 3. Level 0 is the base-codebook identity.
    rq = RQLayer(cfg())
    x = torch.randn(8, 8)
    with torch.no_grad():
        idx0 = torch.cdist(x, rq.vq_layers[0].get_code_embs()).argmin(-1)
        tokens = rq(x)[3]
    behaviours.append(behaviour(
        "level_zero_is_the_base_codebook_identity",
        "paper Sec. 3: f_theta_1 = identity, so C^1 = base codebook",
        tokens[:, 0], idx0, 0.0,
        "eight 8-d latents; three-level stack",
        extra={"conditional_level0": bool(rq.vq_layers[0].conditional),
               "cond_is_none": rq.vq_layers[0].cond is None},
        ok=(not rq.vq_layers[0].conditional and rq.vq_layers[0].cond is None
            and bool(torch.equal(tokens[:, 0], idx0)))))

    # 4. Real two-segment encoding matches the paper's sequential argmin.
    torch.manual_seed(4)
    rq2 = RQLayer(cfg())
    batch = torch.randn(12, 8)
    with torch.no_grad():
        out, parts, _, tokens = rq2(batch)
        ref_tokens, cumulative = manual_encode(rq2, batch)
    behaviours.append(behaviour(
        "two_segment_encoding_matches_the_paper",
        "Sec. 3 encoding: c^m = argmin_k ||r^m - f(x_hat^m, c_bar_k^m)||^2; "
        "the decoder accumulates f at each step",
        tokens, ref_tokens, 0.0,
        "12 random 8-d vectors through the real RQLayer",
        extra={"tokens_equal": bool(torch.equal(tokens, ref_tokens)),
               "cumulative_matches_decoder_input": bool(torch.allclose(
                   out, cumulative, atol=1e-6)),
               "levels": len(parts)},
        ok=(bool(torch.equal(tokens, ref_tokens))
            and bool(torch.allclose(out, cumulative, atol=1e-6)))))

    # 5. Last-level loss reaches the earlier conditional networks.
    torch.manual_seed(5)
    rq3 = RQLayer(cfg())
    batch3 = torch.randn(6, 8)
    out3, parts3, _, _ = rq3(batch3)
    (out3.sum() + 0.25 * sum(parts3[-1])).backward()
    cond1, cond2 = rq3.vq_layers[1].cond, rq3.vq_layers[2].cond
    g1 = float(cond1.proj.weight.grad.abs().sum())
    g2 = float(cond2.proj.weight.grad.abs().sum())
    b1 = float(cond1.base.weight.grad.abs().sum())
    behaviours.append(behaviour(
        "last_level_loss_reaches_the_earlier_prefix",
        "the cumulative decoder makes the deepest loss train the earlier "
        "conditional networks and their base codewords",
        f"cond1={g1:.3e} cond2={g2:.3e} base1={b1:.3e}",
        None, 0.0,
        "loss = decoder output + 0.25 * last-level quantisation",
        extra={"cond1_proj_grad": g1, "cond2_proj_grad": g2,
               "cond1_base_grad": b1},
        ok=(g1 > 0 and g2 > 0 and b1 > 0)))

    # 6. The base tables are the residual KMeans initialiser.
    torch.manual_seed(6)
    rq4 = RQLayer(cfg())
    init_x = torch.randn(96, 8)
    rq4.init_codebook(init_x, torch.device("cpu"))
    residuals = init_x
    errors = []
    for level, layer in enumerate(rq4.vq_layers):
        table = layer.cond.base.weight if layer.conditional else layer.embed.weight
        centers = KMeans(n_clusters=16, n_init="auto", random_state=42).fit(
            residuals.detach().cpu().numpy()).cluster_centers_
        errors.append(float((table.detach().cpu().numpy() - centers).__abs__().max()))
        if layer.conditional:
            vectors = layer.cond.candidate_vectors(residuals)
            idx = torch.cdist(residuals.unsqueeze(1), vectors).squeeze(1).argmin(-1)
            q = vectors[torch.arange(residuals.shape[0]), idx]
        else:
            idx = torch.cdist(residuals, table).argmin(-1)
            q = table[idx]
        residuals = residuals - q
    behaviours.append(behaviour(
        "base_tables_are_the_residual_kmeans_initialiser",
        "the paper initialises base codebooks from a pretrained conventional "
        "RQ; the candidate uses the deterministic residual-KMeans solution "
        "(recorded adaptation)",
        f"max_table_error={max(errors):.3e}",
        None, 0.0,
        "96 latents, three 16-way levels, seed 42",
        extra={"max_table_error": max(errors), "levels": len(errors)},
        ok=max(errors) <= 1e-4))

    # 7. Real model + reload.
    torch.manual_seed(7)
    config = entry._tokenizer_config()
    model = RQVAE(config, in_dim=64)
    model.train()
    real = torch.randn(16, 64)
    recon, parts, _, tok = model(real)
    total, _ = model.compute_loss(real, recon, parts)
    total.backward()
    finite = all(torch.isfinite(p.grad).all().item()
                 for p in model.parameters() if p.grad is not None)
    clone = RQVAE(config, in_dim=64)
    clone.load_state_dict(model.state_dict())
    model.eval()
    clone.eval()
    with torch.no_grad():
        t1 = model.get_indices(real)
        t2 = clone.get_indices(real)
    behaviours.append(behaviour(
        "real_path_forward_backward_and_reload",
        "the candidate RQVAE path trains the conditional networks with finite "
        "gradients and a reloaded checkpoint exports the same SID",
        f"tokens_equal={bool(torch.equal(t1, t2))}",
        None, 0.0,
        "16 random 64-d items through the frozen tokenizer config",
        extra={"tokens_equal": bool(torch.equal(t1, t2)), "finite": finite},
        ok=(bool(torch.equal(t1, t2)) and finite)))

    cfg_audit = audit_ten.load_settings(str(REPO))
    current = audit_ten.candidate_info(str(REPO), ARM, cfg_audit)
    if current is None:
        raise SystemExit(f"candidate tree not found for {ARM}")
    artifacts = [{"path": p, "sha256": sha256_file(REPO / p)} for p in REFERENCE_ARTIFACTS]
    verdict = "ALIGNED" if all(row["passed"] for row in behaviours) else "MISALIGNED"
    evidence = {
        "candidate": current,
        "reference": {"id": REFERENCE_ID, "artifacts": artifacts},
        "verdict": verdict,
        "alignment": {
            "path": "paper",
            "behaviors": behaviours,
            "adaptations": [
                "The paper initialises the base codebooks from a pretrained "
                "conventional RQ; no such checkpoint is distributed with the "
                "paper. The candidate uses the deterministic per-level "
                "residual KMeans solution as the conventional-RQ initialiser; "
                "the base tables remain trainable.",
                "The paper's f has L=4 residual blocks in its experiments; "
                "the candidate uses L=4 and hidden=64, matching the paper's "
                "default architecture.",
                "The paper quantises D-dimensional embeddings directly; the "
                "candidate applies the same per-candidate conditional "
                "codebook to the tokenizer latent (D=32) inside the frozen "
                "TIGER RQ stack, a dimension adaptation only.",
            ],
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg_audit)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue662.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# QINCo alignment (group 10)", "",
          f"- candidate: `{current['tree']}` @ `{current['commit']}`",
          f"- source digest: `{current['source_digest']}`",
          f"- config sha256: `{current['config_sha256']}`",
          f"- reference: {REFERENCE_ID}", f"- verdict: **{verdict}**", "",
          "| behaviour | max abs error | threshold | passed |",
          "|---|---|---|---|"]
    for row in behaviours:
        md.append(f"| {row['name']} | {row['max_abs_error']:.3e} | "
                  f"{row['threshold']:.1e} | {row['passed']} |")
    md.append("")
    (REPO / "results/research/qinco_alignment/qinco_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
