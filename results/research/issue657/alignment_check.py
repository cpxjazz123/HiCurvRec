"""CoST (group 2) alignment evidence.

Paper: arXiv:2404.14774v2.  No author repository is registered in
reprodce_data/SOURCES.md, so this is path B (paper formulas, independent
reference implementations):

* Eq. (2)  L_mse = ||x - x_hat||^2 (per item, mean over the batch).
* Eq. (3)  L_rq  = sum_l ||sg(r_{l-1}) - e_l||^2 + beta ||r_{l-1} - sg(e_l)||^2.
* Eq. (4)  L_cl  = -log softmax(<x, x_hat>/tau) with cosine similarity, tau=0.1,
  positive = the same item's decoder output, negatives = the other decoder
  outputs in the contrast group.
* Sec. 4 rows: L_re = L_mse + L_rq, L_co = alpha L_cl + L_rq (alpha=0.1); the
  candidate trains the paper's reported L_re + L_co variant, i.e.
  L_mse + 2 L_rq + 0.1 L_cl.
* Sec. 4.1: every item gets a unique three-code tuple from one shared 64-entry
  codebook across the three residual levels.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_cost3_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ARTIFACTS = ("reprodce_data/md/02_CoST.md",)
REFERENCE_ID = "arXiv:2404.14774v2"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

import losses as loss_registry  # noqa: E402
from losses.cost import cost_reconstruction_loss  # noqa: E402
from losses.quantization import quantization_total  # noqa: E402
from model.layers import VQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402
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
        error = float((candidate.float() - expected.float()).abs().max())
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
        "artifact": "results/research/issue657/cost_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def main() -> int:
    behaviours = []
    config = entry._tokenizer_config()
    beta = float(config.beta)

    # 1. Eq. (4): cosine-similarity contrast over the mutually exclusive groups.
    torch.manual_seed(2)
    x = torch.randn(300, 16)
    x_hat = torch.randn(300, 16)
    got = cost_reconstruction_loss(x, x_hat, temperature=0.1)
    a, b = F.normalize(x, dim=-1), F.normalize(x_hat, dim=-1)
    parts, weights = [], []
    for start in range(0, 300, 256):
        ca, cb = a[start:start + 256], b[start:start + 256]
        parts.append(F.cross_entropy((ca @ cb.t()) / 0.1,
                                     torch.arange(ca.shape[0]), reduction="sum"))
        weights.append(float(ca.shape[0]))
    ref = torch.stack(parts).sum() / torch.tensor(weights).sum()
    behaviours.append(behaviour(
        "contrastive_loss_matches_paper_eq4",
        "Eq. (4): cosine similarity, tau=0.1, positive at the diagonal, "
        "negatives the other reconstructions of the same <=256 item group",
        got, ref, 1e-6,
        "300 random 16-d inputs and decoder outputs; group 256 then 44",
        extra={"group_sizes": [256, 44], "value": float(got)}))

    # 2. Eq. (3): codebook plus beta-weighted commitment, summed over levels.
    torch.manual_seed(3)
    layer = VQLayer(8, 4, beta=beta)
    with torch.no_grad():
        layer.embed.weight.copy_(torch.randn(8, 4))
    latent = torch.randn(5, 4)
    quant, parts, _, _ = layer(latent)
    got = quantization_total([parts], beta)
    per_item_c = (latent - quant.detach()).pow(2).sum(-1)
    per_item_q = (quant - latent.detach()).pow(2).sum(-1)
    ref = per_item_q.mean() + beta * per_item_c.mean()
    behaviours.append(behaviour(
        "quantization_loss_matches_paper_eq3",
        "Eq. (3): sum over levels of ||sg(r)-e||^2 + beta ||r-sg(e)||^2, "
        "per-item squared norm then mean over the batch",
        got, ref, 1e-6,
        f"one level, 5 latents, beta={beta}",
        extra={"value": float(got.detach()), "beta": beta}))

    # 3. Eq. (4)'s alpha and the paper's L_re + L_co composition.
    torch.manual_seed(4)
    model = RQVAE(config, in_dim=64)
    model.eval()
    batch = torch.randn(32, 64)
    reconstructed, quant_parts, _, tokens = model(batch)
    criterion = loss_registry.build_loss(config)
    total, components = criterion(reconstructed, batch, quant_parts)
    recon_ref = (reconstructed - batch).pow(2).sum(-1).mean()
    quant_ref = sum(
        codebook + beta * commitment for commitment, codebook in quant_parts
    )
    cost_ref = loss_registry.COST_WEIGHT * cost_reconstruction_loss(batch, reconstructed)
    total_ref = recon_ref + 2.0 * quant_ref + cost_ref
    behaviours.append(behaviour(
        "composite_objective_is_the_paper_variant",
        "Sec. 4 rows: L_re + L_co = L_mse + 2 L_rq + alpha L_cl "
        "(alpha=0.1); L_co alone is alpha L_cl + L_rq",
        total, total_ref, 1e-5,
        "32-item forward through the real 64-d tokenizer config",
        extra={"alpha": loss_registry.COST_WEIGHT,
               "quantization_coefficient": loss_registry.OBJECTIVE_QUANTIZATION_COEFFICIENT,
               "components": {k: float(v) for k, v in components.items()},
               "total": float(total), "l_co_subexpression": float(cost_ref + quant_ref)}))

    # 4. Sec. 4.1: one shared table across the three levels, unique triples.
    torch.manual_seed(5)
    shared_model = RQVAE(config, in_dim=64)
    tables = [layer.embed.weight for layer in shared_model.rq.vq_layers]
    shared = all(t is tables[0] for t in tables)
    hits = [p for p in shared_model.parameters() if p is tables[0]]
    emb = torch.randn(256, 64)
    with torch.no_grad():
        codes = shared_model.get_indices(
            emb, item_ids=torch.arange(256), dedupe_full=True)
    unique = len({tuple(int(v) for v in row) for row in codes.tolist()})
    behaviours.append(behaviour(
        "shared_codebook_and_unique_triples",
        "Sec. 4.1: one shared 64-entry table across the three levels; "
        "each item gets a unique 3-tuple semantic token",
        f"shared={shared} unique={unique}/256 table_uses={len(hits)}",
        None, 0.0,
        "256 random 64-d items, full unique-triple search on the real path",
        extra={"shared_parameter": shared, "parameter_occurrences": len(hits),
               "unique_triples": unique, "items": 256,
               "max_code": int(codes.max())},
        ok=(shared and len(hits) == 1 and unique == 256
            and int(codes.max()) < int(config.codebook_size[0]))))

    # 5. Real path: forward/backward through the tokenizer with finite gradients.
    torch.manual_seed(6)
    real_model = RQVAE(config, in_dim=768)
    real_model.eval()
    real_batch = torch.randn(64, 768)
    recon, parts, unused, tok = real_model(real_batch,
                                           item_ids=torch.arange(64))
    total, components = loss_registry.build_loss(config)(recon, real_batch, parts)
    total.backward()
    enc_grad = sum(float(p.grad.abs().sum()) for p in real_model.encoder.parameters()
                   if p.grad is not None)
    dec_grad = sum(float(p.grad.abs().sum()) for p in real_model.decoder.parameters()
                   if p.grad is not None)
    code_grad = float(real_model.rq.vq_layers[0].embed.weight.grad.abs().sum())
    finite = all(torch.isfinite(p.grad).all().item()
                 for p in real_model.parameters() if p.grad is not None)
    behaviours.append(behaviour(
        "real_path_forward_backward_finite",
        "the 768-d RQVAE forward with item ids, the registered composite "
        "loss, and backward; encoder, decoder and the shared table all move",
        f"enc={enc_grad:.3e} dec={dec_grad:.3e} code={code_grad:.3e} "
        f"loss={float(total):.6f}",
        None, 0.0,
        "64 random 768-d items, eval mode, shared 64-entry table",
        extra={"encoder_grad": enc_grad, "decoder_grad": dec_grad,
               "codebook_grad": code_grad, "finite": finite,
               "unused_codes": int(unused),
               "tokens_shape": list(tok.shape)},
        ok=(enc_grad > 0 and dec_grad > 0 and code_grad > 0 and finite)))

    cfg = audit_ten.load_settings(str(REPO))
    current = audit_ten.candidate_info(str(REPO), ARM, cfg)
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
                "The paper trains the codebook with batch size 256. The frozen "
                "global batch is 4096, so the candidate partitions it into "
                "mutually exclusive groups of 256 and averages the per-anchor "
                "cross-entropies; each anchor keeps exactly one vote.",
                "The paper reports three training objectives (L_re, L_co, and "
                "L_re + L_co). The candidate trains the reported combined "
                "variant L_re + L_co = L_mse + 2 L_rq + 0.1 L_cl; L_co alone "
                "is still computed as 0.1 L_cl + L_rq inside that sum.",
                "The unique 3-tuple selection is the paper's Sec. 4.1 claim; "
                "the candidate resolves duplicate greedy triples by stable item "
                "id over the shared table, with a full-search export path.",
            ],
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue657.json")
    out_path = out_dir / name
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    md = ["# CoST alignment (group 2)", "",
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
    (REPO / "results/research/issue657/cost_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
