"""QuaSID (group 3) alignment evidence.

Paper: arXiv:2603.00632v1.  No author repository is registered, so this is
path B (paper equations, independent reference implementations):

* Collaborative dual-tower InfoNCE with masked denominator (false negatives
  from a repeated trigger item are removed for n != m).
* CVPM: M = M^i2i * M^item masks constructed positives and same-id pairs.
* HaMR: full (H=0) and partial (0 < H <= R) collision sets, cosine-distance
  hinge margins m_full >= m_partial, each normalised by its set size.
* L = L_rec + L_rq + L_HaMR + L_cl (Sec. 4 deployment objective).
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
ARM = "TIGER_2018_quasid2_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ARTIFACTS = ("reprodce_data/md/03_QuaSID.md",)
REFERENCE_ID = "arXiv:2603.00632v1"

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))

import losses as loss_registry  # noqa: E402
import quasid  # noqa: E402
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
        "artifact": "results/research/quasid_alignment/quasid_alignment.md",
    }
    if extra:
        row.update(extra)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_error={error:.3e} "
          f"threshold={threshold:.1e}")
    return row


def main() -> int:
    behaviours = []
    config = entry._tokenizer_config()

    # 1. L_cl: masked InfoNCE (same-trigger false negatives removed).
    torch.manual_seed(1)
    z = torch.randn(6, 8)
    trigger = torch.tensor([0, 2, 4, 1, 3, 5])
    target = torch.tensor([1, 3, 5, 0, 2, 4])
    trigger_ids = torch.tensor([10, 10, 20, 20, 30, 10])
    got = quasid.dual_tower_loss(z, trigger, target, trigger_ids)
    e = F.normalize(z, dim=-1)
    sim = e[trigger] @ e[target].t() / quasid.TEMPERATURE
    same = trigger_ids[:, None].eq(trigger_ids[None, :]) & ~torch.eye(
        6, dtype=torch.bool)
    ref = F.cross_entropy(sim.masked_fill(same, float("-inf")),
                          torch.arange(6))
    unmasked = F.cross_entropy(sim, torch.arange(6))
    behaviours.append(behaviour(
        "dual_tower_masks_same_trigger_false_negatives",
        "paper L_cl: denominator keeps n=m and drops n != m when "
        "id(e_t^n)=id(e_t^m)",
        got, ref, 1e-6,
        "six pairs grouped by trigger id {10,20,30}; masked vs unmasked CE",
        extra={"masked_pairs": int(same.sum()),
               "unmasked_value": float(unmasked),
               "masked_difference": abs(float(got) - float(unmasked))},
        ok=abs(float(got) - float(unmasked)) > 1e-4))

    # 2. Dual-tower gradients reach both sides (paper's trigger and target towers).
    zz = torch.randn(8, 16, requires_grad=True)
    cl = quasid.dual_tower_loss(zz, torch.arange(0, 8, 2), torch.arange(1, 8, 2))
    cl.backward()
    trigger_grad = float(zz.grad[0::2].abs().sum())
    target_grad = float(zz.grad[1::2].abs().sum())
    behaviours.append(behaviour(
        "dual_tower_gradients_reach_both_sides",
        "the InfoNCE cross-entropy backpropagates into trigger and target "
        "encoder outputs",
        f"trigger_grad={trigger_grad:.3e} target_grad={target_grad:.3e}",
        None, 0.0,
        "eight 16-d embeddings in four trigger/target pairs",
        extra={"trigger_grad": trigger_grad, "target_grad": target_grad},
        ok=(trigger_grad > 0 and target_grad > 0)))

    # 3. CVPM matrix equals M^i2i * M^item.
    items = torch.tensor([7, 9, 7, 11, 9])
    positives = torch.tensor([[0, 1], [3, 4]])
    got = quasid.cvpm_mask(items, positives)
    n = items.numel()
    item_mask = items[:, None].ne(items[None, :]).float()
    valid = torch.ones(n, n)
    for a, b in positives.tolist():
        valid[a, b] = 0.0
        valid[b, a] = 0.0
    ref = item_mask * valid
    behaviours.append(behaviour(
        "cvpm_mask_matches_paper_mask_product",
        "CVPM: M = M^i2i * M^item; same-id (including self) and the "
        "constructed positive pairs are removed both ways",
        got, ref, 1e-6,
        "five positions, two repeated items and two constructed positives",
        extra={"masked": int((ref == 0).sum()), "total": n * n}))

    # 4. HaMR value matches the paper's severity-weighted hinges.
    torch.manual_seed(2)
    zz = torch.randn(6, 8)
    sids = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 2, 4],
                         [9, 8, 7], [9, 8, 6], [5, 5, 5]])
    items = torch.tensor([1, 2, 3, 4, 5, 6])
    positives = torch.tensor([[0, 3]])
    got = quasid.hamr_loss(zz, sids, items, positives)
    e = F.normalize(zz, dim=-1)
    dist = 1.0 - e @ e.t()
    ham = (sids[:, None] != sids[None, :]).sum(-1).float()
    mask = quasid.cvpm_mask(items, positives)
    full = ((ham == 0) & (mask > 0)).float()
    partial = ((ham > 0) & (ham <= quasid.HAMMING_RADIUS) & (mask > 0)).float()
    ref = (quasid.LAMBDA_FULL * (full * F.relu(quasid.MARGIN_FULL - dist)).sum()
           / full.sum().clamp_min(1)
           + quasid.LAMBDA_PARTIAL
           * (partial * F.relu(quasid.MARGIN_PARTIAL - dist)).sum()
           / partial.sum().clamp_min(1))
    behaviours.append(behaviour(
        "hamr_loss_matches_paper_hinges",
        "paper HaMR: lambda_full/|Omega_full| * sum relu(m_full - d_c) + "
        "lambda_partial/|Omega_partial| * sum relu(m_partial - d_c), R=1",
        got, ref, 1e-6,
        "six SIDs with a full collision, two partial collisions and masked pairs",
        extra={"full_pairs": int(full.sum()), "partial_pairs": int(partial.sum()),
               "m_full": quasid.MARGIN_FULL, "m_partial": quasid.MARGIN_PARTIAL,
               "lambda_full": quasid.LAMBDA_FULL,
               "lambda_partial": quasid.LAMBDA_PARTIAL}))

    # 5. Full collisions are penalised at least as strongly as partial ones.
    close = torch.tensor([[1.0, 0.0], [1.0, 1e-4]])
    sids_full = torch.tensor([[1, 1, 1], [1, 1, 1]])
    sids_part = torch.tensor([[1, 1, 1], [1, 1, 2]])
    items = torch.tensor([1, 2])
    empty = torch.empty((0, 2), dtype=torch.long)
    full_only = quasid.hamr_loss(close, sids_full, items, empty)
    partial_only = quasid.hamr_loss(close, sids_part, items, empty)
    behaviours.append(behaviour(
        "hamr_full_collision_is_the_stronger_penalty",
        "m_full >= m_partial and lambda_full > 0 make a full collision at the "
        "same cosine distance cost at least the partial hinge",
        f"full={float(full_only):.6f} partial={float(partial_only):.6f}",
        None, 0.0,
        "two nearly identical embeddings, full vs one-token partial collision",
        extra={"full_value": float(full_only),
               "partial_value": float(partial_only)},
        ok=float(full_only) >= float(partial_only) > 0.0))

    # 6. Real path: the trainer's pair batch, combined objective and backward.
    torch.manual_seed(3)
    model = RQVAE(config, in_dim=768)
    model.eval()
    names = torch.randn(64, 768)
    # 32 pairs whose triggers repeat every 8 pairs, so the InfoNCE mask is active.
    pairs = torch.stack([torch.arange(32) % 8, 32 + torch.arange(32)], dim=1)
    flat = pairs.reshape(-1)
    zz = model.encoder(names[flat])
    trig = torch.arange(0, flat.numel(), 2)
    targ = torch.arange(1, flat.numel(), 2)
    cl = quasid.dual_tower_loss(zz, trig, targ, pairs[:, 0])
    with torch.no_grad():
        sids = model.rq(zz.detach())[3]
    hamr = quasid.hamr_loss(zz, sids, flat, torch.stack([trig, targ], dim=1))
    recon, parts, _, _ = model(names[flat])
    base, _ = loss_registry.build_loss(config)(recon, names[flat], parts)
    total = base + quasid.LAMBDA_CL * cl + hamr
    total.backward()
    finite = all(torch.isfinite(p.grad).all().item()
                 for p in model.parameters() if p.grad is not None)
    enc_grad = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()
                   if p.grad is not None)
    behaviours.append(behaviour(
        "real_pair_batch_loss_and_gradients",
        "L = L_rec + L_rq + L_HaMR + L_cl assembled as the trainer does; the "
        "32-pair batch carries repeated triggers for the masked InfoNCE",
        f"cl={float(cl.detach()):.6f} hamr={float(hamr):.6f} enc_grad={enc_grad:.3e}",
        None, 0.0,
        "full 768-d tokenizer config, 32 Swing-style pairs, eval selection",
        extra={"cl": float(cl), "hamr": float(hamr),
               "base_lrec_lrq": float(base), "combined": float(total),
               "encoder_grad": enc_grad,
               "finite": finite, "repeated_trigger_count": int(
                   (torch.bincount(pairs[:, 0]).max()).item())},
        ok=(float(cl) > 0 and float(hamr) > 0 and enc_grad > 0 and finite)))

    constants = {
        "paper_offline": {"R": 1, "m_full": 0.8, "m_partial": 0.5,
                          "lambda_cl_tuned_peak": 0.1,
                          "lambda_full_range": [0.05, 0.8],
                          "lambda_partial_range": [0.01, 0.8],
                          "lambda_full_best": 0.2, "lambda_partial_best": 0.1},
        "candidate": {"R": quasid.HAMMING_RADIUS,
                      "m_full": quasid.MARGIN_FULL,
                      "m_partial": quasid.MARGIN_PARTIAL,
                      "lambda_cl": quasid.LAMBDA_CL,
                      "lambda_full": quasid.LAMBDA_FULL,
                      "lambda_partial": quasid.LAMBDA_PARTIAL,
                      "temperature": quasid.TEMPERATURE},
        "note": "weights and margins are frozen experiment constants (no "
                "retuning under the one-run policy); only the structural "
                "mask in L_cl was changed by issue #657",
    }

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
            "constants": constants,
            "adaptations": [
                "The paper's mini-batch is 2B concatenated trigger/target "
                "instances. The candidate uses one pair batch per epoch "
                "(PAIR_BATCH=2048 pairs = 4096 instances), which preserves the "
                "2B structure and the positional CVPM masks.",
                "The paper states margins 0.8/0.5 and R=1 for its offline "
                "experiments; the frozen candidate preserves its recorded "
                "constants (0.5/0.3, R=1) and its swing-pair sampler. Weights "
                "and margins are not retuned under the one-run policy; the "
                "structural L_cl mask is the only issue #657 change.",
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

    md = ["# QuaSID alignment (group 3)", "",
          f"- candidate: `{current['tree']}` @ `{current['commit']}`",
          f"- source digest: `{current['source_digest']}`",
          f"- config sha256: `{current['config_sha256']}`",
          f"- reference: {REFERENCE_ID}", f"- verdict: **{verdict}**", "",
          "| behaviour | max abs error | threshold | passed |",
          "|---|---|---|---|"]
    for row in behaviours:
        md.append(f"| {row['name']} | {row['max_abs_error']:.3e} | "
                  f"{row['threshold']:.1e} | {row['passed']} |")
    md += ["", "## Constants", "",
           f"- paper offline: {constants['paper_offline']}",
           f"- candidate: {constants['candidate']}",
           f"- {constants['note']}", ""]
    (REPO / "results/research/quasid_alignment/quasid_alignment.md").write_text(
        "\n".join(md), encoding="utf-8")

    print(f"evidence: {out_path.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
