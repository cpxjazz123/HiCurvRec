"""Issue #687 alignment evidence for QuaSID: Eq. (5b) per-item squared-L2 reduction.

The two quantisation terms are per-item squared L2 norms, summed across residual
levels and averaged over the batch. The #686 Swing/collaborative behaviours and the
#657 dual-tower/CVPM/HaMR behaviours are re-run unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_quasid2_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ID = "arXiv:2603.00632v1"
REFERENCE_ARTIFACTS = ("reprodce_data/md/03_QuaSID.md",)
BASE_COMMIT = "a925b9b6d28a40ccb9e77ebf3d0e3ad85016e512"
ALLOWED_DIFFS = {f"stage2_RQ-VAE/reproduce/{ARM}/losses/codebook.py",
                 f"stage2_RQ-VAE/reproduce/{ARM}/losses/commitment.py",
                 f"stage2_RQ-VAE/reproduce/{ARM}/losses/quantization.py",
                 f"stage2_RQ-VAE/reproduce/{ARM}/tests/test_quantization_reduction.py"}

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))
import quasid  # noqa: E402
from losses import build_loss  # noqa: E402
from losses.codebook import codebook_loss  # noqa: E402
from losses.commitment import commitment_loss  # noqa: E402
from model.model import RQVAE  # noqa: E402
import audit_ten  # noqa: E402

spec = importlib.util.spec_from_file_location("audit_ten_mod", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def behaviour(name, detail, threshold, description, extra=None, ok=None):
    row = {"name": name, "input": description, "reference": "", "candidate": detail,
           "max_abs_error": float(extra.get("max_abs_error", 0.0)) if extra else 0.0,
           "threshold": threshold, "passed": bool(ok),
           "artifact": "results/research/issue687/REPORT.md"}
    if extra:
        row.update(extra)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return row


def model_cfg():
    return SimpleNamespace(hidden_sizes=(8, 8), codebook_num=3, codebook_dim=6,
                           codebook_size=(16, 16, 16), beta=0.25, dropout=0.0,
                           vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=-1.0, sk_iters=-1)


def main() -> int:
    behaviours = []
    torch.manual_seed(0)
    cfg = model_cfg()
    model = RQVAE(cfg, in_dim=12)
    batch = torch.randn(6, 12)
    reconstructed, parts, _, tokens = model(batch)
    criterion = build_loss({"beta": 0.25, "losses": ("reconstruction", "quantization")})
    _, components = criterion(reconstructed, batch, parts)
    latent = model.encoder(batch)
    residual = latent
    per_layer = []
    ref_values = torch.zeros(batch.shape[0])
    for level, layer in enumerate(model.rq.vq_layers):
        code = layer.embed_code(tokens[:, level])
        cb = (code - residual.detach()).pow(2).sum(-1)
        cm = (residual - code.detach()).pow(2).sum(-1)
        per_layer.append({"codebook": float(cb.mean()), "commitment": float(cm.mean())})
        ref_values = ref_values + cb + 0.25 * cm
        residual = residual - code
    ref = ref_values.mean()
    value_error = abs(float(components["quantization"].detach()) - float(ref))
    behaviours.append(behaviour(
        "eq5b_value_matches_the_per_item_layer_reference",
        f"candidate={float(components['quantization'].detach()):.9f} ref={float(ref):.9f}",
        1e-6, "real RQVAE forward + criterion on a seeded batch",
        extra={"max_abs_error": value_error, "per_layer": per_layer},
        ok=value_error <= 1e-6))

    old = 0.0
    residual = latent
    for level, layer in enumerate(model.rq.vq_layers):
        code = layer.embed_code(tokens[:, level])
        old = old + float(F.mse_loss(code, residual.detach())
                          + 0.25 * F.mse_loss(residual, code.detach()))
        residual = residual - code
    old = old / len(model.rq.vq_layers)
    ratio = float(components["quantization"].detach()) / old
    behaviours.append(behaviour(
        "eq5b_scale_is_layers_times_dimension_over_the_old_mse",
        f"new/old={ratio:.6f} expected={len(model.rq.vq_layers) * cfg.codebook_dim}",
        1e-5, "same values; old F.mse_loss averaged items and coordinates per level",
        extra={"ratio": ratio, "max_abs_error": abs(ratio - len(model.rq.vq_layers) * cfg.codebook_dim)},
        ok=abs(ratio - len(model.rq.vq_layers) * cfg.codebook_dim) < 1e-5))

    distinct = len({round(row["codebook"], 9) for row in per_layer})
    behaviours.append(behaviour(
        "levels_carry_different_errors",
        f"per_layer={per_layer}", 0.0,
        "the three residual levels have different codebook errors",
        extra={"distinct": distinct},
        ok=distinct > 1))

    candidate = RQVAE(cfg, in_dim=12)
    reference = copy.deepcopy(candidate)
    candle_latent = candidate.encoder(batch)
    _, candle_parts, _, candle_tokens = candidate(batch)
    _, candle_quant = build_loss({"beta": 0.25, "losses": ("quantization",)})(
        None, None, candle_parts) if False else (None, candle_parts)
    # Candidate graph: encoder -> per-level pairs, then Eq. (5b).
    candle_loss = None
    for commitment, codebook in candle_parts:
        term = codebook + 0.25 * commitment
        candle_loss = term if candle_loss is None else candle_loss + term
    candle_loss.mean().backward()
    # Independent reference graph from the same latent and hard codes.
    ref_latent = reference.encoder(batch)
    ref_residual = ref_latent
    ref_loss = None
    for level, layer in enumerate(reference.rq.vq_layers):
        code = layer.embed_code(candle_tokens[:, level])
        term = ((code - ref_residual.detach()).pow(2).sum(-1)
                + 0.25 * (ref_residual - code.detach()).pow(2).sum(-1))
        ref_loss = term if ref_loss is None else ref_loss + term
        ste = ref_residual + (code - ref_residual).detach()
        ref_residual = ref_residual - ste
    ref_loss.mean().backward()
    enc_err = max(float((p.grad - q.grad).abs().max())
                  for p, q in zip(candidate.encoder.parameters(),
                                  reference.encoder.parameters()))
    code_err = max(float((p.grad - q.grad).abs().max())
                   for p, q in zip((x for layer in candidate.rq.vq_layers for x in layer.parameters()),
                                   (x for layer in reference.rq.vq_layers for x in layer.parameters())))
    behaviours.append(behaviour(
        "direct_gradients_match_before_clipping",
        f"encoder_err={enc_err:.3e} codebook_err={code_err:.3e}", 1e-6,
        "real parts graph versus an independent recomputation of Eq. (5b)",
        extra={"max_abs_error": max(enc_err, code_err)},
        ok=max(enc_err, code_err) <= 1e-6))

    q0 = torch.randn(4, 6, requires_grad=True)
    r0 = torch.randn(4, 6, requires_grad=True)
    codebook_loss(r0, q0).mean().backward()
    codebook_stop = bool(r0.grad is None or float(r0.grad.abs().sum()) == 0.0)
    r1 = torch.randn(4, 6, requires_grad=True)
    q1 = torch.randn(4, 6, requires_grad=True)
    commitment_loss(r1, q1).mean().backward()
    commitment_stop = bool(q1.grad is None or float(q1.grad.abs().sum()) == 0.0)
    behaviours.append(behaviour(
        "stopped_sides_stay_zero",
        f"codebook_stops_latent={codebook_stop} commitment_stops_quantized={commitment_stop}",
        0.0, "direct side gradients of the two per-item squared-L2 terms",
        extra={"codebook_stop": codebook_stop, "commitment_stop": commitment_stop},
        ok=codebook_stop and commitment_stop))

    # #686 Swing source and #657 collaborative behaviours.
    def frame(rows):
        return pd.DataFrame(rows, columns=["user", "history", "seen_history", "target"])

    def row(user, items):
        values = [int(x) for x in items]
        return {"user": user, "history": values, "seen_history": values, "target": values[-1]}

    single = frame([row(1, [10, 11, 12, 13])])
    two = frame([row(1, [10, 11, 12]), row(2, [10, 11])])
    expected = (1.0 / math.sqrt(3.0)) * (1.0 / math.sqrt(2.0)) / (1.0 + 2)
    got_two = quasid.swing_scores(two)
    score_err = abs(got_two[0][0] - expected) if got_two else float("inf")
    behaviours.append(behaviour(
        "swing_source_and_score_unchanged",
        f"single={quasid.swing_scores(single)} two={got_two}", 1e-12,
        "#686 user-based Eq. (2); one user has no pair; two users give 1/(3√6)",
        extra={"max_abs_error": score_err},
        ok=(quasid.swing_scores(single) == [] and score_err <= 1e-12)))

    torch.manual_seed(0)
    zz = torch.randn(4, 8)
    trigger = torch.tensor([0, 2, 1, 3])
    target = torch.tensor([1, 3, 0, 2])
    trigger_ids = torch.tensor([10, 10, 20, 30])
    got_loss = quasid.dual_tower_loss(zz, trigger, target, trigger_ids)
    e = F.normalize(zz, dim=-1)
    sim = e[trigger] @ e[target].t() / quasid.TEMPERATURE
    same = trigger_ids[:, None].eq(trigger_ids[None, :]) & ~torch.eye(4, dtype=torch.bool)
    ref_loss = F.cross_entropy(sim.masked_fill(same, float("-inf")), torch.arange(4))
    err = abs(float(got_loss) - float(ref_loss))
    zc = torch.randn(8, 16, requires_grad=True)
    quasid.dual_tower_loss(zc, torch.arange(0, 8, 2), torch.arange(1, 8, 2)).backward()
    both = bool(zc.grad[0::2].abs().sum() > 0 and zc.grad[1::2].abs().sum() > 0)
    behaviours.append(behaviour(
        "dual_tower_mask_and_both_side_gradients_unchanged",
        f"loss_err={err:.3e} both_sides={both}", 1e-6,
        "#657 same-trigger false-negative mask and direct both-side gradient",
        extra={"max_abs_error": err},
        ok=(err <= 1e-6 and both)))

    items = torch.tensor([7, 9, 7, 11])
    pairs = torch.tensor([[0, 1]])
    mask = quasid.cvpm_mask(items, pairs)
    mask_ok = bool(mask[0, 2] == 0 and mask[2, 0] == 0 and mask[0, 1] == 0
                   and mask[1, 0] == 0 and mask[0, 3] == 1)
    zr = torch.tensor([[1.0, 0.0], [0.99, 0.01]], requires_grad=True)
    hamr = quasid.hamr_loss(zr, torch.tensor([[1, 1, 1], [1, 1, 1]]),
                            torch.tensor([1, 2]), torch.empty((0, 2), dtype=torch.long))
    hamr.backward()
    behaviours.append(behaviour(
        "cvpm_and_hamr_full_collision_unchanged",
        f"mask_ok={mask_ok} hamr={float(hamr):.6f}", 0.0,
        "#657 CVPM same-item/positive mask and full-collision hinge",
        extra={"mask_ok": mask_ok, "hamr": float(hamr)},
        ok=(mask_ok and float(hamr) > 0 and zr.grad is not None
            and float(zr.grad.abs().sum()) > 0)))

    diff = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", BASE_COMMIT, "--",
         str(TREE.relative_to(REPO))], text=True).splitlines()
    changed = set(diff)
    behaviours.append(behaviour(
        "only_the_quantisation_reduction_files_changed",
        f"changed={sorted(changed)}", 0.0,
        f"base {BASE_COMMIT[:12]} versus current tree",
        extra={"changed": sorted(changed)},
        ok=changed <= ALLOWED_DIFFS))

    cfg_a = audit_ten.load_settings(str(REPO))
    current = audit_ten.candidate_info(str(REPO), ARM, cfg_a)
    artifacts = [{"path": p, "sha256": sha(REPO / p)} for p in REFERENCE_ARTIFACTS]
    verdict = "ALIGNED" if all(row["passed"] for row in behaviours) else "MISALIGNED"
    before = {}
    for rel in ("losses/codebook.py", "losses/commitment.py", "losses/quantization.py",
                "train_rqvae.py", "model/layers.py"):
        blob = subprocess.check_output(
            ["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:"
             f"stage2_RQ-VAE/reproduce/{ARM}/{rel}"])
        before[rel] = hashlib.sha256(blob).hexdigest()
    after = {rel: sha(TREE / rel) for rel in before}
    evidence = {
        "candidate": current,
        "reference": {"id": REFERENCE_ID, "artifacts": artifacts,
                      "equations": "QuaSID Eq. (5b); Swing arXiv:2010.05525 Eq. (2)"},
        "verdict": verdict,
        "alignment": {
            "path": "code",
            "behaviors": behaviours,
            "adaptations": [
                "Eq. (5b) sums the squared L2 norm per item over all latent "
                "coordinates and residual levels, then averages the batch. The "
                "candidate now returns per-item squared L2 from the codebook and "
                "commitment terms, sums the levels and averages the items. "
                "beta=0.25 and both stop-gradient sides are unchanged.",
                "No compensating coefficient is introduced: the old F.mse_loss "
                "reduction differed by exactly L*D, which is measured rather than "
                "tuned away.",
                "Swing pair construction, the dual tower, CVPM and HaMR are the "
                "#686/#657 implementations, unchanged by this repair.",
            ],
        },
        "repair": {
            "issue": 687, "before_commit": BASE_COMMIT,
            "before_source_sha256": before, "after_source_sha256": after,
            "config_changed": False, "full_stage2_or_stage3_run": False,
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg_a)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue687.json")
    out = out_dir / name
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    md = ["# QuaSID Eq. (5b) reduction (issue #687)", "",
          f"- candidate: `{current['commit']}` config `{current['config_sha256']}`",
          f"- reference: {REFERENCE_ID}", f"- verdict: **{verdict}**", "",
          "| behaviour | passed |", "|---|---|"]
    md += [f"| {row['name']} | {row['passed']} |" for row in behaviours]
    (Path(__file__).resolve().parent / "eq5b_alignment.md").write_text("\n".join(md) + "\n")
    print(f"evidence: {out.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
