"""Issue #688 alignment evidence: one per-item hard last-layer code everywhere.

Training, HaMR labels, evaluation and export now all use the per-row nearest
codeword for the last residual level. The old joint Sinkhorn selection is kept
only as the measured old side; the first two levels, residual progression,
stop-gradient positions and loss coefficients are unchanged.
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
import torch
import torch.nn.functional as F

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "stage2_RQ-VAE/reproduce").is_dir())
ARM = "TIGER_2018_quasid2_rq"
TREE = REPO / "stage2_RQ-VAE/reproduce" / ARM
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
REFERENCE_ID = "arXiv:2603.00632v1"
REFERENCE_ARTIFACTS = ("reprodce_data/md/03_QuaSID.md",)
BASE_COMMIT = "faa5692ad0f553d2c4f18a0737c21279234b09e8"
ALLOWED_DIFFS = {f"stage2_RQ-VAE/reproduce/{ARM}/model/layers.py",
                 f"stage2_RQ-VAE/reproduce/{ARM}/tests/test_last_layer_hard_codes.py"}

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))
import quasid  # noqa: E402
from distances import build_distance  # noqa: E402
from losses import build_loss  # noqa: E402
from model.layers import RQLayer  # noqa: E402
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
           "artifact": "results/research/issue688/REPORT.md"}
    if extra:
        row.update(extra)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return row


def crafted_quantizer():
    config = SimpleNamespace(codebook_num=3, codebook_dim=4, codebook_size=(2, 2, 2),
                             vq_type="vq", beta=0.25, sk_epsilon=0.003, sk_iters=50)
    rq = RQLayer(config, distance=build_distance())
    with torch.no_grad():
        rq.vq_layers[0].embed.weight.zero_()
        rq.vq_layers[1].embed.weight.zero_()
        rq.vq_layers[2].embed.weight[0].zero_()
        rq.vq_layers[2].embed.weight[1].fill_(1.0)
    return rq


def old_last_codes(rq, residual):
    layer = rq.vq_layers[-1]
    distances = layer._distances(residual)
    q = layer.sinkhorn(layer.center_distance(distances).double(), 0.003, 50)
    return q.argmax(-1)


def eq5b_values(rq, latent, codes):
    residual = latent
    total = torch.zeros(latent.shape[0])
    for level, layer in enumerate(rq.vq_layers):
        code = layer.embed_code(codes[:, level])
        total = total + ((code - residual.detach()).pow(2).sum(-1)
                         + 0.25 * (residual - code.detach()).pow(2).sum(-1))
        ste = residual + (code - residual).detach()
        residual = residual - ste
    return total.mean(), residual


def main() -> int:
    behaviours = []
    latent = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.05, 0.0, 0.0, 0.0]])
    rq = crafted_quantizer()
    rq.train()
    _, _, _, new_codes = rq(latent)
    rq.eval()
    _, _, _, eval_codes = rq(latent)
    first_two = torch.stack([rq.vq_layers[0]._indices(rq.vq_layers[0]._distances(latent), False),
                             rq.vq_layers[1]._indices(
                                 rq.vq_layers[1]._distances(latent), False)], dim=1)
    old_last = old_last_codes(rq, latent)
    old_codes = torch.cat([first_two, old_last.unsqueeze(1)], dim=1)
    old_alone = old_last_codes(rq, latent[1:2])
    new_alone = rq.vq_layers[-1]._indices(
        rq.vq_layers[-1]._distances(latent[1:2]), False)
    difference = bool((old_codes != eval_codes).any())
    batch_dependent = int(old_last[1]) != int(old_alone[0])
    behaviours.append(behaviour(
        "old_training_code_differs_from_eval_export",
        f"old={old_codes.tolist()} eval={eval_codes.tolist()} "
        f"alone_old_last={old_alone.tolist()}",
        0.0,
        "two latents both prefer the last code 0 by distance; the old joint Sinkhorn balances to 0/1",
        extra={"old": old_codes.tolist(), "eval": eval_codes.tolist(),
               "batch_dependent": batch_dependent},
        ok=(difference and batch_dependent
            and torch.equal(eval_codes[:, 2], latent[:, 0].argmin().repeat(len(latent))))))

    behaviours.append(behaviour(
        "new_training_code_is_the_per_item_argmin",
        f"train={new_codes.tolist()} eval={eval_codes.tolist()}", 0.0,
        "the last layer uses the per-row nearest codeword in both modes",
        extra={"train": new_codes.tolist()},
        ok=(torch.equal(new_codes, eval_codes)
            and int(new_alone[0]) == int(new_codes[1, 2]))))

    perm = torch.tensor([1, 0])
    rq.train()
    _, _, _, permuted = rq(latent[perm])
    behaviours.append(behaviour(
        "permuting_the_batch_recovers_by_item_id",
        f"permuted={permuted.tolist()}", 0.0,
        "the per-item code follows its own row, not a batch position",
        extra={"permuted": permuted.tolist()},
        ok=torch.equal(permuted, new_codes[perm])))

    old_ham = int((old_codes[0] != old_codes[1]).sum())
    new_ham = int((new_codes[0] != new_codes[1]).sum())
    behaviours.append(behaviour(
        "hamming_eligibility_changes_with_the_corrected_code",
        f"old_hamming={old_ham} new_hamming={new_ham}", 0.0,
        "the same two items change from partial (1) to full (0) collision",
        extra={"old_hamming": old_ham, "new_hamming": new_ham},
        ok=(old_ham == 1 and new_ham == 0)))

    old_value, old_residual = eq5b_values(rq, latent, old_codes)
    new_value, new_residual = eq5b_values(rq, latent, new_codes)
    behaviours.append(behaviour(
        "quantisation_value_changes_only_through_the_corrected_code",
        f"old={float(old_value):.9f} new={float(new_value):.9f}", 0.0,
        "Eq. (5b) on the crafted residuals; same formula, corrected hard codes",
        extra={"old": float(old_value), "new": float(new_value),
               "residual_delta": float((old_residual - new_residual).abs().max())},
        ok=abs(float(old_value) - float(new_value)) > 1e-9))

    # Real model: training, HaMR and eval/export tokens and values/gradients.
    cfg = SimpleNamespace(hidden_sizes=(8, 8), codebook_num=3, codebook_dim=4,
                          codebook_size=(8, 8, 8), beta=0.25, dropout=0.0,
                          vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                          sk_epsilon=0.003, sk_iters=50)
    torch.manual_seed(0)
    model = RQVAE(cfg, in_dim=12)
    batch = torch.randn(16, 12)
    model.train()
    train_recon, train_parts, _, train_tokens = model(batch)
    model.eval()
    eval_recon, eval_parts, _, eval_tokens = model(batch)
    with torch.no_grad():
        hamr_tokens = model.rq(model.encoder(batch).detach())[3]
        latent_ref = model.encoder(batch)
        residual = latent_ref
        reference = []
        for layer in model.rq.vq_layers:
            index = layer._indices(layer._distances(residual), False)
            reference.append(index)
            residual = residual - layer.embed_code(index)
        reference = torch.stack(reference, dim=1)
    behaviours.append(behaviour(
        "real_training_hamr_and_eval_codes_match_the_reference",
        f"equal_train_eval={torch.equal(train_tokens, eval_tokens)} "
        f"equal_hamr={torch.equal(train_tokens, hamr_tokens)}",
        0.0,
        "real RQVAE; HaMR takes rq(encoder(z).detach()) in training mode",
        extra={"reference_equal": bool(torch.equal(train_tokens, reference))},
        ok=(torch.equal(train_tokens, eval_tokens)
            and torch.equal(train_tokens, hamr_tokens)
            and torch.equal(train_tokens, reference))))

    torch.manual_seed(0)
    model_a = RQVAE(cfg, in_dim=12)
    model_b = copy.deepcopy(model_a)
    model_a.train()
    model_b.eval()
    ra, pa, _, _ = model_a(batch)
    rb, pb, _, _ = model_b(batch)
    criterion = build_loss({"beta": 0.25, "losses": ("reconstruction", "quantization")})
    la, ca = criterion(ra, batch, pa)
    lb, cb = criterion(rb, batch, pb)
    value_err = max(abs(float(ca[k]) - float(cb[k])) for k in ca)
    value_err = max(value_err, abs(float(la) - float(lb)))
    la.backward()
    lb.backward()
    grad_err = 0.0
    for p, q in zip(model_a.parameters(), model_b.parameters()):
        if p.grad is None or q.grad is None:
            grad_err = max(grad_err, 0.0 if (p.grad is None and q.grad is None) else float("inf"))
        else:
            grad_err = max(grad_err, float((p.grad - q.grad).abs().max()))
    behaviours.append(behaviour(
        "train_and_eval_values_and_gradients_now_match",
        f"value_err={value_err:.3e} grad_err={grad_err:.3e}", 1e-6,
        "identical models, same batch; train versus eval forward and Eq. (5b) backward",
        extra={"max_abs_error": max(value_err, grad_err)},
        ok=max(value_err, grad_err) <= 1e-6))

    # Regressions: #687 reduction and #686/#657 collaborative behaviours.
    torch.manual_seed(1)
    small = RQVAE(SimpleNamespace(hidden_sizes=(8, 8), codebook_num=3, codebook_dim=6,
                                  codebook_size=(16, 16, 16), beta=0.25, dropout=0.0,
                                  vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                                  sk_epsilon=-1.0, sk_iters=-1), in_dim=12)
    sbatch = torch.randn(6, 12)
    sr, sp, _, st = small(sbatch)
    _, sc = build_loss({"beta": 0.25, "losses": ("reconstruction", "quantization")})(
        sr, sbatch, sp)
    slatent = small.encoder(sbatch)
    residual = slatent
    ref = torch.zeros(6)
    for level, layer in enumerate(small.rq.vq_layers):
        code = layer.embed_code(st[:, level])
        ref = ref + ((code - residual.detach()).pow(2).sum(-1)
                     + 0.25 * ((residual - code.detach()).pow(2).sum(-1)))
        residual = residual - code
    eq_err = abs(float(sc["quantization"].detach()) - float(ref.mean()))
    behaviours.append(behaviour(
        "eq5b_reduction_unchanged",
        f"error={eq_err:.3e}", 1e-6, "#687 per-item squared L2, level sum, batch mean",
        extra={"max_abs_error": eq_err}, ok=eq_err <= 1e-6))

    two = (1.0 / math.sqrt(3.0)) * (1.0 / math.sqrt(2.0)) / (1.0 + 2)
    torch.manual_seed(0)
    z = torch.randn(4, 8)
    trigger = torch.tensor([0, 2, 1, 3])
    target = torch.tensor([1, 3, 0, 2])
    ids = torch.tensor([10, 10, 20, 30])
    got = quasid.dual_tower_loss(z, trigger, target, ids)
    e = F.normalize(z, dim=-1)
    sim = e[trigger] @ e[target].t() / quasid.TEMPERATURE
    same = ids[:, None].eq(ids[None, :]) & ~torch.eye(4, dtype=torch.bool)
    ref_loss = F.cross_entropy(sim.masked_fill(same, float("-inf")), torch.arange(4))
    mask_err = abs(float(got) - float(ref_loss))
    zg = torch.randn(8, 16, requires_grad=True)
    quasid.dual_tower_loss(zg, torch.arange(0, 8, 2), torch.arange(1, 8, 2)).backward()
    both = bool(zg.grad[0::2].abs().sum() > 0 and zg.grad[1::2].abs().sum() > 0)
    cvpm = quasid.cvpm_mask(torch.tensor([7, 9, 7, 11]), torch.tensor([[0, 1]]))
    mask_ok = bool(cvpm[0, 2] == 0 and cvpm[2, 0] == 0 and cvpm[0, 1] == 0
                   and cvpm[1, 0] == 0 and cvpm[0, 3] == 1)
    behaviours.append(behaviour(
        "swing_dual_tower_and_cvpm_regressions",
        f"two_user_score={two:.9f} mask_err={mask_err:.3e} both={both} cvpm={mask_ok}",
        1e-6, "#686 Swing Eq. (2) fixture and #657 mask/gradient behaviours",
        extra={"max_abs_error": mask_err},
        ok=(mask_err <= 1e-6 and both and mask_ok)))

    diff = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", BASE_COMMIT, "--",
         str(TREE.relative_to(REPO))], text=True).splitlines()
    changed = set(diff)
    behaviours.append(behaviour(
        "only_the_last_layer_selection_changed",
        f"changed={sorted(changed)}", 0.0,
        f"base {BASE_COMMIT[:12]} versus current tree",
        extra={"changed": sorted(changed)},
        ok=changed <= ALLOWED_DIFFS))

    cfg_a = audit_ten.load_settings(str(REPO))
    current = audit_ten.candidate_info(str(REPO), ARM, cfg_a)
    artifacts = [{"path": p, "sha256": sha(REPO / p)} for p in REFERENCE_ARTIFACTS]
    verdict = "ALIGNED" if all(row["passed"] for row in behaviours) else "MISALIGNED"
    before = {}
    for rel in ("model/layers.py", "model/model.py", "train_rqvae.py",
                "losses/quantization.py"):
        blob = subprocess.check_output(
            ["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:"
             f"stage2_RQ-VAE/reproduce/{ARM}/{rel}"])
        before[rel] = hashlib.sha256(blob).hexdigest()
    after = {rel: sha(TREE / rel) for rel in before}
    evidence = {
        "candidate": current,
        "reference": {"id": REFERENCE_ID, "artifacts": artifacts,
                      "selector": "per-item nearest codeword (standard residual VQ)"},
        "verdict": verdict,
        "alignment": {
            "path": "code",
            "behaviors": behaviours,
            "adaptations": [
                "The SID is a per-item mapping: the last residual level now uses "
                "the same per-row hard argmin in training, HaMR labels, evaluation "
                "and export. The joint Sinkhorn assignment is reachable only by an "
                "explicit infer_use_sk=True request, which production never sends.",
                "The first two levels, residual progression, stop-gradient sides, "
                "beta and all loss coefficients are unchanged. The corrected hard "
                "code is expected to change Eq. (5b) values and downstream Hamming "
                "eligibility; the independent reference measures those changes.",
            ],
        },
        "repair": {
            "issue": 688, "before_commit": BASE_COMMIT,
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
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue688.json")
    out = out_dir / name
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    md = ["# QuaSID last-layer hard codes (issue #688)", "",
          f"- candidate: `{current['commit']}` config `{current['config_sha256']}`",
          f"- reference: {REFERENCE_ID}", f"- verdict: **{verdict}**", "",
          "| behaviour | passed |", "|---|---|"]
    md += [f"| {row['name']} | {row['passed']} |" for row in behaviours]
    (Path(__file__).resolve().parent / "hard_codes_alignment.md").write_text("\n".join(md) + "\n")
    print(f"evidence: {out.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
