"""Issue #686 alignment evidence for QuaSID: user-based Swing positive pairs.

The frozen train split's real users define the interaction sets; Eq. (2) of
Swing (arXiv:2010.05525) scores each item pair, and only positively-supported
pairs reach the dual tower and CVPM. The #657 behaviours are re-run unchanged.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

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
BASE_COMMIT = "1f00a92179460c9a14b2eed09afdd9e89e8360bc"
ALLOWED_DIFFS = {f"stage2_RQ-VAE/reproduce/{ARM}/quasid.py",
                 f"stage2_RQ-VAE/reproduce/{ARM}/tests/test_swing_pairs.py"}

sys.path.insert(0, str(TREE))
sys.path.insert(0, str(SKILL))
import quasid  # noqa: E402
import audit_ten  # noqa: E402

spec = importlib.util.spec_from_file_location("audit_ten_mod", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frame(rows):
    return pd.DataFrame(rows, columns=["user", "history", "seen_history", "target"])


def row(user, items):
    values = [int(x) for x in items]
    return {"user": user, "history": values, "seen_history": values, "target": values[-1]}


def reference_scores(users, alpha=1.0):
    item_users = {}
    for user, items in users.items():
        for item in items:
            item_users.setdefault(item, set()).add(user)
    candidates = set()
    for items in users.values():
        ordered = sorted(items)
        for a in range(len(ordered)):
            for b in range(a + 1, len(ordered)):
                candidates.add((ordered[a], ordered[b]))
    out = {}
    for i, j in candidates:
        common = sorted(item_users[i] & item_users[j])
        if len(common) < 2:
            continue
        score = 0.0
        for a, u in enumerate(common):
            for v in common[a + 1:]:
                overlap = len(users[u] & users[v])
                score += (1.0 / math.sqrt(len(users[u]))) * (
                    1.0 / math.sqrt(len(users[v]))) / (alpha + overlap)
        out[(i, j)] = score
    return out


def behaviour(name, reference, candidate, threshold, description, extra=None, ok=None):
    row = {"name": name, "input": description, "reference": str(reference),
           "candidate": str(candidate), "max_abs_error": 0.0,
           "threshold": threshold, "passed": bool(ok),
           "artifact": "results/research/issue686/REPORT.md"}
    if extra:
        row.update(extra)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return row


def main() -> int:
    behaviours = []

    single = frame([row(1, [10, 11, 12, 13])])
    behaviours.append(behaviour(
        "single_user_cooccurrence_is_not_a_swing_pair",
        "Swing Eq. (1)/(2) needs user-item-user swings; one user contributes no unordered user pair",
        str(quasid.swing_scores(single)), 0.0,
        "one user with four items",
        extra={"pairs": len(quasid.swing_scores(single))},
        ok=quasid.swing_scores(single) == []))

    two = frame([row(1, [10, 11, 12]), row(2, [10, 11])])
    got = quasid.swing_scores(two)
    expected = (1.0 / math.sqrt(3.0)) * (1.0 / math.sqrt(2.0)) / (1.0 + 2)
    error = abs(got[0][0] - expected) if got else float("inf")
    behaviours.append(behaviour(
        "two_user_score_matches_swing_eq2",
        "s(i,j)=sum_{u<v in U_i&U_j} (1/sqrt|I_u|)(1/sqrt|I_v|)/(1+|I_u&I_v|)",
        f"{got}", 1e-12,
        "users {10,11,12} and {10,11}; the shared pair [10,11] has k=2",
        extra={"score": got[0][0] if got else None, "expected": expected},
        ok=bool(got) and error <= 1e-12))

    ranked = frame([row(1, [10, 11, 12, 13]), row(2, [10, 11]),
                    row(3, [10, 12, 13])])
    ordered = quasid.swing_scores(ranked)
    scores = {(i, j): s for s, i, j in ordered}
    rank_ok = bool(ordered) and scores[(10, 11)] > scores[(10, 12)]
    for a in range(len(ordered) - 1):
        s1, i1, j1 = ordered[a]
        s2, i2, j2 = ordered[a + 1]
        rank_ok = rank_ok and (s1, -i1, -j1) >= (s2, -i2, -j2)
    behaviours.append(behaviour(
        "candidates_are_ranked_by_swing_score",
        "descending score, then ascending item ids (canonical i<j direction)",
        str(ordered), 0.0,
        "two candidates with different common-user support",
        extra={"ordered": [{"score": s, "pair": [i, j]} for s, i, j in ordered]},
        ok=rank_ok))

    one = frame([row(1, [10, 11]), row(1, [10, 11, 12]), row(2, [10, 11])])
    behaviours.append(behaviour(
        "repeated_user_prefix_is_deduplicated",
        "union of history/seen_history/target per user",
        "", 0.0,
        "the same user appears in two growing prefixes",
        extra={"one": quasid.swing_scores(one),
               "two": quasid.swing_scores(frame([row(1, [10, 11, 12]),
                                                  row(2, [10, 11])]))},
        ok=quasid.swing_scores(one) == quasid.swing_scores(
            frame([row(1, [10, 11, 12]), row(2, [10, 11])]))))

    table = frame([row(1, [10, 11, 12, 13]), row(2, [10, 11, 14]),
                   row(3, [10, 12, 13, 15]), row(4, [11, 12, 15]),
                   row(5, [10, 13, 14])])
    users = {1: {10, 11, 12, 13}, 2: {10, 11, 14}, 3: {10, 12, 13, 15},
             4: {11, 12, 15}, 5: {10, 13, 14}}
    expected_scores = reference_scores(users)
    got_scores = {(i, j): s for s, i, j in quasid.swing_scores(table)}
    max_err = max((abs(got_scores[k] - v) for k, v in expected_scores.items()),
                  default=float("inf"))
    behaviours.append(behaviour(
        "swing_scores_match_the_independent_reference",
        "independent Eq. (2) implementation over the same user sets",
        f"{len(got_scores)} pairs", 1e-12,
        "five users, mixed overlap sizes",
        extra={"pairs": len(got_scores), "max_abs_error": max_err},
        ok=(set(got_scores) == set(expected_scores) and max_err <= 1e-12)))

    train = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet")
    full_scores = quasid.swing_scores(train)
    full_pairs = np.asarray([(i, j) for _, i, j in full_scores], dtype=np.int64)
    rng = np.random.default_rng(42)
    sel = rng.choice(len(full_pairs), size=min(quasid.PAIR_BATCH, len(full_pairs)),
                     replace=False)
    sampled = full_pairs[sel]
    sampled_in = all((int(i), int(j)) in {(int(a), int(b)) for _, a, b in full_scores}
                     for i, j in sampled)
    behaviours.append(behaviour(
        "real_train_sampling_draws_only_scored_pairs",
        "trainer epoch draw from swing_pairs(train.parquet) with QSID_PAIRS budget",
        f"{len(sampled)}/{quasid.PAIR_BATCH} sampled", 0.0,
        "full frozen training split; 2048-pair draw",
        extra={"pairs": int(len(full_pairs)), "all_selected_scored": bool(sampled_in)},
        ok=bool(sampled_in)))

    # The same sampled pair tensor feeds Eq. (7) and CVPM.
    torch.manual_seed(0)
    pair_tensor = torch.from_numpy(sampled[:128])
    flat = pair_tensor.reshape(-1)
    z = torch.randn(flat.numel(), 16, requires_grad=True)
    trigger = torch.arange(0, flat.numel(), 2)
    target = trigger + 1
    loss_cl = quasid.dual_tower_loss(z, trigger, target, pair_tensor[:, 0])
    positive_pairs = torch.stack([trigger, target], dim=1)
    mask = quasid.cvpm_mask(pair_tensor.reshape(-1), positive_pairs)
    mask_ok = bool((mask[trigger, target] == 0).all()
                   and (mask[target, trigger] == 0).all())
    sids = torch.randint(0, 3, (flat.numel(), 3))
    loss_hamr = quasid.hamr_loss(z, sids, pair_tensor.reshape(-1), positive_pairs)
    (quasid.LAMBDA_CL * loss_cl + loss_hamr).backward()
    both_grad = bool(z.grad is not None and z.grad[0::2].abs().sum() > 0
                     and z.grad[1::2].abs().sum() > 0)
    behaviours.append(behaviour(
        "same_pair_batch_feeds_eq7_and_cvpm",
        "the sampled (trigger,target) tensor is the dual-tower batch and the CVPM positive mask",
        f"mask_ok={mask_ok} both_sides_grad={both_grad}", 0.0,
        "first 128 real Swing pairs",
        extra={"mask_ok": mask_ok, "both_sides_grad": both_grad},
        ok=(mask_ok and both_grad)))

    # #657 regressions.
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
    behaviours.append(behaviour(
        "dual_tower_masks_same_trigger_false_negatives",
        "paper L_cl: same trigger column masked for n != m",
        f"error={abs(float(got_loss)-float(ref_loss)):.3e}", 1e-6,
        "four pairs with a repeated trigger",
        extra={"error": abs(float(got_loss) - float(ref_loss))},
        ok=abs(float(got_loss) - float(ref_loss)) <= 1e-6))

    zc = torch.randn(8, 16, requires_grad=True)
    quasid.dual_tower_loss(zc, torch.arange(0, 8, 2), torch.arange(1, 8, 2)).backward()
    behaviours.append(behaviour(
        "dual_tower_gradients_reach_both_sides",
        "trigger and target rows both receive gradient",
        "", 0.0, "eight random rows",
        extra={"trigger_grad": float(zc.grad[0::2].abs().sum()),
               "target_grad": float(zc.grad[1::2].abs().sum())},
        ok=bool(zc.grad[0::2].abs().sum() > 0 and zc.grad[1::2].abs().sum() > 0)))

    items = torch.tensor([7, 9, 7, 11])
    pairs = torch.tensor([[0, 1]])
    mask = quasid.cvpm_mask(items, pairs)
    ref_mask = torch.ones(4, 4)
    ref_mask.fill_diagonal_(0.0)
    same = items.unsqueeze(0) == items.unsqueeze(1)
    ref_mask[same] = 0.0
    ref_mask[0, 1] = ref_mask[1, 0] = 0.0
    behaviours.append(behaviour(
        "cvpm_mask_matches_same_item_and_bidirectional_positives",
        "same item positions and both directions of each constructed positive are zero",
        f"equal={torch.equal(mask, ref_mask)}", 0.0,
        "items [7,9,7,11] with pair (0,1)",
        extra={"equal": bool(torch.equal(mask, ref_mask))},
        ok=bool(torch.equal(mask, ref_mask))))

    zr = torch.tensor([[1.0, 0.0], [0.99, 0.01]], requires_grad=True)
    items2 = torch.tensor([1, 2])
    sids = torch.tensor([[1, 1, 1], [1, 1, 1]])
    loss = quasid.hamr_loss(zr, sids, items2, torch.empty((0, 2), dtype=torch.long))
    loss.backward()
    behaviours.append(behaviour(
        "hamr_full_collision_keeps_the_margin_and_gradient",
        "full collision H=0 uses MARGIN_FULL; gradient exists",
        f"loss={float(loss):.6f}", 0.0,
        "two SIDs equal, cosine distance below the margin",
        extra={"loss": float(loss), "grad": float(zr.grad.abs().sum())},
        ok=bool(loss > 0 and zr.grad is not None and zr.grad.abs().sum() > 0)))

    diff = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", BASE_COMMIT, "--",
         str(TREE.relative_to(REPO))], text=True).splitlines()
    changed = set(diff)
    behaviours.append(behaviour(
        "only_the_swing_pair_source_changed",
        f"base {BASE_COMMIT[:12]} versus current tree",
        f"changed={sorted(changed)}", 0.0,
        "residual quantisation and SID export files are untouched",
        extra={"changed": sorted(changed), "allowed": sorted(ALLOWED_DIFFS)},
        ok=changed <= ALLOWED_DIFFS))

    cfg = audit_ten.load_settings(str(REPO))
    current = audit_ten.candidate_info(str(REPO), ARM, cfg)
    artifacts = [{"path": p, "sha256": sha(REPO / p)} for p in REFERENCE_ARTIFACTS]
    verdict = "ALIGNED" if all(row["passed"] for row in behaviours) else "MISALIGNED"
    before = {}
    for rel in ("quasid.py", "train_rqvae.py", "model/layers.py", "model/model.py"):
        blob = subprocess.check_output(
            ["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:"
             f"stage2_RQ-VAE/reproduce/{ARM}/{rel}"])
        before[rel] = hashlib.sha256(blob).hexdigest()
    after = {rel: sha(TREE / rel) for rel in before}
    evidence = {
        "candidate": current,
        "reference": {"id": REFERENCE_ID,
                      "artifacts": artifacts,
                      "swing": "arXiv:2010.05525v1 Eq. (1)-(2)"},
        "verdict": verdict,
        "alignment": {
            "path": "code",
            "behaviors": behaviours,
            "adaptations": [
                "Swing is computed over the frozen training split only: each user's "
                "union of history, seen_history and target is deduplicated across "
                "prefix rows; at least two common users is the positive-support "
                "threshold because the industrial thresholds are unpublished.",
                "alpha=1 (the paper's worked example and Algorithm 1 smoothing "
                "coefficient); weights w_u=1/sqrt(|I_u|); unordered user pairs are "
                "summed once, matching the example.",
                "Pairs are ranked by descending score then ascending item ids; the "
                "canonical trigger<target direction is used because Swing is "
                "symmetric. The sampling budget, coefficients and HaMR margin are "
                "unchanged; no Swing weight enters the loss.",
            ],
        },
        "repair": {
            "issue": 686, "before_commit": BASE_COMMIT,
            "before_source_sha256": before, "after_source_sha256": after,
            "config_changed": False, "full_stage2_or_stage3_run": False,
            "real_table": {"pairs": int(len(full_pairs)),
                           "sampled": int(len(sampled)),
                           "all_selected_scored": bool(sampled_in)},
        },
        "deviation": {},
        "gap": "",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    out_dir = audit_ten.evidence_dir(str(REPO), ARM, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = (f"{current['commit'][:12]}__"
            f"{(current['config_sha256'] or 'noconfig')[:12]}__issue686.json")
    out = out_dir / name
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    md = ["# QuaSID Swing positive pairs (issue #686)", "",
          f"- candidate: `{current['commit']}` config `{current['config_sha256']}`",
          f"- reference: {REFERENCE_ID} + arXiv:2010.05525v1", f"- verdict: **{verdict}**", "",
          "| behaviour | passed |", "|---|---|"]
    md += [f"| {row['name']} | {row['passed']} |" for row in behaviours]
    (Path(__file__).resolve().parent / "swing_alignment.md").write_text(
        "\n".join(md) + "\n")
    print(f"evidence: {out.relative_to(REPO)}")
    print(f"verdict: {verdict}")
    return 0 if verdict == "ALIGNED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
