"""Issue #829 independent alignment metrics for AdaSID (paper path).

Re-runs the formula comparisons against independent references and records the
max-abs errors for the v2 evidence.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq"
for path in (TREE, TREE / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import adasid  # noqa: E402
import test_adasid as fixture  # noqa: E402


def main() -> None:
    metrics: dict[str, float] = {}
    torch.manual_seed(2)
    z = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    quantized = (z.detach() + 0.1 * torch.randn(5, 6, dtype=torch.float64)).requires_grad_(True)
    teacher = torch.randn(5, 6, dtype=torch.float64)
    proj = torch.eye(6, dtype=torch.float64)
    sids = torch.tensor([[1, 2, 3], [1, 2, 4], [1, 5, 3], [6, 7, 8], [9, 9, 9]])

    ref = fixture._reference(z, sids)
    depth = adasid.overlap_depth(sids)
    idx, _ = adasid.candidate_pairs(sids)
    ref_pairs = {(i, j) for i, j, _ in ref["pairs"]}
    got_pairs = {(int(a), int(b)) for a, b in idx.tolist()}
    metrics["candidate_pairs"] = float(len(ref_pairs ^ got_pairs))
    got_depth = {(int(a), int(b)) for a, b in idx.tolist()}
    metrics["overlap_depth"] = float(sum(
        1 for i, j, d in ref["pairs"]
        if (i, j) in got_depth and int(depth[i, j]) != d))

    got_loss, _stats = adasid.collision_loss(z, sids)
    metrics["collision_loss"] = abs(float(got_loss) - float(ref["loss"]))

    loads = torch.tensor([1.0, 2.0, 4.0, 16.0, 64.0])
    ref_a = torch.tensor([
        adasid.F_MIN + (adasid.F_MAX - adasid.F_MIN)
        * (1.0 - math.exp(-adasid.ALPHA * c / adasid.D_MAX))
        for c in loads.tolist()])
    metrics["strengthening"] = float((adasid.strengthen(loads) - ref_a).abs().max())

    grid = (0.0, 0.25, 0.5, 1.0)
    metrics["lambda_col"] = max(abs(adasid.lambda_col(t)
                                    - (1.0 - (1.0 - adasid.LAMBDA_COL_MIN) * t)) for t in grid)
    metrics["lambda_cf"] = max(abs(adasid.lambda_cf(t)
                                   - adasid.LAMBDA_CF_MAX * t) for t in grid)
    metrics["progress_endpoints"] = float(
        abs(adasid.progress(0, 1000)) + abs(adasid.progress(1000, 1000) - 1.0))

    got_nce = adasid.info_nce(quantized, teacher, proj)
    ref_nce = F.cross_entropy(quantized @ proj.t() @ teacher.t(), torch.arange(5))
    metrics["info_nce"] = abs(float(got_nce) - float(ref_nce))

    tau = 0.4
    got_aux = (adasid.lambda_col(tau) * got_loss
               + adasid.lambda_cf(tau) * got_nce)
    ref_aux = (adasid.lambda_col(tau) * ref["loss"]
               + adasid.lambda_cf(tau) * ref_nce)
    metrics["joint_aux"] = abs(float(got_aux) - float(ref_aux))

    codebook = torch.randn(8, 4, generator=torch.Generator().manual_seed(4))
    tokens = torch.tensor([[0], [0], [1], [2], [2], [2], [7], [3]])
    level = adasid.codebook_diagnostics(tokens, [codebook], sigma2=0.5)["levels"][0]
    counts = torch.bincount(tokens[:, 0], minlength=8).double()
    prior = counts / counts.sum()
    centers = codebook.double()
    distances = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    overlap = (prior[:, None] * prior[None, :]
               * torch.exp(-distances / (4.0 * 0.5))).sum()
    entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
    metrics["diagnostics_o_pi"] = abs(level["O_pi"] - float(overlap))
    metrics["diagnostics_keff"] = abs(level["K_eff"] - float(1.0 / overlap))
    metrics["diagnostics_perplexity"] = abs(level["perplexity"]
                                            - float(entropy.exp()))

    metrics_path = REPO / "results/research/issue829/run/training_metrics.jsonl"
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    start = next(row for row in rows if row.get("event") == "train_start")
    metrics["steps_per_epoch"] = float(start["steps_per_epoch"])
    metrics["per_batch_optimizer_step"] = float(int(start["per_batch_optimizer_step"]))

    payload = {
        "lambda_grid": {
            "lambda_col_min": adasid.LAMBDA_COL_MIN,
            "lambda_cf_max": adasid.LAMBDA_CF_MAX,
            "paper_candidates": {
                "lambda_col_min": [0.05, 0.02],
                "lambda_cf_max": [0.25, 0.35],
            },
        },
        "max_abs_errors": metrics,
    }
    output = Path(__file__).resolve().parent / "alignment_metrics.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
