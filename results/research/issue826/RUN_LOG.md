# Issue #826 run log

Issue: 【图结构监督迭代】K_geo 机制诊断与改进（v20，5/5）：graphffl score 组成曲率机制与五模体统一核（禁训）.
Body sha256 `247dee491d4c8739cb3210b930d2f6b50871fd1744f0c928a9089117fc198292`.
INFRA_MODE: **FROZEN** — mechanism implementation, target build and tests only; no Stage2,
SID export/admission, Stage3, Stage4 or R2.

Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v20_rq`.
Copy source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq/`.
Design probe: `results/research/issue826/probe_v20.py` / `PROBE.json` (four anisotropy
transition gates measured across wedge/m3/m4/ffl).

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | diagnosis v20 vs v18/v19/#774 on graphffl and the four frozen references; kernel distributions, Pearson/Spearman, RANK=32 Procrustes |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff |
| C3 | target + identity + `target_identity.json`; full pytest (zero curvature, continuity, both signs, self-loop, same-degree, unsorted CSR, gradcheck, zero weight, five-motif branchless consistency); world_size=4 DDP smoke; write evidence and close |

## Execution

| step | command / entry | result |
|---|---|---|
| design | `probe_v20.py` | gate sweep (v18 / lin / mid / sharp) across wedge, m3, m4, ffl; see `PROBE.json` |
| design result | sharp gate chosen | wedge w=0/Proc 0.0435, m3 0/0.0081, m4 1/0.1831, recip 1/0.0000, ffl 1/0.0000 & K_min 0.8203 |
| C3 | `build_target.py` | target sha `e2db5b28…` (= #774 v9 bitwise), digest `6ce3fe…`, valid 6,883, 71,310 directed edges, 135,118 asymmetric |
| C1 | `diagnose.py` | wedge 0.0435, m3 0.0081, m4 **0.1831**, recip 0.0000, ffl 0.0000 vs v9; `K_min 0.8203` |
| C3 | `pytest tests -q` | **57 passed**, exit 0 |
| C3 | 4-rank gloo `ddp_smoke.py` | exit 0, world 4, loss 30.431882567997853, finite/nonzero |
| C3 | `red_proof.py` | v19 lacks `score_transition`/`TRANSITION_LOW` (red) |
| C2 | `provenance.py` | 14 identical, `graphcoord.py`+`train_rqvae.py` modified, 5 added; model 4/4 identical |

### Repeat-execution justifications

- The target was first built with the mid gate (`0.25/0.05`); the gate sweep then chose the
  sharp frontier (`0.265/0.02`), invalidating that target, so it was rebuilt. `diagnose.py`
  constants were updated and rerun with the final kernel. Tests were updated to the sharp
  gate and rerun once.
- DDP smoke, red proof and provenance each ran once against the final production files.

## Result

PARTIAL NEGATIVE: the ffl target is achieved **exactly** (v20 target = #774 v9 bitwise,
Procrustes 0, K_min 0.8203) but m4 leaves the fidelity band (0.1831). The gate sweep
documents the Pareto boundary: any monotone anisotropy gate that reaches the ffl regime
also switches m4, and a five-motif solution would require a non-monotone fitted window
(forbidden by the issue's no-branch/no-fitted-transition constraint).
