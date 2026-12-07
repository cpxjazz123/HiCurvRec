# Issue #823 run log

Issue: 【图结构监督迭代】K_geo 机制诊断与改进（v19，5/5）：graphffl 低端过展宽修复与五模体统一核（禁训）.
Body sha256 `b2560127d8d1031a2b6dc3a393cafdc6fb3a944ad78e04ebb1c1ae14f2863596`.
INFRA_MODE: **FROZEN** — mechanism implementation, target build and tests only; no Stage2,
SID export/admission, Stage3, Stage4 or R2.

Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v19_rq`.
Copy source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq/`.
Design probe: `results/research/issue823/probe_v19.py` / `PROBE.json` (candidate low-end
limiters measured against the four frozen motif targets + #774 v9).

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | diagnosis `v19` vs `v18`/#774 on graphffl and the four frozen references; kernel distributions, Pearson/Spearman, RANK=32 Procrustes |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff |
| C3 | target + identity + `target_identity.json`; full pytest (zero curvature, continuity, both signs, self-loop, same-degree, unsorted CSR, gradcheck, zero weight, five-motif branchless consistency); world_size=4 DDP smoke; write evidence and close |

## Execution

| step | command / entry | result |
|---|---|---|
| design A | `probe_v19.py` | asymmetric cap family: m3 Procrustes 0.348 for any material cap change; ffl 0.058–0.072 |
| design B | `probe_v19b.py` | tanh blend family: m3 cliff between β=0.026 (0.0119) and β=0.161 (0.3475); ffl best 0.0463 at β=a but m3 fails |
| design C | `probe_v19c.py` | anisotropy blend: β=a² gives m3 0.0116, m4 0.0408, ffl 0.0538 (chosen) |
| C3 | `build_target.py` | sha `871e05e7…`, digest `07fa9f9c…`, valid 6,883, 71,310 directed edges, 135,160 asymmetric; K `[0.697663, 1.182076]`, mean 0.987480 |
| C1 | `diagnose.py` | wedge 0.0435, m3 0.0116, m4 0.0408, recip 0.0000, ffl vs v9 0.0538 (v18 0.0583), K_min 0.6977/0.6873/0.8203 |
| C3 | `pytest tests -q` | **62 passed**, exit 0 (`PYTEST.log`) |
| C3 | 4-rank gloo `ddp_smoke.py` | exit 0, world 4, loss 30.431882567997853, finite/nonzero |
| C3 | `red_proof.py` | v18 lacks `anisotropy`/`balanced_blend`/`ANISOTROPY_POWER` (red) |
| C2 | `provenance.py` | 14 identical, `graphcoord.py`+`train_rqvae.py` modified, 5 added; model 4/4 identical |

### Repeat-execution justifications

- The v19 sqrt target was built first and replaced after the design probes chose the
  anisotropy blend; the final target was rebuilt from the final kernel. The final pytest
  was rerun after two test-bound fixes (`beta` 0.0847 and the random-batch K_min), both
  test-only.
- `diagnose.py` was rerun once after the kernel changed from sqrt-cap to anisotropy blend;
  the final run is the recorded receipt.
- The DDP smoke, red proof and provenance each ran once against the final production files.

## Training

Not launched (forbidden). The result is a negative Part-1 finding: the requested
low-end repair cannot be strengthened without breaking the m3 fidelity; the residual
ffl gap is the score composition, not the amplitude cap.
