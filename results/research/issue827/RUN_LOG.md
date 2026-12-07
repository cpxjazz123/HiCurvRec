# Issue #827 run log

Issue: 【图结构监督迭代】K_geo v20 迁移评估（2/5）：graphm4 在 v20 统一核下的实施与诊断（禁训）.
Body sha256 `7769110a598e9607e6fee01301b6f90797c1e0625f7ecf29908311a890618ee1`.
INFRA_MODE: **FROZEN** — mechanism implementation, target build and tests only; no Stage2,
SID export/admission, Stage3, Stage4 or R2.

Arm: `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq`.
Copy source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq/`.
Kernel: `geokernel_v20_m4.py` (the #826 v20 formula; on graphm4 `a=0.789` so `w=1`).

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | `DIAGNOSIS.md`: v20(m4) vs v11 (2,340), v5 (2,368), #553 curvdiff (2,313); kernel distributions, RANK=32 spectrum/effective rank, Procrustes; health assessment |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff |
| C3 | target + identity + `target_identity.json`; full pytest (zero curvature, continuity, both signs, self-loop, same-degree, gradcheck, zero weight, five-motif branchless consistency); world_size=4 DDP smoke; evidence; close |

## Execution

| step | command / entry | result |
|---|---|---|
| C3 | `build_target.py` | pending/see `BUILD_TARGET.log` |
| C3 | `build_target.py` | target sha `7fbf2a33…`, valid 9,754, 786,506 motif edges; K `[0.890155, 1.110925]`, mean 0.997690, enhanced 46.02%; assessment `w=1` |
| C1 | `diagnose.py` | v20 K `[0.8902,1.1109]` mean 0.9977 enh 0.460 vs v11 `[0.7687,1.0528]` mean 0.9463 enh 0.132; Pearson/Spearman 0.8169/0.8009; Procrustes v11/v5/#553 0.1831/0.1813/0.3412; effective rank 24.389 vs 24.091 |
| C3 | `pytest tests -q` | **57 passed**, exit 0 |
| C3 | 4-rank gloo `ddp_smoke.py` | exit 0, world 4, loss 34.11130952963604, finite/nonzero |
| C3 | `red_proof.py` | v11 lacks `score_transition`/`TRANSITION_*` (red) |
| C2 | `provenance.py` | 14 identical, `graphcoord.py`+`train_rqvae.py` modified, 6 added; model 4/4 identical |

### Repeat-execution justifications

- The first target was built before the stable-SVD canonicalisation was ported into the m4
  `graphcoord.py`; the stable-SVD test caught it, so the SVD was ported and the target
  rebuilt (sha `df89b2bb…` → `7fbf2a33…`, kernel stats unchanged).
- The first pytest run used a non-symmetric cycle for the zero-curvature check and a
  missing identity `valid` key; both were test/identity wiring fixes, and the full suite
  was rerun green.
- `diagnose.py` was rerun after the target rebuild; DDP smoke, red proof and provenance
  each ran once against the final files.

## Result

PASS (implementation + diagnosis). The v20 m4 target is healthy but distinct from v11
(non-collapsed spectrum, effective rank 24.389 vs 24.091, Procrustes 0.183). No training.
