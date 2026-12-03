## Issue #545 — diagnosis, gate and dispatch

**Mode** `FROZEN`; one candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curvdiff_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` (baseline commit `1165c4ed228d`). Only `train_rqvae.py`
changed; added `curvdiff.py`, `curvdiff_reference.py`, `tests/test_curvdiff.py`,
`tests/test_curvdiff_mutation.py`.

**Root cause / competing explanations** (`DIAGNOSIS.md`, `HYPOTHESES.json`):
- RC1 (target truncation): 15 RQ-operator mechanisms stayed at 2,009–2,383 on a fixed Euclidean target,
  while target-space substitutions moved 2,093→2,468→2,550. UNTESTED before this round, measured now.
- RC2 (quantizer): all recent arms inside a ±160 band. UNTESTED.
- RC3 (Stage3 transfer): identical across arms, so it cannot explain between-arm movement. REFUTED.

**Six pre-training answers** are in `DIAGNOSIS.md`.

**Geometry build** (deterministic, seed 42, 3,000 Adam steps, 131,061 pairs, 20% held out):
`motif_tri_curvdiff_coords.npz` sha256 `d9d4183b…b3337`; valid 7,852/9,922 = 0.7913727071.
`c* = [+0.3243, +0.3413, +0.3251, +0.3207]` (`max|c*| = 0.3413`).

Held-out (26,212 pairs), raw tangent frame:

| candidate | log distortion | rel. mean | rel. median | Spearman (local/global) |
|---|---:|---:|---:|---|
| SVD32 `c≡0` (target A) | 0.177669 | 1.231523 | 0.720609 | 0.4988 (0.5374 / 0.5006) |
| c=0 stress refinement (diagnostic) | 0.004711 | 0.071948 | 0.054191 | 0.9800 (0.9706 / 0.9867) |
| adaptive `c*` | 0.006206 | 0.083616 | 0.056820 | 0.9726 (0.9622 / 0.9799) |

Final standardized frame (what the RQ-VAE reads): adaptive 0.061311 / 0.937392 / 0.124334
(Spearman 0.9266); SVD32 0.177669 / 1.231523 / 0.720609. Gate against the issue's
Euclidean SVD32 passes in both frames with `max|c*| > 0.02`.

**Honest diagnostic:** the c=0 stress refinement beats the adaptive target on every mean and
median metric; the nonzero curvature is *not* the source of the gain over SVD32. This is recorded
in `curvdiff_stats.json`, `RUN_LOG.md` and will be in `VERDICT.md`. The issue's literal gate
(adaptive vs Euclidean SVD32) is met; Stage2 is dispatched with the adaptive target.

**Verification:** 51 candidate tests passed; 6 mutations caught; four-rank gloo
`DDP_OK world=4 loss=1.63077152`; `PROVENANCE.json` and `infra_start.json` written.
