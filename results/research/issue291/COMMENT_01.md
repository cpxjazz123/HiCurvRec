## #291 — acceptance frozen; INFRA_MODE=FROZEN; training required (control + candidate)

**Issue body** captured verbatim: `results/research/issue291/ISSUE_BODY.md`, sha256
`581f3b514a7115a0ac231e19425b218a64af7ec075829969acc14545154fc6a5` (1,197 chars).

**Acceptance list**: C1–C12 transcribed into `results/research/issue291/RUN_LOG.md` — pre-training
code/gradient/encoder readout (C1), unit-weight identity (C2), directed-swap gradient response (C3),
checkpoint weight audit (C4), post-training recheck (C5), checkpoint-bound SID hash (C6), #277
evaluator P/N/C with paired CI (C7), ΔP 95 % lower bound > 0 (C8), ΔN/ΔC ≤ 0 (C9), the #290 historical
joint gate (C10), evidence files (C11), close only when comparable (C12).

**INFRA_MODE = FROZEN** — no infra authorization sentence in the issue; the #290 verified entry and
the #277 evaluator are reused, not modified.

**Training: yes** — the acceptance metrics come from new weights (one control retrain + one candidate).

**Frozen instruments**

| item | identity |
|---|---|
| validation population | `results/stage0_build_parquet/valid.parquet` sha `48a291d1…`, 57,439 rows, catalogue 24,587 |
| evaluator | `tools/issue252/layer_metrics.py` sha `b739ed1e…` |
| positives | 339,519 pairs / 323,633 distinct, 0 self-pairs (census reproduced) |
| pair curvature | `issue290/pair_kappa.npz`, 134,633 pairs; coverage **46.19 %** of positive pairs (43.90 % distinct) |
| direction evidence | #290 `CURVATURE_STUDY.json`: temporal isolation, AUC 0.6921 [0.6766, 0.7049], HIGHER |
| historical r48k2 reference | P 0.13294103309598007 / N 0.008601498927791409 / C 0.0712978403221215 |

**Paired design**: base = the archived r48c10 r48k2-lineage recipe (2023 data, curvature Poincaré
distance, 3000 epochs, single-card transcription of the four-rank gradient); control = all positive
weights 1; candidate = same + curvature weights (0.75–1.25, within-cell directed percentile, fallback 1,
batch-mean-1 normalisation after fallbacks). Both on this host, seed 42, identical data order/budget.

Next: infra check → diagnosis → offline weight contract → mechanism implementation with the C1–C3
pre-training evidence → the two formal runs → #277 evaluation (C7–C10).
