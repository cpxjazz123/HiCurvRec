## #291 — pre-training evidence (C1, C2, C3) passes; trees and weights frozen

**C1 — real code path** (`C1_readout.json`, real 2023 batch, seed 42):
config EPOCHS=3000, per-rank batch 4096 (four-rank accumulated transcription), pair pool 2048,
replacement ratio 0.0, GEOMETRY_OFF=False (the frozen r48k2 curvature distance), weights table
`results/research/issue291/weights_291.npz`. Residual stack `[3, 4096, 32]`. Real-batch weights:
**44.8 % defined / 55.2 % fallback**, defined mean 1.014 pre-normalisation, range [0.7506, 1.25].

**C2 — unit weights recover the control bitwise**: on the real batch the control tree's loss and
the candidate's loss with all-ones weights are **identical to the last bit** (73.37217712402344 vs
73.37217712402344, abs diff 0.0); the synthetic fixed batch differs only at 7.6e-6 (float32
reduction kernel), recorded.

**C3 — directed swap** changes the loss by 2.97e-3 while the pair pool and negatives are the same
tensors; the behaviour gradient reaches the **encoder** (norm 0.509) and **not** the codebooks
(all None), and one AdamW step moves the encoder 0.695 (recon-only) vs 0.543 (with behaviour).

**Weight table** (`WEIGHTS_291.json`, `weights_291.npz`): 315,391 undirected positive pairs,
134,633 defined (42.69 % of pairs, 46.2 % of rows), 35 matched cells = (degree quartile,
min(common neighbours,3), directed pattern) — the pre-registered #290 study cell; percentile →
`w = 0.75 + 0.5·p`, HIGHER direction (AUC 0.6921 [0.6766, 0.7049]); fallbacks stay 1 and the defined
weights are normalised to batch-mean 1 at train time.

**Tests**: identity/intervention 4/4, known answers 4/4 (hand-computed CE rows), mutations 5/5
caught (NaN fallback, no normalisation, fallback in the mean, weights on negatives, double
application), weight-table reference 4/4 (common neighbours by set intersection, per-cell formula,
coverage/range, monotone direction).

Next: the control Stage2 run, then the candidate, then the #277 evaluation (C7–C10).
