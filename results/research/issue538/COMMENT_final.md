## Issue #538 closed — GyroIsoEncRQ: energy-preserving curvature encoder tail

Frozen protocol, one formal run, 24,772 test rows.

**Mechanism**: per-sample 4-block RMS normalisation of the 128-dim encoder feature plus
an exact Euclidean-norm rescaling of the curved output, so `||z − b|| ≡ ||u_euc||` for
every curvature. Only the encoder `128→32` changes; RQLayer (incl. L3 Sinkhorn), decoder,
linear head and full-code Huber are the #488 path.

**Stage2** `stage2_d48559133c554bfebd047bc611203c59`: collision 0.072465, audit_loss
0.044944, curvatures -0.0368/-0.0159/-0.0232/+0.0147, `l1_hard_er` 13.2636.
Geometry exactly as designed: radius RMS 1.0, part_norm_max 1.374, angle_max 0.203 rad,
energy ratio 1.0; export manifest `differing_items=0`.

**Gate**: collision 0.0723 and quant_error **0.0598** — the `#537` inflation (0.0926)
and collision (0.0828) are gone.

**Stage3** `Dec-03-2026_13-14-54`: R@10 **0.09619731955433554** (2,383 hits), R@5
0.07750686. Paired: graphm3 −85, gyrocurv2 +3, #537 +7, r2_163 −167, r2_123 −183.

**Decomposition**: L1 12,610, L2 7,794, L3 1,132, 4th-code 853; L2|L1 0.3592,
L3|L2 0.7408. The iso fix recovers 119 fourth-code rows and the norm diagnostics, but the
curvature winds down (|c| ≤ 0.037) and L1 remains 863 failures above graphm3; net −85.

**Conclusion**: the `#537` defect is fully explained and repaired; the remaining gap is
coarse-level, not radial. H1 refuted; H2/H3/H4 supported.

**Stage4** PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T022546Z.json`).
**R2** `r2:genrec/237/` (49 files, ledger 252). Evidence under `results/research/issue538/`.
