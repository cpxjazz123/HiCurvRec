# Issue #810 verdict

**PASS (Part 1: diagnosis + implementation; training forbidden).**

| item | verdict |
|---|---|
| v9/v16 root-cause white-box diagnosis | PASS: two residual defects quantified; alpha 0.0750 -> 7.65e-8, norm 0.5 -> 7.29e-9 |
| copy manifest / SHA-256 / model zero diff / frozen inputs | PASS (`PROVENANCE.json`; baseline `b98f454123`, `source_matches_baseline = true`; train/items/metadata/forward hashes match contracts) |
| analytic formula (no lookup), pure manifold `c`, exact zero-curvature `K≡1`, bounded positive | PASS |
| continuity `+1e-6 -> -1e-6`, all-positive/mixed signs, self-loop removal, same-degree control, unsigned-CSR order, gradcheck, zero-weight equivalence | PASS (59 tests) |
| pairwise kernel-field Pearson/Spearman | PASS: v17 vs v16/v9/#729 `0.9737/0.9744/0.8890` (Spearman `0.9647/0.9647/0.8820`); wedge/m3/m4 vs v11/v13 `1.0000/0.9999/0.9931` |
| reference fidelity < 0.05 | PASS: wedge 0.0435, m3 0.0081, m4 0.0425 |
| materially new reciprocal target vs v16/v9 | PASS: Procrustes 0.8195/0.8193; closest to #729 (0.3397) |
| real `world_size=4` DDP smoke | PASS |
| Stage2 / SID / Stage3 / Stage4 | NOT RUN (forbidden) |

Decision: **GATED_NORM_WEIGHT** (Gaussian alpha + `0.5(1-gate)` gated `s_global`). The Stage3 recall gate is deferred
to the next authorised run issue; single-seed rule: no rerun, no ablation, no tuning here.
