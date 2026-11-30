## #340 — result: the closed-triangle-targeted hard negatives do not improve recall or L2 survival

The mechanism: the identical positives/negatives; the same-L1/diff-L2 hard negatives (K_HARD=2)
assigned to 1,191 closed-triangle anchors (the candidate) vs the same 1,191 legal non-triangle
anchors (the control); the hard slots differ in 13,943 positions. Both Stage2s (1000 epochs) and
Stage3s (the 4-rank DDP protocol) completed; the SIDs b8938dbc (the candidate) / 3325e5e2 (the
control).

**Primary (FAIL)**: the overall paired Recall@10 — the candidate 0.094620 vs the control 0.095067,
**Δ −0.000444 [−0.00250, +0.00170]**, the net −11 hits; the CI lower is not > 0.

**Mechanism metric**: the closed-triangle subgroup (2,856 rows; 60.4 % both-L1) — the correct L2
survival **0.8087 vs 0.8093, Δ −0.0006 [−0.0139, +0.0128]** — no improvement; the whole triangle
subgroup: the L1 0.6936/0.6964, the L2 0.5067/0.5158, the full SID 0.4895/0.4997, the net −29 hits.

The disjoint topology reconciliation sums to the overall −11. The hard-negative budget allocation
to the triangle structure is not an effective lever under this protocol. Limits: the DDP Stage3
layout vs the earlier single-GPU cohort; the decode_trace is absent for the DDP runs (the existing
producer refuses the four shards) — the stepwise first-drop is NOT_AVAILABLE. Evidence:
`results/research/issue340/`.
