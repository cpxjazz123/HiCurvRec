## #335 — result: the SID predictability metrics do not predict the beam survival or Recall@10

All 16 archives (116–131) are listed; the main cohort is the 9 seed-42 protocol-consistent groups
{116,117,118,119,120,121,124,128,130} (seed 43 and the beh generations 121/122 listed separately;
123 matches). The five-piece check passes for 13/16 (121/122 are earlier beh generations with
different archived hashes; the trace identities verify for all).

The frozen predictor (the anchor→L1 transitions + the frequency prior, α=0.5, Top-20; the L2
conditional transition given the true L1; the training-only counts, the independent valid
population): the L1 Top-20 gains +0.119…+0.196 over the frequency baseline; the L2 MRR gains
+0.022…+0.099.

Associations (9 main groups, Spearman): the L1 gain vs L1-in-beam **0.167** (p 0.668); the L2 gain
vs L2|L1 **−0.017** (p 0.966); the L1-in-beam vs recall **0.600** (p 0.088); the full-SID vs recall
**0.895** (p 0.001); the L1 gain vs recall **0.017** (p 0.966). The LOSO: the L1 gain vs
L1-in-beam = 0.607 / 0.048 / −0.500 across the series drops — **no consistent direction**.

The decoding identity is exact: the full-SID-in-beam share × the conditional item hit equals
Recall@10 in all 9 groups (e.g. 0.1124 × 0.7963 = 0.0895). Per the pre-registered criterion (a
consistent direction across the matched series and the survival transfer to the final hit), **no
Stage2 diagnostic is recommended** from these predictability metrics. Evidence:
`results/research/issue335/ANALYSIS_335.json`, `VERDICT.md`, `analysis_335.py`.
