## #303 — result: the M2 Stage3 is negative (R@10 0.0808 vs the native 0.1036, −22.0 %); the M1 attribution gap is recorded

**Binding**: SID sha256 `367b0a1e2022e956123e37ce1a4810ccc191ba541b49b2589835ed47f718da0b` (the
required hash); `export_manifest.json` binds the checkpoint (sha 6d5c9b35…; same_l1/l3 1.0, 0
differing items); the gate: collision 0.054626, quant error 0.0376, effective rank 6.16.

**Protocol**: the frozen 2018 Stage3 verified (150 epochs, seed 42, beam 20, NO_EVAL True,
SKIP_TEST False); run `Nov-30-2026_00-36-35`, 150 completed epochs.

| arm | R@10 | R@5 | NDCG@10 |
|---|---|---|---|
| native behaviour baseline (historical) | **0.1036** | 0.0827 | 0.0766 |
| M2 curvature-selected missed positives | **0.0808** | 0.0657 | 0.0588 |
| Δ | **−0.0228 (−22.0 %)** | −0.0170 | −0.0178 |

**Attribution gap**: M1 has no Stage3 run, so the −22 % cannot be attributed to the curvature
selection alone (the whole missed-positive branch may be responsible) — recorded as missing per the
issue's rule.

**Background (#302)**: the edge-level repair diagnostic stays positive (3.316 % vs 2.955 % training;
3.170 % vs 2.716 % independent validation), yet the downstream quality falls — the edge-level repair
does not translate into recommendation gains.

**Archive**: `r2:genrec/116/` (39 files; the Stage2 source, SID, checkpoint and the recall records),
the per-file hashes in `results/research/issue139/r2_ledger.json` (entry 116).

Evidence: `results/research/issue303/{RUN_LOG,VERDICT}.md`; the run dir under
`results/stage3_T5Train/TIGER_2018_brM2_rq/logs/Amazon_2018_Instruments/Nov-30-2026_00-36-35/`.
