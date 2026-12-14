# Issue #1186: v63 CLCS single-card full run

## Stage 2

- Run `stage2_5b32a2d0d3914cbd89fca98af92ab7ba`, 1,000 epochs, single card,
  global batch 4,096, seed 42, exit 0.
- SID: 9,922 rows, 9,922 unique four-code rows.
- G1: 0/9,922 on both L1/L2 columns.
- Stage2 export L3 collision: 0.1880669; raw three-code collision: 0.4768192.
- Target digest: `92fd7ab345bd6e2779d39a66b2dd2cc078561072b7f7e4c57311aa635200d9f7`.

## Stage 3

- 150 epochs, count-only, beam 20, seed 42.
- `n_eval = 24,772`; `Recall@10 = 0.0654368`; `NDCG@10 = 0.0511245`.
- Layer hits: L1 9,420; L2 2,716; L3 2,572; full 1,621.
- Phase-1 baseline full = 2,136; delta = **-515**; L1 is below the
  11,604 gate.

## Verdict

**NEGATIVE_VALID** with **V63_PREFIX_LEAK**. The CLCS candidate does not pass
the stage-one gate; no Stage4/R2/replay, no rerank or postprocess.
