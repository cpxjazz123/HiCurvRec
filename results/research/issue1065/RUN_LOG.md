# Issue #1065 run log — v27 recip pilot

## Mode

`INFRA_MODE = FROZEN`; one single-card v27 recip pilot only. No other motif,
Stage4/R2, replay, second seed, or repeated run.

## Acceptance checklist

| id | requirement | check |
|---|---|---|
| C1 | v27 tree only; locked 348fdf3e1; model 4/4 | tree manifest / git diff |
| C2 | Stage2 single card, 1024×4=4096, 1000 epochs, seed 42 | run config/logs |
| C3 | SID SHA, 3-level collision, occupancy, P/N/C, L1/L3 signal, local/long | `STAGE2_EVIDENCE.json` |
| C4 | Stage3 single card, 1024, 150 epochs, seed 42, beam 20, same-run trace | `STAGE3_EVIDENCE.json` |
| C5 | test_final L1/L2/L3/full, conditionals, collision/occupancy | evidence + trace |
| C6 | compare Phase 1 2,136 / v26 2,072; positive only if full >2,136 and L3|L2 recovers | `VERDICT.md` |
| C7 | negative stops; no other motifs/Stage4/R2/replay/second seed | logs + verdict |

## Start

- HEAD/implementation: `348fdf3e1`; candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_v27_l3refine_rq`.
- No pre-run smoke or determinism gate (issue instruction).

## Stage3 final

- `test_final`: R@10 `0.07686097206523494`, R@5 `0.06450831584046504`, NDCG@10 `0.06008739746191425`.
- Layer hits: L1 11,717; L2 3,904; L3 2,538; full 1,904.
- Conditional: L2|L1 0.33319; L3|L2 0.65010.
- Trace: 24,772 rows; `rank_mismatches=0`; same-run beam.
- Negative: full -232 vs Phase 1, L3|L2 still -0.097 vs Phase 1; stop branch executed.
- Manual SID layer record verified: PASS.
