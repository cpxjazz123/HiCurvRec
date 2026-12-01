# Issue #382 VERDICT

## Stage2

- run `stage2_6e43a121a25f4766bbd3024a924c4309`, four-card DDP, 1024/rank, global 4096, 1000 epochs, seed 42, 50.4 s.
- SID sha256 `c30dcaa5c4d538316334ba8c8018952221077b4d960b2ba8c4e1c4c8d4beb710`; collision 0.036989.
- occupancy L1/L2/L3 247/256/256; max bucket 231/209/97; coverage 0.999093.
- both heads persisted; `HEADS_VERIFY.json` PASS (final loss 0.138247, inter 0.111743; max diff <1e-5).

## Acceptance

| id | result |
|---|---|
| C1 final 32-d readout | PASS |
| C2 intermediate 16-d readout | PASS |
| C3 `z+stopgrad(q1+q2-z)` / same indices | PASS (`intermediate_sum` max gap <1e-6) |
| C4 same mask/Huber; 0.015+0.005 ramp | PASS (tests + train_start) |
| C5 swap isolation | PASS (`MODULE_CHECKS.json`) |
| C6 both heads/encoder gradients and rank averaging | PASS (module checks + DDP smoke) |
| C7 zero weight/persist/reload/occupancy | PASS (`HEADS_VERIFY.json`, metrics) |

## Stage3

Four-card generation `Dec-01-2026_16-28-25` (150 epochs, seed 42, batch 1024/rank, global 4096):

| metric | value |
|---|---:|
| test_R@10 | 0.1017277571451639 |
| test_R@5 | 0.08404650411755207 |
| test_ndcg@10 | 0.07584299480691363 |
| n_eval | 24,772 |

`decode_trace.npz` was produced by the actual test beam (`rank_mismatches = 0`). R2 archive **164** contains
the five required pieces.

Comparison: GraphCoord 0.102939, beh 0.103585, base 0.084491, hop2diff 0.079525. The intermediate L1/L2
readout did **not** improve over GraphCoord (Δ = -0.00121); it is above base and hop2diff, below beh. The
implementation acceptance passes, but the hypothesis that the L2 intermediate target recovers the
beh-only hits is not supported by this single frozen run. Next iteration should keep this as a negative
result rather than tune the fixed 0.015/0.005 split.
