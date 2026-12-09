# Issue #989: Stage3 acceleration vs determinism (Phase A)

Single card, `TIGER_2018_base_rq_singlecard_calib_rq` SID
(`sha256 900f98ce...`). No 150-epoch run, no Stage4/R2, no `model/*.py` change.
Runners: `phase_a_runner.py` (training), `phase_bc_runner.py` (test-only, same
SID + checkpoint `704c4d96...`, `NUM_EPOCHS=0`, `TEST_ONLY_CKPT`).

## 0. Baseline and A (2x10 epoch, seed 42, NO_EVAL/SKIP_TEST)

| Candidate | epoch-loss | init | checkpoint | sid | s/epoch | 150-epoch est. |
|---|---|---|---|---|---|---|
| Baseline: deterministic, compile=False | 2/2 equal | 2/2 equal | 2/2 equal | equal | 17.35 | 43.4 min |
| A: strict + compile=True, mode default | 2/2 equal | 2/2 equal | 2/2 equal | equal | 18.63 cold / 15.62 warm | 39.1 min warm |

A is **reproducible** (all four hashes across its two runs) but a **different
numerical path** from the baseline: init and sid are equal, epoch-loss and
checkpoint differ. Per the issue it cannot replace or be compared with the
existing baseline; it would need a baseline rebuild.
Raw: `phase_a/*/run.json`, `PHASE_A_SUMMARY.json`.

## 1. B: inference/beam compile

`HG_Rec.model`'s encoder/decoder/lm_head were wrapped with
`torch.compile(mode="default", dynamic=False)` for the test only; training
skipped (`NUM_EPOCHS=0`). Same checkpoint and SID as the eager reference.

| Mode | n_eval | R@5 | R@10 | NDCG@5 | NDCG@10 | wall |
|---|---|---|---|---|---|---|
| eager | 24,772 | 0.0603908 | 0.0727031 | 0.0520101 | 0.0559547 | 14.9 s |
| inference compile | 24,772 | 0.0605522 | 0.0727031 | 0.0521160 | 0.0560028 | 159.4 s |

R@10 is identical, but R@5 and both NDCG values differ, so B is **not
metric-identical**; it is also 10.7x slower because compile re-specialises the
changing decoder shapes. Rejected.

## 2. C: infer batch 1024

`SINGLE_GPU_INFER_SIZE=1024` on the same checkpoint/SID:

| Mode | n_eval | R@5 | R@10 | NDCG@5 | NDCG@10 | wall |
|---|---|---|---|---|---|---|
| eager 512 | 24,772 | 0.0603908 | 0.0727031 | 0.0520101 | 0.0559547 | 14.9 s |
| batch 1024 | 24,772 | 0.0603908 | 0.0727031 | 0.0520101 | 0.0559547 | 13.8 s |

All metrics are **bit-identical**; wall drops by 1.17 s (~8% of the test-only
process including model/data setup). Optional, memory permitting; the default
stays 512 per the issue's no-protocol-change boundary.
Raw: `phase_bc/*/run.json`, `PHASE_BC_SUMMARY.json`.

## 3. D: data pipeline cache

Optional and not run; training is the 17 s/epoch cost and the test-only path
already builds its loaders once. No floating-point change would be involved.

## Recommendation

| Candidate | Verdict |
|---|---|
| Training compile (A) | Reproducible but different numerical path; no reliable speedup (warm ~10% at best, cold slower). Not default; would need a new baseline. |
| Inference compile (B) | Reject: metrics differ and 10.7x slower. |
| Infer batch 1024 (C) | Optional only: metrics bit-identical, ~8% test wall saving, more memory. Default stays 512. |
| Data cache (D) | Not run; optional. |

Production default remains deterministic, `compile=False`, infer batch 512.
