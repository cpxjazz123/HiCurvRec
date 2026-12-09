# Issue #989 Phase A: Stage3 acceleration vs determinism

Single card, `TIGER_2018_base_rq_singlecard_calib_rq` SID, 10 epochs,
`NO_EVAL=True`, `SKIP_TEST=True`, seed 42. Each run is a fresh process; the
runner is `phase_a_runner.py`. No 150-epoch run, no Stage4/R2, no `model/*.py`
change.

## Matrix

| Candidate | Runs | epoch-loss bitwise | init bitwise | checkpoint bitwise | s/epoch | 150-epoch est. |
|---|---|---|---|---|---|---|
| Baseline: deterministic, `compile=False` | 2 | yes | recorded once (r2), matches compile init | yes | 17.18 | 42.9 min |
| A: deterministic strict + `compile=True`, mode `default` | 2 | yes | yes | yes | 18.63 (cold) / 15.62 (warm) | ~39-47 min |
| B: inference/beam compile | not implemented | - | - | - | - | - |
| C: infer batch 768/1024 | not rerun | - | - | - | - | - |

Raw: `phase_a/*/run.json`, `PHASE_A_SUMMARY.json`.

### Baseline

- Two runs: `epoch_loss_sha = 42164184...`, `checkpoint_sha = f9c5504b...`,
  both identical; `init_sha = 64c6e591...` recorded in run 2.
- The initial-parameter hash is generated on the first `zero_grad` (before any
  update), so it is the model's initial state; it matches the compile runs'
  init hash, i.e. the model initialisation is seed-stable across modes.

### A: training compile while strict

To keep `compile=True` under strict determinism, the runner leaves
`GENREC_DETERMINISTIC` unset (the trainer's deterministic branch forces
`compile=False`), sets `FAST=False`, `COMPILE=True`, `COMPILE_MODE="default"`,
and applies the same strict flags itself; the persistent inductor/triton caches
are the trainer's fixed ones.

- A is **reproducible**: two runs give identical epoch-loss, init and checkpoint
  hashes.
- A is a **different numerical path** from the baseline: init is equal, but
  epoch-loss (`30d87aed...`) and checkpoint (`ddcaa498...`) differ. Per the
  issue, A cannot replace the existing baseline or be compared to it without
  rebuilding the baseline.
- Speed: 18.63 s/epoch cold (compile warmup), 15.62 s/epoch warm; no reliable
  gain over the 17.18 s/epoch eager baseline. The issue's 6.65 s/epoch figure
  belongs to `FAST=True` (non-deterministic), which cannot be used for a
  deterministic comparison.

### B: inference/beam compile

There is no inference-compile path in the frozen trainer: `torch.compile` is
applied to the training model only and the log states "evaluation remains
uncompiled" (`stage3_T5Train/train_HG-Rec.py:1188`). Adding it would change the
frozen test protocol, so it is **unsupported in this issue** and not enabled.

### C: inference batch

`SINGLE_GPU_INFER_SIZE = 512` already records the 1024 experiment: 13.6 s/it x
57 against 6.75 s/it x 113 at 512 (same total) and was rolled back. No metric
benefit is expected; it was not rerun because that needs a full test cycle and
would not change the conclusion. Keep 512.

### D: data pipeline cache

Optional and not run; no floating-point path change would be involved, but the
measured per-epoch cost is dominated by the training step (training is 17 s/epoch,
data pipeline was not the bottleneck in the 10-epoch runs).

## Recommendation

- Keep the production default: deterministic, `compile=False`.
- Do **not** enable training compile by default: it is reproducible but changes
  the numerical path and shows no reliable speedup in the strict mode.
- Do **not** add inference compile (protocol change).
- Keep inference batch 512.
- If a faster deterministic path is required, the next candidate is a separate
  baseline rebuild with compile accepted as "reproducible but different", not a
  drop-in replacement.

## Boundaries

No 150-epoch Stage3, no Stage4/R2, no mechanism/hyperparameter/protocol change,
`model/*.py` zero diff.
