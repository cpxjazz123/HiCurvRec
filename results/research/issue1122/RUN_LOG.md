# Issue #1122 run log

## Issue and mode

- Issue: #1122 (open at start), title
  `【图结构监督迭代】【实跑】：recip v50 非零模曲率热核 pilot（锁定 62bbd5d839；单卡 Stage2/Stage3；COUNT_ONLY）`.
- Body SHA-256: recorded in `issue.json` / this run's commit.
- `INFRA_MODE = FROZEN`. Issue body authorizes one single-card Stage2/Stage3 run;
  it does **not** authorize public Infra changes.
- Training is required: the acceptance metric is Stage3 `test_R@10/layer_hits`,
  which cannot be recomputed from existing v50 artifacts.

## Frozen checklist

- C1: source tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v50_nonzeroheat_rq`,
  implementation lock `62bbd5d839`; target SHA `7a469de9...`, digest `2bb1a119...`,
  rank 32, valid 2,052.
- C2: single-card Stage2, micro-batch 1024 x grad accumulation 4 = global 4096,
  1000 epochs, seed 42, KMeans 42; exactly one run, no early stop.
- C3: export `item_sids.json`; record collision/occupancy/stage2 metrics;
  Stage2 directory unchanged after Stage3 (`changed=0`).
- C4: single-card Stage3, 150 epochs, seed 42, beam 20, `GENREC_COUNT_ONLY=1`;
  only `test_final.layer_hits`; no Stage4/R2/replay.
- C5: report n_eval, L1/L2/L3/full, first-loss, L2|L1, L3|L2,
  collision and occupancy. Main judgment `full > 2136` positive, `<= 2136` negative;
  mechanism expectation L1 > 11,604.
- C6: exactly one run; no multi-seed, no Stage4, no R2, no replay.
- C7: evidence committed/pushed; issue closed with result and commit SHA.

## Scope

- Candidate mechanism tree only; target under `results/research/issue1121/`.
- Public runtime/assets/Stage3 entry are only invoked, never modified.
- No old mechanism archived in this issue because #1122 is an authorized run of
  the already-created #1121 candidate, not a new mechanism design.

## Execution notes

- First Stage2 launch `stage2_1b0417647b2246e1bbb2845772e5d884` was stopped
  at epoch 412 before the frozen graph ramp (epoch 500), after confirming the
  observed `graph_loss=0` was the pre-ramp configuration. It produced no SID or
  evaluation and is not used. The one complete run is
  `stage2_1e9b85fe23754e74823ed5765d59335c`.
- Official Stage2: exit 0, 1000 epochs; graph loss active 501-1000.
- Official Stage3: finished 150/150, COUNT_ONLY; `n_eval=24772`,
  `full=1643`, `recall@10=0.0663249`.
- Stage2 manifest recheck after Stage3: exit 0, 46 files OK (`changed=0`).
- No Stage4/R2/replay/multi-seed/tuning.
