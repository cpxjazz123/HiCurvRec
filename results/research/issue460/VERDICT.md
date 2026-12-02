# Issue #460 verdict

## Acceptance checklist

| Requirement | Result | Evidence |
|---|---|---|
| P4/K4/K1,3/isolated core numbers | PASS | `tests/test_graphcore.py` |
| role formula and degree<2 mask | PASS | same |
| c(u)/role/mask/Spearman/degree buckets | PASS | `results/research/issue460/role_stats.json` |
| role is not a pure degree proxy | PASS | within-degree nonzero std; rolebar control difference 41.5606 |
| zero eta L2/tokens/SID equals baseline | PASS | zero-eta forward/KMeans subprocess test |
| nonzero eta changes L2 hard choice | PASS | `test_nonzero_bias_changes_l2...` with forced eta |
| encoder and L2 codebook finite nonzero gradients | PASS | same |
| masked/zero-mass no NaN | PASS | `test_mask_and_zero_mass_do_not_create_nan` |
| L1/L3 mechanism paths untouched | PASS | L1 token exact; L3 token exact on constructed batch; no L1/L3 bias config |
| export statistics from unbiased path | PASS | `clear_role_prior()` then `export_statistics`/assertions |
| four-rank DDP smoke | PASS | `ddp_smoke.txt`: exit 0, `DDP_OK world=4` |
| KMeans random_state=42 | PASS | `test_trainer_wiring.py`, source |
| no training/replay/baseline retrain | PASS | no run started |

Test command:
`/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphcore_rq/tests -q`
-> `40 passed in 16.61s` (`pytest.txt`).

## Closure checks (CLAUDE.md §6.4)

1. Production code implemented: **YES**.
2. Necessary tests executed: **YES** (40 passed; DDP exit 0).
3. Required training: **N/A** — issue says code acceptance only; no Stage2/Stage3.
4. Infra boundary: **YES** — candidate/tests/evidence only; baseline/assets untouched.
5. Remaining executable task: **NO** within the issue scope.

## Scope note

This issue does not claim L2 or Recall improvement. The L2 bias can cascade into
L3 through the residual; the tested batch keeps L1/L3 tokens equal, while the
implementation leaves their assignment paths without a bias term.
