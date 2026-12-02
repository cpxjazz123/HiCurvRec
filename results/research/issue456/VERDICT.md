# Issue #456 verdict

## Acceptance checklist

| Requirement | Result | Evidence |
|---|---|---|
| candidate copied from local graphcoord baseline | PASS | `stage2_RQ-VAE/TIGER_2018_graphtri_rq`; baseline `0e17b4c1abc8...`; `BASELINE.json`, `CANDIDATE_DIFF.patch` |
| K3 tau=1, P3 center tau=0, d<2 masked | PASS | `tests/test_triangle.py` 10 passed |
| full-graph degree cross-check and tau distribution | PASS | `results/research/issue456/tau_stats.json` |
| tau is not a pure degree proxy | PASS | within-bucket std > 0; degree-vs-tau bias test |
| zero eta matches baseline cost/tokens/SID | PASS | zero-eta forward and KMeans/export subprocess tests |
| nonzero eta changes first-level cost, finite | PASS | `test_nonzero_bias_changes_first_cost_and_keeps_gradients_finite` |
| encoder/codebook finite nonzero gradients | PASS | same test |
| masked samples and mass=0 codes produce zero bias | PASS | `test_masked_rows_and_zero_mass_codes_are_zero` |
| second/third Sinkhorn settings unchanged | PASS | `test_bias_does_not_touch_later_sinkhorn_settings`; zero-eta exact |
| four-rank DDP does not break | PASS | `results/research/issue456/ddp_smoke.txt`: `DDP_OK world=4 ...` |
| export clears bias | PASS | `test_trainer_refreshes_and_clears_the_first_level_bias`; trainer clears before `get_indices` |
| checkpoint can recover eta/tau/mask/bias fingerprint | PASS | `train_rqvae.py` checkpoint/head/summary fields `triangle_closure`; wiring test asserts them |
| no training/Stage3/baseline retraining | PASS | issue explicitly limits scope; no runs started |

Test command:
`/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphtri_rq/tests -q`
-> `42 passed in 24.85s` (`results/research/issue456/pytest.txt`).

## Closure checks (CLAUDE.md §6.4)

1. Production code implemented: **YES**.
2. Necessary tests actually executed: **YES** (42 passed; DDP smoke exit 0).
3. Required training completed: **N/A** — the issue says code acceptance only and
   does not authorize training; no run was started.
4. Infra boundary: **YES** — only the candidate tree and issue evidence changed;
   public `assets/`, `tools/`, and baselines were untouched.
5. Remaining executable task: **NO** within the issue's stated scope.

## Incomplete scientific question

No Recall claim is made. H1/H2 remain UNTESTED until a separately authorized
Stage2/Stage3 run. The implementation contract is complete.
