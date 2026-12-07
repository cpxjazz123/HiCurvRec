# Issue #818 contract (authorized run; mechanism frozen)

Arm: `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq`.
Locked implementation: `c6efe6e8d4` (code commit `7c4aff4745`).
Infra mode: **FROZEN** — the issue authorizes the frozen pipeline only.

## Frozen inputs

| item | value |
|---|---|
| target | `results/research/issue815/graphrecip_geokernel_v18_coords.npz` sha256 `76d36667222d73f79f7d782993f9f693085b7cb640547d43e2d0f13f4e50e03b` |
| identity | `results/research/issue815/graphrecip_geokernel_v18_identity.json` |
| calibration | `results/research/issue729/motif_recip_mixed_coords.npz` sha256 `901f4a83…` |
| model files | `model/{__init__,layers,model,utils}.py` byte-identical to copy source |

## Frozen protocol

- Stage2: 4 GPU DDP, `world_size=4`, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42,
  KMeans `random_state=42`, no early stop.
- Stage3: 4-card DDP, per-rank 1024 (global 4096), 150 epochs, seed 42, beam 20,
  `NO_EVAL=True`, `SKIP_TEST=False`, in-test trace (`RECORD_DECODE_TRACE=True`),
  `rank_mismatches=0`.
- No tuning, no multi-seed, no ablation.

## Falsifiable predictions

| prediction | decision |
|---|---|
| C2 kernel audit | recomputed kernel distribution equals the frozen issue-815 identity (`max_abs_drift = 0.0`) |
| C3 gate | `sid_quality.allow = true` (collision `< 0.40`) |
| C6 primary | `test_R@10 > 0.065` (issue #25 final-adoption criterion) |
| C6 reference | paired `hits@10` vs #719 mean `2,234.33`; H7 predicts recovery from v17 `2,120` toward v16 `2,234` / v9 `2,266` |

## Failure handling

Metric outcomes are valid experimental results; a negative result closes the issue with a
negative VERDICT, not a rerun. Implementation/infra faults go back to the affected step or
§6.1 of the skill; the mechanism is never modified.
