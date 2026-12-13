# Issue #1154 check 1 - implementation and incremental validation

All commands use `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9`.

| step | command | log | exit |
|---|---|---|---|
| compile | `py_compile export_check.py train_rqvae.py v60_export.py half_split.py tests/test_v60f.py` | transcript | 0 |
| new regression | `pytest .../tests/test_v60f.py -q` | `.../tests/pytest_v60f.log` | 0 (7 passed) |
| candidate suite | `pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/tests -q` | `.../tests/pytest_all_v60f.log` | 0 (26 passed) |
| identity suite | `pytest tools/stage2_identity/tests -q` | `results/research/issue1154/pytest_stage2_identity.log` | 0 (13 passed) |
| real export probe | `check(TREE, v60e checkpoint, trainer SID, rewrite=False)` | `results/research/issue1154/export_probe/probe.json` | 0; `same_l1=1.0`, `differing_items=0` |
| offline precheck | `offline_precheck.py` | `results/research/issue1154/offline_precheck.log` | 0; `l1_equal=true`, `non_absorbable=0.808780`, `status=PASS` |

No Stage2/SID/Stage3/Stage4/R2 training was started.  The probe re-export is a
read-only CPU/GPU forward comparison against the frozen v60e checkpoint.

## Probe result

```json
{"same_l1": 1.0, "same_l3": 1.0, "differing_items": 0,
 "original_differing_items": 0, "rewritten_from_checkpoint": false,
 "tokens_match": true, "items": 9922}
```

The generic `model.get_indices` path on the same checkpoint was measured at
**1,057 L1 mismatches** and is rejected by `assert_frozen_l1`.
