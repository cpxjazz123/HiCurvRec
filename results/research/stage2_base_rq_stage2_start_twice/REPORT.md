# TIGER_2018_base_rq 4-card repeated run

- Tree: `stage2_RQ-VAE/baseline/TIGER_2018_base_rq`
- Launcher: `stage2_start` at git commit `e29e54ed9ec5f2fb6db13f147326510d44ccf393`
- Protocol: 4 cards, per-rank batch 4096, 1000 epochs, seed 42, deterministic bootstrap enabled (`deterministic=true`, `nondeterministic_opt_out=false`)

| item | run 1 | run 2 | equal |
|---|---|---|---|
| run_id | `stage2_db096876c7ce4337a61e8b31f0aaecdc` | `stage2_44f3b441e874431c920aaeef9c9e64be` | — |
| status / exit | completed / 0 | completed / 0 | yes |
| `item_sids.json` sha256 | `779dc3014aaa6422f51802f75305a390095edb5c19d8bb7a61e41e307adf1092` | `779dc3014aaa6422f51802f75305a390095edb5c19d8bb7a61e41e307adf1092` | **yes** |
| `sids_for_hgrec.npy` sha256 | `df54209ab83a3da4304f0d0af762f6f61bdbfbee7e4ab76f90918a492758f536` | `df54209ab83a3da4304f0d0af762f6f61bdbfbee7e4ab76f90918a492758f536` | **yes** |
| checkpoint sha256 | `faeaef95e94adc2fa2141df208f56135d6585f6b4f56246c1f2876251f79efea` | `fa8336f8c648208272939b907e3b26f2ac6b610db2bbee963787d849cf242091` | no |
| epoch-loss sequence | identical | identical | **yes** |
| final collision | `0.10451521870590608` | `0.10451521870590608` | **yes** |
| export manifest | tokens_match=true, rewritten=false, differing=0 | tokens_match=true, rewritten=false, differing=0 | yes |

SID comparison: 9,922 / 9,922 rows identical in all four columns; 0 differing rows. SID is identical across the two 4-card `stage2_start` runs. Checkpoint bytes still differ.
