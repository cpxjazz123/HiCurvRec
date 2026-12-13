# Stage2 v60e result

| item | value |
|---|---|
| run_id | `stage2_87a13b832eca4cce953802efa8f08898` |
| status / exit | completed / 0 |
| epochs | 1000 |
| source commit | `bdd0299653` (logging-only fix over locked `8b17b75e5d`) |
| source file SHA | `486e7791d5...` |
| SID SHA | `dc17d011211f543aa3ade5ef1b504ade65dde4bb9c5352b93f76c0e5ef357ad7` |
| checkpoint SHA | `8ab810a62015984a65d27ebafd0f429feb2c4c857164e7ecff87b70655d08065` |
| collision | 0.069744 |
| unique triples | 9,230 / 9,922 |
| L1/L2/L3 unique | 248 / 256 / 256 |
| L1/L2/L3 max bucket | 127 / 230 / 88 |
| collapse min | 0.911995 (epoch 661) |
| collapse final | 0.914736 (epoch 1000) |
| COLLAPSE | no |

The run log reports `world_size=1` and `batch_size_per_rank=4096`
(global 4096); the receipt's `world_size=4` field is inconsistent with the
actual single-card log. The issue's `1024×4` wording is not implemented by the
locked trainer; recorded as a protocol deviation.
