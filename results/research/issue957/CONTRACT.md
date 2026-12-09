# Issue #957 CONTRACT — graphffl 冻结欧氏基线单卡校准(3 次)

- issue: #957 `【图结构监督迭代】基线校准：graphffl 冻结欧氏基线单卡 global 4096 全链重跑 3 次，建立单卡参照`
- body sha256: `daa076a11e9db957f29ec7d10cd7b4ae494ee1878ac46de4e83f62c4e3ef59a3`
- INFRA_MODE: **FROZEN**。只跑实验,不改研究 Infra、不改机制/输入/target。

## 验收清单(机械可判)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | 三次 Stage2→Stage3 全链 | 3 次,同 seed 42,global 4096 | 2018 train/valid/test | `stage2_start`/`stage3_start` |
| C2 | 输入与 target 不变 | target sha == `35653c73…` | `results/research/issue498/motif_ffl_coords.npz` | sha256 |
| C3 | 守卫 | `L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE | `item_sids.json` | `l1_guard_capacity.py` |
| C4 | Stage3 | 150 epochs,beam 20,单卡,同轮 trace | 24,772 行 | `stage3_start` |
| C5 | Stage4/R2 | 三次 PASS + 上传 | Stage3 产物 | `stage4_audit`;`upload_stage3.py` |
| C6 | 参照 | `baseline_ref_single = max`;`S_single = max+30` | 三次 hits | 本目录 `CALIBRATION.json` |

## 判定

三次中最高值即 `baseline_ref_single(graphffl)`;后续 ffl 候选一律用 `S_single` 判定;四卡数字只披露。

## 修改范围

仅执行副本的梯度累积 plumbing(`ADAPTER_DIFF.diff`)+ 一个累积单测;`graphffl.py`、target、输入、模型不改。
