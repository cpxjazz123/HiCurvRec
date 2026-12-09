# Issue #964 CONTRACT — graphffl K_geo v37 单卡全链(global 4096)

- issue: #964,body sha256 `9f24498865ef617077f72f4ba01608e5c4e1deac166be53347a527511a6f91c7`
- 锁定机制 SHA:`24b1703a33ee`;仅允许加梯度累积 plumbing,不改核心机制/`model/*.py`/核公式。
- INFRA_MODE: FROZEN;未改 `tools/`、`stage3_T5Train/`、`assets/`。

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | Stage2 单卡 1024×4 | global 4096,1000 epochs,seed 42 | `stage2_start` |
| C2 | SID 准入 | `allow=true`(collision < 0.4;quant/rank 诊断) | `sid_quality.py` |
| C3 | 容量守卫 | `L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE | `l1_guard_capacity.py` |
| C4 | Stage3 单卡 | 150 epochs,beam 20,同轮 trace | `stage3_start` |
| C5 | Stage4/R2 | PASS + 上传 | `stage4_audit`;`upload_stage3.py` |
| C6 | 判定 | `≥2079` 达标;`2049–2079` 部分;`<2049` 负 | 24,772 行 |

## 修改范围

- v37 trainer 增加 `GLOBAL_BATCH_SIZE=4096` + 累积函数 + 每个累积窗口末步更新(`ADAPTER_DIFF.diff`);
- 新增 `target_identity.json`(Stage4 目标声明)与累积单测;核心模块与 target 未改。
