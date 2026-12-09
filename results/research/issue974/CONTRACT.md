# Issue #974 CONTRACT — graphffl K_geo v40 单卡全链(global 4096)

- issue: #974,body sha256 `33343493bf61d52b27b3582a9f792293c21beae685d4b0e1c245a713e0f5c202`
- 锁定机制 SHA:`4ecb8f194cc2`;只允许梯度累积 plumbing,不改核心机制/`model/*.py`/核公式。
- INFRA_MODE: FROZEN。

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | Stage2 单卡 1024×4 | global 4096,1000 epochs,seed 42 | `stage2_start` |
| C2 | SID 准入 | `allow=true`(collision < 0.4) | `sid_quality.py` |
| C3 | 容量守卫 | 规范定义 → COLLAPSE/OK | `l1_guard_capacity.py` |
| C4 | Stage3 单卡 | 150 epochs,beam 20,同轮 trace | `stage3_start` |
| C5 | Stage4/R2 | PASS + 上传 | `stage4_audit`;`upload_stage3.py` |
| C6 | 判定 | `≥2079` 达标;`2049–2079` 部分;`<2049` 负 | 24,772 行 |

## 修改范围

- trainer 增加 `GLOBAL_BATCH_SIZE=4096` + 累积函数 + 窗口末步更新(`ADAPTER_DIFF.diff`);
- 新增 `target_identity.json`(Stage4 目标声明)与累积单测;核心模块/target 未改。
