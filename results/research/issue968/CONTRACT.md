# Issue #968 CONTRACT — graphffl K_geo v38 单卡全链(global 4096)

- issue: #968,body sha256 `04309a70595fa90145858a228ae0b60be9a2c5f5050e9f0d9e62667109781fd3`
- 锁定机制 SHA:`da6e3f5c93dd`;只允许梯度累积 plumbing,不改核心机制/`model/*.py`/核公式/L2 公式。
- INFRA_MODE: FROZEN。

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | Stage2 单卡 1024×4 | global 4096,1000 epochs,seed 42 | `stage2_start` |
| C2 | SID 准入 | `allow=true`(collision < 0.4) | `sid_quality.py` |
| C3 | 容量守卫 | 规范定义 `L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE | `l1_guard_capacity.py` |
| C4 | Stage3 单卡 | 150 epochs,beam 20,同轮 trace | `stage3_start` |
| C5 | Stage4/R2 | PASS + 上传 | `stage4_audit`;`upload_stage3.py` |
| C6 | 判定 | `≥2079` 达标;`2049–2079` 部分;`<2049` 负 | 24,772 行 |

## 修改范围

- trainer 增加 `GLOBAL_BATCH_SIZE=4096` + 累积函数 + 窗口末步更新(照 #964 `ADAPTER_DIFF`);
- 新增 `target_identity.json`(Stage4 目标声明)与累积单测;
- 修正 `test_l1_guard_capacity.py` 为规范容量归一化定义(测试语义修正,不影响训练)。
- 核心机制/target/L2 公式未改。
