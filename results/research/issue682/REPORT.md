# Issue #682 — CoST 将已唯一的三码原样交给冻结 Stage3

## 固定身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_cost3_rq/` |
| 修复前候选 | `8f668e64990d86a42dec09f2cd62ee5f60214853` |
| 配置 SHA-256 | `df0b40f487b8f17813729f52429fe86f20f1846e81eee0e860f00d2539929295` |
| Stage2 run / checkpoint | `stage2_ad0a13ffff0342b48bde4955838d8950` / `rqvae_best.pth` SHA-256 `9a5b87c98f95…` |
| 旧 4 列 SID | `item_sids.json` SHA-256 `10bc9a0f40cd…`(#531 记录同源) |
| 新 3 列 SID(修复后导出) | SHA-256 `8c6dc596e924…`(临时产物,哈希记录于此) |
| 冻结 Stage3 trainer | 快照 `9956a50d` / SHA-256 `a0780aa6…`(实测一致) |

## 修复

- 删除 `train_rqvae.py::_extend_collisions`(不再附加第四列伪码)。
- 新增 `_sid_rows`:校验行宽 = 码本层数、码值在共享 64 项表内、三码全量唯一后原样返回;重复三码时抛 `RuntimeError` 说明剩余数量,不补齐。
- 导出入口写出的 NPY/JSON 直接使用该三列矩阵。

## 实测对照

真实 checkpoint + 全量 9922 商品 + `get_indices(item_ids=arange)`:

| 检查 | 结果 |
|---|---|
| 新导出行宽 | 3 |
| 新导出与量化器三码逐项一致 | 0 行不一致 |
| 三码唯一性 | 9922/9922 |
| 码值范围 | 全在共享表 [0,64) |
| 旧入口行宽 | 4(附加伪码),第四列 ≥192 |
| 贪心三码冲突 | 贪心唯一组 3207,冲突行 6715;例 item 21 贪心 `[27,36,59]` 重复 15 次,重选为 `[27,36,55]` |
| 冻结 Stage3 读取(新) | `n_digit=3`;标签 `[28,42,43,66]` = 三码+1 `[28,42,43]` + EOS 66 |
| 冻结 Stage3 读取(旧) | `n_digit=4`;标签长度 5 = 四码+EOS |
| 三码反查商品 | 唯一 |
| 现存 4 列 SID 前三码与量化器 | 完全一致 |
| checkpoint 与 export manifest | 一致 |

## 回归

- CoST 树测试 13/13 通过(新增 4 个导出测试:三码原样、重复拒绝、越界拒绝、行宽拒绝),原有 Eq.(3)/(4)、共享码本与唯一三码、首窗口分配、STE 梯度全部通过。
- #657 CoST 对齐检查重跑:ALIGNED;整组审计 10/10 ALIGNED。
- 未启动完整 Stage2/Stage3;未改机制、超参或冻结 Stage3 快照。

## 证据

- `results/research/issue682/export_evidence.json`(全部检查 PASS 与哈希)。
- 检查器 `results/research/issue682/export_check.py`;旧路径函数仅在该检查器内保留作对照。
- 新增测试 `stage2_RQ-VAE/reproduce/TIGER_2018_cost3_rq/tests/test_export_sid.py`。
