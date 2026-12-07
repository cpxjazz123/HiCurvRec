## Issue #793 完成：AdaSID 对齐版正式 Stage2 + Stage3

固定身份未改：ARM `stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq`，candidate `a6a8ad7b…`，实现 `57d75ad7…`，配置 SHA-256 `00ed04f4…`。

### Stage2

- Run ID：`stage2_07d47d29ef1d47b8b6db663e7783eb67`
- 1000 epochs，global batch 4096，seed 42，单卡 transcription。
- 三码碰撞率：`0.181515823422697`（8,121 / 9,922 raw unique，低于 0.4 入场线，无需 waiver）。
- 逐层占用：L1 67/256（max share 0.08637，entropy 5.3155）；L2 217/256（0.02056，7.5052）；L3 256/256（0.00655，7.9662）。
- Checkpoint SHA-256：`f8ef8e035fd56e372b1e71c28972e33236e35ebf6190614866ad3a1c32d3e56c`
- SID npy SHA-256：`c3cbba21b5c37ce2eaca94b65c12377fce9d1263f8eab1e00424feb98f109d82`
- `item_sids.json` SHA-256：`9bee2c3f3eb2f4ca61b1ac1785237d0ac4a24f36d38018566b61b8b62db8b353`
- 重载一致性：`differing_items=0`（trainer 的 `float32_matmul_precision=high` TF32 口径；默认 highest 口径的 31 个近 tie 码差异已记录，不改机制）。
- 机制诊断按 Issue 保留：全程 `adasid_l_col=0`，`gate_mean` 约 0.97→0.945，语义门控几乎放松全部 pair，碰撞项未激活；不修改、不重跑。
- 分层指标记录：`results/stage2_RQ-VAE/TIGER_2018_adasid_rq/stage2_metrics/9bee2c3f3eb2f4ca61b1ac1785237d0ac4a24f36d38018566b61b8b62db8b353.json`

### Stage3

- 冻结 trainer SHA-256 `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`，`world_size=1`、batch 4096、infer 512、150 epochs、seed 42、beam 20。
- 第一次 generation `Dec-07-2026_13-02-05` 在 150 epochs 后、final test 前因运行期间新增 `archive_binding.json` 触发 provenance 校验失败；无 `test_final.json`，该次作废并保留 `STAGE3.log`。
- 正式 generation：`Dec-07-2026_13-28-25`（输入稳定后重跑 150 epochs，final test 完成）。
- `test_R@5 = 0.06705150976909414`
- `test_R@10 = 0.07988858388503149`（> 0.065，通过采纳线）
- `test_NDCG@5 = 0.05840278471088265`
- `test_NDCG@10 = 0.06255362489777332`
- `n_eval = 24772`

### 归档与审计

- Stage4 audit：`PASS`，`archive_ready=true`；报告 `results/research/stage4/audits/audit_20261207T030052Z.json`。
- R2：`r2:genrec/412/`，六件套齐全；key `TIGER_2018_adasid_rq/9bee2c3f3eb2@Amazon_2018_Instruments__Dec-07-2026_13-28-25`。
- `decode_trace.npz` SHA-256 `30a312c4…`，逐样本 `rank_mismatches=0`；派生表 `decode_trace_table.csv` SHA-256 `0df8ffd5…`。
- 冻结 #424 trainer 早于 Stage4 的 `stage3_checkpoint_sha256` 字段与 shard writer；`finalize_stage3_trace.py` 仅从已复现的 merged replay 派生 rank0 shard/identity/manifest，并写入 checkpoint 直接哈希，未改任何指标或排名。
- 完整记录：`results/research/issue793/REPORT.md`、`STAGE2.json`、`STAGE3.json`、`STAGE3_RETRY.log`、`DECODE_TRACE.log`。

按 Issue §4 完成条件，记录并归档后关闭。
