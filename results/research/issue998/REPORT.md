# Issue #998 FlexCode 全量重跑报告

日期:2026-12-10。ARM `TIGER_2018_flexcode_rq`;锁定提交 `10a204522eaa`;`train_config.json` SHA-256 **`3288fc1c076d26deb36c911ea81e82fc59c3b0aa97c371447239d17b99179ce5`**(字节未变,`EPOCHS=80` 仍是 #980 的诊断预算)。未做 Stage4/R2。

## 1. 运行期 1000-epoch 覆盖(#981 先例)

- 新增 `config/formal_epochs.json`(`{"epochs": 1000}`),作为唯一预算声明;`train_config.json` 与机制常数不变。
- 框架侧接线:`tools/issue252/run_workspace.py` 的冻结执行入口读取 `GENREC_STAGE2_EPOCHS` 并设置 `t.EPOCHS`;`tools/genrec-mcp/server.py` 仅在该声明存在且 `>=1000` 时注入该环境变量,完成谓词也使用声明预算。
- `train_start` 实测:`epochs=1000`,`config_sha256=3288fc1c076d…`;最终 metrics 最后一行 `epoch=1000`。

## 2. 入口与框架修复(均有回归测试)

- **入口**:新增 `scripts/run_stage2_formal.py`(import trainer 后调用 `main()`,声明 `SINGLE_GPU_ENV` 与 `DETERMINISM_NO_BATCH_CAPTURE`);MCP 入口判决由"无入口"转为接受。
- **单卡契约**:worker 改为读取"被接受的入口"声明,而不是硬编码 `train_rqvae.py`。
- **确定性门禁**:FlexCode 不经 DataLoader,`first_batch_sha` 不存在;仅声明的入口允许该捕获为 N/A,`init_sha`/`epoch_loss_sha`/`sid_sha` 必须一致。门禁结果:`passed`,`no_batch_capture=true`,`compare={first_batch_sha:null, init_sha:true, epoch_loss_sha:true, sid_sha:true}`。
- **完成谓词**:使用声明的 1000 epoch,而不是固定值(两者相同,但接线已测)。
- **导出检查**:允许模型自己声明的兼容别名(仅 `semantic_aliases()` 的键);并按 `get_indices` 签名从 trainer 加载协同嵌入与流行度、用 checkpoint 的 `input_stats` 标准化语义输入。`tokens_match=true`,`original_differing_items=0`,未触发 rewrite。

测试:PRQ 无关;本 Issue 涉及 —— `tools/genrec-mcp/tests/test_determinism_gate.py` 17 passed、`tools/research/stage2/tests/test_export_check_aliases.py` + `test_export_check_inputs.py` 6 passed、`tools/research/stage2/tests/test_sid_quality_*` 8 passed、FlexCode 树测试 7 passed。

## 3. Stage2(1000 epoch,单卡)

- run `stage2_628b6a6355ce4a3295a17163a4fdc35f`;`status=completed`,`exit_code=0`。
- SID SHA-256 **`2e1aa077cc7f92b51faace5af41f2555c536767b9c5079ecca7e4a4fb061a7fe`**;checkpoint SHA-256 `59b127625ee2cb4ddf39961b3ceb15451e2de57d19a830d4bbd9473c882347bd`。
- 重载差异:**0/9,922**;export manifest `tokens_match=true`。
- 混合 SID:collision **0.046866**(9,457/9,922);占用 `[256,256,254]`。
- 两分支逐层占用 / `K_eff`:
  - 语义:243/252/256;`K_eff` 51.89/29.68/22.11;perplexity 169.60/200.51/232.72。
  - 协同:256/256/256;`K_eff` 26.53/17.24/16.54;perplexity 231.46/247.62/244.13。
- `g` 分布:min 0.18243,max 0.95128,mean 0.60260;直方图 `[0,9,47,306,1689,2915,2811,1630,477,38]`。
- 预算拆分:`L_CF=0/1/2/3` 计数 **130/6,841/2,951/0**;`L_SEM=3/2/1/0` 计数 **130/6,841/2,951/0**;token 顺序 **CF 前缀 + SEM 前缀**。
- 完整诊断:`results/research/issue998/formal_diagnostics.json`。

## 4. Stage3(冻结协议)

- 日志 `results/stage3_T5Train/TIGER_2018_flexcode_rq/logs/Amazon_2018_Instruments/Dec-10-2026_05-33-14`。
- 单卡、batch 1024/infer 512、150 epoch、seed 42、beam 20;`n_eval=24,772`;checkpoint SHA `78a55cca9b01…`;SID SHA `2e1aa077…`。
- SID 质量门禁:collision 0.0469 < 0.40 通过;quant_error 14.523 / effective_rank 5.64 仅诊断(标准化输入下 quant_error 超出论文带,记录告警,不作门槛)。

| 指标 | 新值 | legacy | Δ vs legacy | Δ vs 基线 0.0704 |
|---|---:|---:|---:|---:|
| test_R@10 | **0.066285** | 0.075085 | **-0.008800** | **-0.004115** |
| test_R@5 | 0.056031 | — | — | — |
| test_NDCG@5 | 0.049133 | — | — | — |
| test_NDCG@10 | 0.052434 | — | — | — |

判定:**低于**确定性单卡基线 `0.0704`(-0.004115),也低于 legacy `0.075085`(-0.008800);如实记录为负结果。

## 5. 边界

- 未改 `flexcode.py`/机制公式/损失/超参/PCA/码本/seed,`train_config.json` 字节不变;唯一预算偏差是显式声明的运行期 1000 epoch。
- 未做 Stage4、未做 R2、未写额外审计/归档产物;单次正式重跑。
