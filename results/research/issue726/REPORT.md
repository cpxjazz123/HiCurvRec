# Issue #726：HG-Rec 对齐版完整 Stage2/Stage3

## 固定身份

- ARM：`TIGER_2018_hgrec3_rq`
- 源码生产提交：`fee9ff0a60a95c60c7a7d33777543329a1c65583`
- 源码 digest：`916404183f4a6e67e3a6db65d159485bdf3c0dee0c432db89be53a618237684f`
- 配置：`f8801a54d0af270c36c0da8931664c83f40865d04170940f4a90915008f88729`
- 对齐证据：`0fb44a4a045b7980db7694bc6307b373c587e91c`

## Stage2

- run ID：`stage2_ad0e12d4c2114e5ca88dc98f63b241d9`
- 运行：单卡 CUDA，`BATCH_SIZE_PER_RANK=4096`，global batch 4096，`EPOCHS=1000`，seed 42；完成 1000/1000。
- 最终 checkpoint：`87c4dd0566bd8f5126b7597845733fb624a4d9ca5529f6be12963de1af8841dc`
- `item_sids.json`：`663fe1b9e4dd6ef3b1a4c50fd3cd92215f85569061cedf670e41044e4091ee27`
- `sids_for_hgrec.npy`：`e18087594b953796bac9f5ea0af4a4ec10f5c33bf1168069f01327c2f45e2dca`
- SID：9922 行 × 4 列；三列原始 SID 范围 `<64/<128/<256`，逐层占用 `64/128/256`；三码唯一 8032/9922，碰撞率 `0.19048578915541226`；扩展后 9922/9922 唯一。
- 独立重载：`load_state_dict` 后在全部 9922 个商品上重算前三级 token，与导出 SID 前三级逐位相等；重算数组 SHA-256 `39b0c7466ad39f57fdb189eff9f42a604676a2f051fbc2b94b866954b796dea6`。
- 完成收据：`result/completion_receipt.json`，`status=completed`、`exit_code=0`、`last_epoch=1000`。

## Stage3

- 固定快照：`9956a50d6d8dc8f9af4ec979250c6e892f02f33e`；trainer SHA-256 `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`，beam 模块 SHA-256 `22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6`。
- 通过 `results/research/issue726/run_frozen_stage3.py` 物化快照并运行；单卡 `world_size=1`、train batch 4096、infer batch 512、150 epochs、beam 20、seed 42。
- generation：`Dec-06-2026_13-19-03`；输入 SID SHA-256 `663fe1b9e4dd6ef3b1a4c50fd3cd92215f85569061cedf670e41044e4091ee27`。
- 结果：`n_eval=24772`，Recall@5 `0.0700387534312934`，**Recall@10 `0.08376392701437106`**，NDCG@5 `0.0605416509606932`，NDCG@10 `0.06497335315302678`；完成 150/150，world_size=1。
- Stage3 checkpoint：`results/stage3_T5Train/TIGER_2018_hgrec3_rq/ckpt/Amazon_2018_Instruments/Dec-06-2026_13-19-03/HG_Rec_best.pth`，SHA-256 `6e248d1ef0f963d54fc9e27e627fc197d03f072a40d132ce01a09fced89cd7b2`。
- `test_final.json` SHA-256 `fac7408b1b88cc51fc8b8e4616c9df11d07cdf710cd7e460946c506fa2d2d4c1`；trainer 记录 SHA `a0780aa6…`。
- 固定快照的 T5 配置字段仍写 `codebook_size=[256,256,256,1]`；实际输入 SID 是本次 `[64,128,256]` Stage2 导出的 9922×4 表（前三列范围 `<64/<128/<256`）。该字段是冻结 T5 配置的旧值，不影响本次 SID 输入，已按实际结果记录。
- 三码碰撞率 `0.19048578915541226` < 0.4 准入线，无越闸。

未修改 `#436` 的 `TIGER_2018_hgrec2_rq` 历史版；未调参、未提分。
