# Issue #728：R3-VAE 对齐版完整 Stage2/Stage3

## 固定身份

- ARM：`TIGER_2018_r3_rq`
- 源码生产提交：`d6dbeb7fd8c26f06c39101cff403f6cb282d2ef3`
- 源码 digest：`8db817e20d20a85c1d9107680484104af62c964027b269dd7202a77858cb06b7`
- 配置：内嵌于 `train_rqvae.py:83-104`；`CODEBOOK_SIZE=(256,256,256)`、`CODEBOOK_DIM=32`、`BATCH_SIZE_PER_RANK=4096`、`EPOCHS=1000`、`BETA=0.25`、`LAMBDA_METRIC=0.01`、`TOP_K=4`、seed 42。
- 对齐证据：`0910ad188d77a01b870a3a1ee393efabedf982ea`。

## Stage2

- run ID：`stage2_5fc4337d1e034160918565f7581e64ad`
- 单卡 CUDA、global batch 4096、1000/1000 epoch；完成收据 `status=completed`、`exit_code=0`。
- 原始导出：`sids_for_hgrec.npy` SHA-256 `2068bfaac61614552d4abd08506b8e909ca90e58e1b9ea62ea940f0645e402ae`；原始 `item_sids.json` SHA `23f0b85f2d8b2b71e6fadb793ed902c6730ea2b1cd0f4b6606d5edb07390677f`。
- 框架导出审计将 `item_sids.json` 从 checkpoint 重写（`rewritten_from_checkpoint=true`，`original_differing_items=36`），重写后 canonical `item_sids.json` SHA `adb92e1a4947731ccfb70f7b50bc1ef61ed84a35b2f76e1dfade5748ae02c1e0`，`tokens_sha256=020ff6a7ce22f1fb138683b26098ec33bcd3703ea6d49e20349e0fe74e6308ba`，`tokens_match=true`。
- checkpoint SHA-256 `0daf65125cc32bed96372b5b2bc8344b0544db1f3727e73da91032898f5827b3`。
- SID：9922×4；三列范围 `[249,237,255]`（均 ≤255）；逐层占用 `[53,57,60]`；三码唯一 1261/9922，碰撞率 **0.8729086877645635**，超过 Stage3 准入线 0.4，属于既有越闸口径的 **collision gate waived / 坍缩测量**；扩展后 9922/9922 唯一。
- 独立重载：按 canonical `item_sids.json` 的 `tokens_sha256=020ff…`，在全部 9922 商品上重算前三级 token，与 canonical 输入一致；原始 npy 在框架重写前有 36 个商品差异，已在 `export_manifest.json` 中记录。

## Stage3

- 固定快照：`9956a50d6d8dc8f9af4ec979250c6e892f02f33e`；trainer SHA `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`，beam 模块 SHA `22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6`。
- 通过 `results/research/issue728/run_frozen_stage3.py` 直接调用冻结 worker（R3 的 Stage2 结果没有 `export_manifest.json`，不能使用会写假 manifest 的通用入口）；单卡 `world_size=1`、train batch 4096、infer batch 512、150 epochs、beam 20、seed 42。
- generation：`Dec-06-2026_14-09-20`；输入 canonical SID SHA-256 `adb92e1a4947731ccfb70f7b50bc1ef61ed84a35b2f76e1dfade5748ae02c1e0`。
- 结果：`n_eval=24772`，Recall@5 `0.06551751978039723`，**Recall@10 `0.07758759890198612`**，NDCG@5 `0.05790306595195106`，NDCG@10 `0.06180949430650817`；完成 150/150，world_size=1。
- Stage3 checkpoint：`results/stage3_T5Train/TIGER_2018_r3_rq/ckpt/Amazon_2018_Instruments/Dec-06-2026_14-09-20/HG_Rec_best.pth`，SHA-256 `7190203819566002e90e6a2dc21765b36b745ad375a973ea38497775a217f91d`。
- `test_final.json` SHA-256 `e920f2c43c3795cc2eef0460c96a938426af970c363c4d760bd8d05bd90edb05`；`HG_Rec.log` SHA `7ce926a4…`；`training_metrics.jsonl` SHA `4bc75f22…`；trainer 记录 SHA `a0780aa6…`。

本 Issue 的 SID 碰撞 **0.8729** 超过 0.4；Stage3 仅作为越闸退化测量运行（collision gate waived），不改变既有准入结论。未调参、未重复训练、未修改 #436 历史版。
