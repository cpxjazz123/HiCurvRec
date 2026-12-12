Stage2 完成并通过真实入口:

- run `stage2_1e9b85fe23754e74823ed5765d59335c`,exit 0,单卡 1000 epochs;
  micro-batch 1024 × accumulation 4 = global 4096,seed 42。
- SID `48e8c365...`;collision `0.055936`;occupancy L1 253/167,L2 255/295,L3 256/131。
- target digest `2bb1a119...`;graph loss 在冻结 ramp 501-1000 生效,最终 weight `0.02`。
- archive binding `db82b288...`;layer record `ad6df413...`。
- 说明:`completion_receipt.json` 的 `world_size` 字段是框架 contract 默认 4;trainer 日志与
  `graphcoord_summary.json` 均为 `world_size=1/single_card=true`,实际执行为单卡。

Stage3 已启动(single-gpu,150 epochs,COUNT_ONLY),继续轮询中。
