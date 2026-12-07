# Issue #830 CONTRACT — graphwedge K_geo v21(Part 1，禁训)

- issue: #830(“【图结构监督迭代】K_geo 机制诊断与改进(v21)…… graphwedge 禁训”)
- issue body sha256: `07f0b7f4d8d8bfbd2666bc44849ad0b84151679742beaf7bbf805787ab879c3f`
- INFRA_MODE: **FROZEN**——issue 只要求候选树、目标、测试与诊断证据，禁止新建/修改 Infra；未改动 `tools/`、`stage3_T5Train/`、`assets/`。
- 修改范围：新树 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v21_rq/`、`results/research/issue830/` 的目标与证据；不训练 Stage2/3/4。

## 验收清单（原文逐条）

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | DIAGNOSIS.md 定量对比 v21 vs v20/v11/#579 的核权、Procrustes、RANK=32 谱 | 全部有数值 | `results/research/issue830/{WEDGE_PROBE,PROBE_B,PROBE_C}.json`? 实际 `WEDGE_PROBE.json`, `PROBE_B.log`, `PROBE_C.log`, `DIAGNOSIS.json` | 本目录脚本复算 |
| C2 | 目录、SHA 与零改动校验：`model/*.py` 与 `graphcoord/TIGER_2018_graphwedge_rq/model/*.py` 零 diff | `==` | 新树 vs 源树 | sha256sum |
| C3 | 构建 `graphwedge_geokernel_v21_coords.npz`、`identity.json`、`target_identity.json` | 存在且哈希自洽 | issue830 | `build_target.py` |
| C4 | 全量 pytest 通过（零曲率 K≡1、c→0 连续、混合符号、去自环、同度拓扑、未排序 CSR、gradcheck、零权重、四模体） | 0 failed | v21 树 tests | `genrec_env_v2` pytest |
| C5 | 真实 `world_size=4` DDP smoke 通过 | 4 ranks，finite/nonzero grad | `ddp_smoke.py` | torchrun gloo |
| C6 | 关闭 issue 前的证据写入 `results/research/issue830/` | 文件齐全 | 本目录 | 本文件/RUN_LOG |
| C7 | 禁止项：无 `K_- * K_+`、无查表、无模体分支、无 `+1` 头 | 源码无 token | v21 树 | `test_no_motif_branch_and_no_lookup` |

## 结论

合法纯流形改进无法缩小与 #579 的差距（残差 0.507；全部合法变体更大），v21 是 v20 公式在楔形校准上的
合法前沿；证据与负结论见 `DIAGNOSIS.md`。
