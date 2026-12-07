# Issue #834 CONTRACT — graphwedge K_geo v22 (Part 1, 禁训)

- issue body sha256: `12f389641cfd1001c7a79ebdc674e2daa7692396524421a1b185786cf23d2b51`
- INFRA_MODE: **FROZEN**; only the candidate tree and `results/research/issue834/` change. 严禁 Stage2/SID/Stage3/Stage4 训练。
- baseline Git SHA at copy: `4ed7404f66e1bdb43b4c75de896daa1ae136e90a`; source tree `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.
- 修改范围:新树 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/`(机制文件 + 测试)与 issue834 证据。

## 验收清单(C1–C8)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | 基线 SHA、复制清单、逐文件 SHA、机制 diff、冻结输入 SHA;`model/*.py` 零 diff | 全部登记 | `TREE_SHA256SUMS.txt`, `FROZEN_INPUTS.sha256` | sha256sum/diff |
| C2 | `DIAGNOSIS.md/.json` 定量解释 v11−v21 的 −103 根因 | 有因果数值 | `DIAGNOSIS.json`, `DIAGNOSE.log` | 本目录脚本 |
| C3 | v22 公式、纯流形 c、零曲率退化、正定有界 | 写清 | `DIAGNOSIS.md` §4 | 文档 |
| C4 | 全量 pytest(零曲率、连续性、符号、拓扑、CSR、gradcheck、五模体) | 0 failed | v22 tests | pytest |
| C5 | 真实 world_size=4 DDP smoke | finite/nonzero | `ddp_smoke.py` | torchrun gloo |
| C6 | 红证变异被捕获 | 1 failed | `RED_PROOF.log` | pytest |
| C7 | v22 目标与 v11 目标数值等价 | Procrustes < 1e-6 | `TARGET_COMPARE.json` | 本目录脚本 |
| C8 | 证据写入 issue834 | 文件齐全 | 本目录 | 本文件 |
