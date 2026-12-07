# Issue #839 CONTRACT — graphm3 K_geo v23 (Part 1, 禁训)

- issue body sha256: `e1475bf15731ff2141b8ff95f10110a6c4215b649f99edd7d9a7eb210234762d`
- INFRA_MODE **FROZEN**; only the candidate tree and `results/research/issue839/` change; 严禁训练。
- Baseline Git SHA at copy: `50581a22da9e3bbd3d16acf411ed4c497cb2c959`; source `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`.

## 验收清单(C1–C8)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | 基线 SHA、复制清单/逐文件 SHA、机制 diff、冻结输入;model 零 diff | 全部登记 | `TREE_SHA256SUMS.txt`, `FROZEN_INPUTS.sha256` | sha256sum/diff |
| C2 | DIAGNOSIS.json 差异定位 + 五模体对比 | 有数值 | `TARGET_COMPARE.json`, `FIVE_MOTIF.json` | 本目录脚本 |
| C3 | v23 公式、纯流形 c、零曲率退化、正定有界 | 写清 | `DIAGNOSIS.md` | 文档 |
| C4 | 全量 pytest | 0 failed | v23 tests | pytest |
| C5 | 4-rank DDP smoke | finite/nonzero | `ddp_smoke.py` | torchrun gloo |
| C6 | 红证变异被捕获 | 1 failed | `RED_PROOF.log` | pytest |
| C7 | v23 m3 target 与 v13 逐位一致 | 相等 | target sha `d9ae3212…` | load_identity |
| C8 | 证据写入 issue839 | 文件齐全 | 本目录 | 本文件 |
