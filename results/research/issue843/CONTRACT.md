# Issue #843 CONTRACT — graphrecip K_geo v23 (Part 1, 禁训)

- issue body sha256: `b55f3cd6edd2ee58ea264361033d4675a765db3f31f2b0290ca6e66207a18c53`
- INFRA_MODE **FROZEN**; only the candidate tree and `results/research/issue843/` change; 严禁训练。
- Baseline Git SHA at copy: `733273f5e1fa2201291e0ba770b9fce30b6a40de`; source `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq`.

## 验收清单(C1–C8)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | 基线 SHA、复制清单/逐文件 SHA、机制 diff、冻结输入;model 零 diff | 全部登记 | `TREE_SHA256SUMS.txt`, `FROZEN_INPUTS.sha256` | sha256sum/diff |
| C2 | DIAGNOSIS.json 核权/谱/Procrustes;alpha/w/gate | 有数值 | `TARGET_COMPARE.json` | 本目录脚本 |
| C3 | v23 公式、纯流形 c、零曲率退化、正定有界 | 写清 | `DIAGNOSIS.md` | 文档 |
| C4 | 全量 pytest | 0 failed | recip v23 tests | pytest |
| C5 | 4-rank DDP smoke | finite/nonzero | `ddp_smoke.py` | torchrun gloo |
| C6 | 红证变异被捕获 | 1 failed | `RED_PROOF.log` | pytest |
| C7 | v23 target ≈ v18 | Procrustes <1e-6 | identity | load_identity |
| C8 | 证据写入 issue843 | 文件齐全 | 本目录 | 本文件 |
