# Issue #837 CONTRACT — graphm3 K_geo v22 (Part 1, 禁训)

- issue body sha256: `0eb617a97a3c07fe73550beb956492a259f080db0afbe07c7aad0404bb7622ce`
- INFRA_MODE **FROZEN**; only the candidate tree and `results/research/issue837/` change; 严禁 Stage2/SID/Stage3/Stage4。
- Baseline Git SHA at copy: `06f388ec8495a230974334bb582e9ca0ac8c3e87`; source `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`.

## 验收清单(C1–C8)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | 基线 SHA、复制清单/逐文件 SHA、机制 diff、冻结输入;`model/*.py` 零 diff | 全部登记 | `TREE_SHA256SUMS.txt`, `FROZEN_INPUTS.sha256` | sha256sum/diff |
| C2 | DIAGNOSIS.json 核权/谱/Procrustes;alpha=0 隔离 | 有数值 | `TARGET_COMPARE.json`, `BUILD_TARGET.log` | 本目录脚本 |
| C3 | v22 公式不变、纯流形 c、零曲率退化、正定有界 | 写清 | `DIAGNOSIS.md` | 文档 |
| C4 | 全量 pytest | 0 failed | m3 v22 tests | pytest |
| C5 | 4-rank DDP smoke | finite/nonzero | `ddp_smoke.py` | torchrun gloo |
| C6 | 红证变异被捕获 | 1 failed | `RED_PROOF.log` | pytest |
| C7 | 目标/identity/sidecar 自洽 | 哈希匹配 | `graphm3_geokernel_v22_identity.json` | load_identity |
| C8 | 证据写入 issue837 | 文件齐全 | 本目录 | 本文件 |
