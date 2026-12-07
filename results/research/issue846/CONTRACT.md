# Issue #846 CONTRACT — graphffl K_geo v23 directed (Part 1, 禁训)

- issue body sha256: `b54e69cec4e64a21cc7d1a4c4b59dc42da10aedc16290662bf982937739465d6`
- INFRA_MODE **FROZEN**; only the candidate tree and `results/research/issue846/` change; 严禁训练。
- Baseline Git SHA at copy: `cf8f395a77ed2431393dbce28dbd571b5af371ff`; source `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`.

## 验收清单(C1–C8)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | 基线 SHA、复制清单/逐文件 SHA、机制 diff、冻结输入;model 零 diff | 全部登记 | `TREE_SHA256SUMS.txt`, `FROZEN_INPUTS.sha256` | sha256sum/diff |
| C2 | DIAGNOSIS.json 核权/谱/Procrustes;alpha/w/gate | 有数值 | `TARGET_COMPARE.json` | 本目录脚本 |
| C3 | v23 公式、纯流形 c、零曲率退化、正定有界 | 写清 | `DIAGNOSIS.md` | 文档 |
| C4 | 全量 pytest | 0 failed | ffl v23 tests | pytest |
| C5 | 4-rank DDP smoke | finite/nonzero | `ddp_smoke.py` | torchrun gloo |
| C6 | 红证变异被捕获 | 1 failed | `RED_PROOF.log` | pytest |
| C7 | v23 target 与 v20/v9 逐位一致 | sha equal | identity | load_identity |
| C8 | 证据写入 issue846 | 文件齐全 | 本目录 | 本文件 |
