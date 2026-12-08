# Issue #952 CONTRACT — graphrecip 冻结欧氏基线单卡校准(3 次)

- Issue: #952(body sha256 `b46f846b…`)
- INFRA_MODE: FROZEN;仅授权冻结基线 `graphcoord/TIGER_2018_graphrecip_rq` 的单卡全链复跑 3 次
- 机制/输入/target/seed 不改;仅加梯度累积执行适配(单卡 1024×4 → global 4096)
- 训练:Stage2 1000 epochs;Stage3 150 epochs;Stage4;R2
- 判定:`baseline_ref_single = 三次最高`;`S_single = 最高 + 30`

## 验收清单

| # | 判据 | 阈值 | 口径 |
|---|---|---|---|
| C1 | 基线逐文件 SHA-256 + target SHA | 一致 | `BASELINE_SHA256SUMS.txt` |
| C2 | 三次 Stage2 不同 run id + SID | 3 次 | `CALIBRATION.json` |
| C3 | 每次 SID/三层 collision/L1_norm/er,读 Stage3 前记录 | 齐全 | `STAGE2_METRICS_R*.json` |
| C4 | 三次 Stage3 150/150、beam 20、24,772 行 | 3 次 | `CALIBRATION.json` |
| C5 | 每次 hits/R@10、Stage4、R2 | 3 次 | `CALIBRATION.json` |
| C6 | 单卡范围;四卡 `2,234.33`、v23 `2,289`、`#729 2,282`、`#500 2,132` 单列 | 齐全 | `CALIBRATION.json` |
| C7 | `baseline_ref_single`=最高;`S_single`=+30 | 公式 | `CALIBRATION.json` |
| C8 | 后续 recip 候选用 `S_single` | 规则 | `CALIBRATION.json` |
| C9 | R2 六件套 | 3 次 | `R2_UPLOAD_R*.log` |
| C10 | 不改机制、不多 seed | 审计 | diff |
