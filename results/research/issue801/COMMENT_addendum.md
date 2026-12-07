补充：单卡 batch 协议已对齐。

- Stage4 契约现允许 `world_size=1` 使用 `1024`（40GB）或 `4096`（80GB），均 `gradient_accumulation=1`。
- 当前 MME-SID 单卡 1024 运行重新审计为 `PASS`，`archive_ready=true`。
- 报告：`results/research/stage4/audits/audit_20261207T045213Z.json`
- R2：`r2:genrec/415/`，六件套齐全，`decode_trace.npz` 的 `rank_mismatches=0`。

Issue 文本中的旧 trainer `a0780aa6…` / 4096 按历史 80GB 协议保留；实际运行按当前 Stage3 trainer + 40GB 单卡完成，未重放。
