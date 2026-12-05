# 机制验收证据（每组每版本一份）

路径：`mechanism_evidence/<ARM>/<sid_sha256>.json`，一个正式 Stage2 版本一份；不覆盖历史。

字段与判定（由 `audit_ten.py` 读取）：

| 字段 | 含义 | 置 true 的最低要求 |
|---|---|---|
| `alignment.path` | `code` 或 `paper` | 有官方代码走 code；否则走 paper |
| `alignment.reference` | `SOURCES.md` 条目（repo@commit::symbol 或 arXiv:id Eq(n)） | 与来源清单一致 |
| `alignment.evidence` | 参考实现/公式比对的产物路径 | 同输入同权重同梯度，前向与梯度误差已记录 |
| `alignment.checked` | 机制对齐完成 | 上述证据存在且误差在阈值内 |
| `real_path.entry` / `source_digest` / `export_manifest_sha256` | 真实入口与导出 | 真实 `train_rqvae.py` 跑通并导出 SID |
| `real_path.checkpoint_reload_ok` | checkpoint 重载复算 SID | 重载 `rqvae_best.pth` 导出与训练末导出 SID sha256 相同 |
| `admission.*` | 碰撞与闸门 | 与 `results/stage2_RQ-VAE/<ARM>/stage2_metrics/` 记录一致 |
| `stage3.generation` / `r10` / `protocol_ok` / `binding_ok` | 冻结 Stage3 | 审计脚本会独立复核协议字段与 SID 绑定 |

状态语义：`REPRO_PASS` 需要 `alignment.checked` 与 `real_path.checkpoint_reload_ok` 同时为真；否则即使指标过线也只记为 `METRIC_PASS`。

初始化骨架：`python3 scripts/audit_ten.py --init-evidence`（不覆盖已有文件）。
