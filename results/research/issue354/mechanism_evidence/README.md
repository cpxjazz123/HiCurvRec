# 机制对齐证据（十机制复现）

验收只判**论文机制是否在候选框架中正确实现**；正式训练、Stage3、碰撞率与 Recall@10 是实验记录，不参与判定。

## 路径

```
mechanism_evidence/<ARM>/alignment/<candidate_commit>__<config_sha>__<reference>.json
```

一个候选提交 + 实际启用配置 + 参考版本一份；不覆盖历史。旧的按 SID 命名文件保留为历史，不作为新判定依据。

## 字段

| 字段 | 含义 | 最低要求 |
|---|---|---|
| `candidate.tree` | 候选树相对仓库路径 | `stage2_RQ-VAE/reproduce/<ARM>` |
| `candidate.commit` | 最后一次改到该树的 git commit | 非空（无 git 时可为空） |
| `candidate.source_digest` | 树内非测试 `.py` + `config/train_config.json` 的排序 sha256 | 与当前候选一致，否则证据过期 |
| `candidate.config_sha256` / `candidate.config` | 实际启用配置的哈希与内容 | 与当前候选一致 |
| `reference.id` | `SOURCES.md` 条目（`arXiv:...` / `repo@commit::symbol`） | 必须出现在 `reprodce_data/SOURCES.md` |
| `reference.artifacts` | 所依据的 `reprodce_data` 文件及 sha256 | 非空；路径在 `reprodce_data` 下；哈希与磁盘一致 |
| `verdict` | `ALIGNED` / `MISALIGNED` / `UNVERIFIED` | 三选一 |
| `alignment.path` | `code` 或 `paper` | 有作者代码走 code，否则 paper |
| `alignment.behaviors` | 逐项行为对照（输入、参考、候选、误差、阈值、产物） | `ALIGNED` 时非空且全部 `passed=true` |
| `deviation` | `candidate_file` / `candidate_lines` / `deviation` / `check` | `MISALIGNED` 时必填 |
| `gap` | 缺失的证据或未解释的论文/代码差异 | `UNVERIFIED` 时填写 |
| `experiment_records` | SID、碰撞率、R@10、Stage3 代际 | 可选，仅记录，不参与判定 |

## 判定

- `ALIGNED`：参考行为在真实路径逐项通过；立即验收，停止该组迭代。
- `MISALIGNED`：有具体、可机械判定的偏差；只有这种偏差进入修复，修复目标在查看指标前确定。
- `UNVERIFIED`：证据缺失/不完整/过期，或论文与作者代码差异未解释。

审计：`python3 scripts/audit_ten.py`。它按候选树的 `source_digest`、`config_sha256` 和参考版本查找证据；源码/配置变了，旧证据不匹配。组内任一历史有效 `ALIGNED` 即整组完成；否则取当前候选判定。指标只打印，不改变判定。

初始化骨架：`python3 scripts/audit_ten.py --init-evidence`（不覆盖已有文件）。
