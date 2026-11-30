# #349 验收清单冻结 + 根因诊断

- 正文 sha256 已记入 `RUN_LOG.md`；清单 C1–C9（机制、手算边界、训练、准入、激活、Stage3、配对主验收、四档、逐步 beam）。
- INFRA_MODE: **FROZEN**（正文无 Infra 授权句）。
- 是否需要训练: **是**（`test_R@10` 配对只能由新权重产生）。
- 根因与竞争假设、准入六问：`results/research/issue349/DIAGNOSIS.md`。
- 机制实现：`TIGER_2018_midgate_rq`（基线复制 + `midgate.py` 门控中点辅助），冻结图 M→B 中 CN>100 的锚点 756 条，
  每条 60 个四元组（seed 42/1043，clip 5.0）；门控由 checkpoint 内数据自检与单测共同约束。
- 对照：复用 dcb68899 的既有 Stage3 结果与逐步 beam，不重训基线。
