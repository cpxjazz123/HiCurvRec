## 冻结与根因诊断（issue #369）

- 验收清单冻结在 `results/research/issue369/RUN_LOG.md`，issue 正文 sha256 `f3b3d068...`；`INFRA_MODE=FROZEN`
  （issue 未授权新建/修复公共 Infra）。
- 旧 Stage2 机制树已按 §1.0a 归档到 `stage2_RQ-VAE/_archive/`；`baseline/` 与 `_archive/` 原位保留，未中断任何训练。
- 公共组件与数据哈希基线：`results/research/issue369/INFRA_BASELINE.sha256`，合并摘要 `9ca841ce...`。

根因诊断（`DIAGNOSIS.md`、`HYPOTHESES.json`）：

- 从 R2 123 的冻结 predictions 独立复算 `recall@10 = 0.1035846923946391`，与 `test_final.json` 一致；
  final top-10 中正确 L1 仅 7,107/24,772。
- Issue 的 beam-trace 观测：12,117 行 L1 首次掉队，其中 12,063 行首步已有 ≥20 个候选分数高于正确首码；
  8,353 行 L1 入围后 L2 掉队。H5（L1 排序是主瓶颈）与 H6（两跳路径覆盖多数无直接边掉队行）为 `SUPPORTED`；
  H0（不可约歧义）与 H9（扩散过平滑）保持 `UNTESTED` 竞争解释。
- 准入六问已逐条写入 `DIAGNOSIS.md`；机制与冻结契约见 `results/research/issue369/CONTRACT.md`
  （论文 §2 Eq.1 对照：`S=Σθ_kT^k`；本框架按 issue 固定 `P+0.5P²`、top-32、锚点移除后重归一）。

下一步：复制冻结基线、先写独立参考实现与确定性/变异测试，再写生产机制。
