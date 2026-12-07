## #860 完成（开源可复现指南，禁训）：REPRODUCE_GUIDE_V23 交付，5 passed

**未启动任何训练、未改动候选树。** 指南由 `FINAL_AUDIT_INDEX.json` 驱动，包含：

- **冻结臂**：五模体目录、Git SHA、target/SID/checkpoint SHA12、Stage4 审计编号、R2 目录与
  hits@10；
- **零 diff 验证**：可运行的 `model/*.py` 20/20 比对脚本；
- **离线单一算子复验**：`issue855` 的 `verify_reference.py`、`crosscheck.py`、`test_verify_v23.py`，
  以及 `issue857/858/859` 的测试命令（核权最大误差 0.0、Procrustes 2.42e-8–2.52e-8）；
- **完整重跑模板**（仅在既有 GPU 授权下）：Stage2 四卡 per-rank 1024 / global 4096 / 1000 epochs /
  seed 42 → C3 准入（三码碰撞 < 0.4）→ Stage3 150 epochs / beam 20 / in-test trace → Stage4 审计与
  R2 归档；
- **预期结果表**：五模体 hits/R@10 与首失分布。

`test_reproduce_guide.py` 校验清单路径、臂映射、全部 12 位 SHA 与索引一致、冻结超参、预期 hits
以及所有反引号仓库路径——**5 passed**。证据位于 `results/research/issue860/`。
