诊断：13:06 与 13:47 两次 LETTER4 Stage3 都完整跑完 150 epoch + 24,772 行测试，随后被 `stage3 trainer provenance changed during execution` 拒绝——直接原因是 `stage3_T5Train/train_HG-Rec.py` 在运行期间被并发编辑（13:18、13:57，工作区未提交）。冻结溯源检查按设计保护发布。
恢复：待工作区提交、trainer 冻结、Stage2 claim 持久化（冷启动路径）后重跑；`stage2_1d8f1e03` 的 Stage3（14-22-19）已成功发布：test_R@10 0.0882、内建轨迹 0 失配、R2 160。
