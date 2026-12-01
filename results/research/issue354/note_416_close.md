#416 已实现统一十组验收闸门：
- `results/research/issue354/ten_group_gate.py`：固定十个机制 ID，逐组读取机制核验（含"适配/被取代"清单）、Stage2 SID、SID 准入、冻结 Stage3 `test_final` 原始未四舍五入 Recall@10、`decode_trace`、R2 台账与独立重载收据（`results/research/issue354/verified/<arm>.json`）。
- 判定：缺字段 → pending；机制不符或 Recall@10 ≤ 0.0845 → fail（不得 success）；success 需全部证据且仅算"reported"，`verified` 另列；**只有 10/10 全部 success 且 verified 才 closeable/completed**。
- 机器可读清单：`TEN_GROUP_STATUS.json`；当前 **1 success（LETTER，reported）、0 verified、in_progress、closeable=false**；各组未满足字段已输出（如 7-r3 缺 trace/R2）。
- 测试 4 例：1 成功+9 未完成不结案、9 成功+1 失败不结案、缺原始指标不结案、十组全部 verified 才结案。
- LETTER 的本地独立重载核验仍待补（目前为 reported），gate 如实标注；历史结果与旧 Issue 正文保留。关闭本 Issue。
