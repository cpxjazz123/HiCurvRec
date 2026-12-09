---
name: 十机制复现 / Stage2 机制
about: 机制实现、对齐与正式运行
---

## 机制与论文

- ARM:
- 论文/版本:
- 参考代码/commit:
- 证据:

## Phase A 确定性硬门槛(必须先完成)

- [ ] `tools/research/determinism/run_det.py` 同 seed 独立进程 2×10 epoch
- [ ] `first_batch_sha` 一致
- [ ] `init_sha` 一致
- [ ] `epoch_loss_sha` 一致
- [ ] `sid_sha` 一致
- [ ] `PHASE_A_COMPARE.json.verdict == PASS`

**Phase A 未逐位一致前,不得申请正式 Stage2 实跑授权。**

## 正式运行

- [ ] Stage2 1000 epoch(单卡 global 4096 / seed 42)
- [ ] 至少一次复跑,核对上述四个哈希
- [ ] Stage3 冻结协议与 in-test trace
- [ ] Stage4 PASS + R2 六件套
- [ ] `determinism` 证据块写入 `genrec.alignment/2`

## 验收

- 机制行为/测试:
- 指标:
- 报告:
