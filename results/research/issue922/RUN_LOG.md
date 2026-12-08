# Issue #922 RUN LOG

- issue body sha256: `e730c8ec2016046f5ed90586323f0a2e2e61b2b13f16d93378c202e3f8da3cc3`
- INFRA_MODE: FROZEN(仅授权梯度累积 plumbing)
- 机制修改范围: `train_rqvae.py` 的 accumulation plumbing + `tests/test_v33_accumulation.py`;
  核公式/`model/*.py`/目标构造不改。
- 锁定 SHA:`c1cb2bb74022`;plumbing diff 见 `ACCUMULATION_DIFF.diff`。
- 单卡实际:`world_size=1`,micro-batch 1024,accum 4,global 4096。

## 执行记录

(时间戳见下)
