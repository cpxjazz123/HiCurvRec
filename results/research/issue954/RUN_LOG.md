# Issue #954 RUN LOG

- issue body sha256: `7e24eb2f731eba1071b131e12ea21a0a62e3389a05a3774ca9f21da160246f24`
- INFRA_MODE: FROZEN(仅授权梯度累积 plumbing)
- 机制修改范围: `tests/test_v35_accumulation.py`(trainer 已由 v35 携带 accum plumbing)。
- 锁定实施:`95b1d62c96dc`。
- 单卡实际:`world_size=1`,micro-batch 1024,accum 4,global 4096。
