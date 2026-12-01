# Issue #421 verdict

| 条目 | 要求 | 实际 | 判定 |
|---|---|---|---|
| rank1 路径 | 不用 rank0 log_path | shared config log_path helper | PASS |
| local batch | 实际每 rank | 1024 | PASS |
| global batch | world*local*acc | 4096 | PASS |
| manifest 一致 | identity/test_final | same helper/source | PASS |
| 错误配置 | 训练前拒绝 | four-rank guard | PASS |
| 合成验收 | 生产构造器 | direct unit test | PASS |
| 旧证据 | 不伪造 #414 | untouched | PASS |

Implementation-only; no new training/analysis.

## Correction (Issue #423, appended)

The #421 commit accidentally restored an older trainer, dropping the same-run trace, shared
checkpoint, prediction identity and merge call. #423 restores the ab62cea production path and
re-applies the rank-shared identity/manifest and 1024/4096 batch semantics through
`stage3_T5Train/trace_identity.py`; the old PASS claim above is superseded by this restored path.
