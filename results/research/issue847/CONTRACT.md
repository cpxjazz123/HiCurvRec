# Issue #847 CONTRACT — graphffl v23 alpha-blend fix (禁训)

- issue body sha256: `701b6e8c494bab3463bbd3c23e32371b0101522ee6aa699c5344cb3b8f95b4c1`
- INFRA_MODE **FROZEN**; only the candidate kernel/tests and `results/research/issue847/` change.
- 修复项: `geokernel_v23_ffl.py::score()` 补齐 `w=(1-alpha)*w_signed+alpha*w_unsigned`;identity 增加 `local_weight_rule`。
- 验收: 精确 diff + SHA;model 零 diff;全量 pytest;4-rank DDP;目标与 target_identity 自洽。
