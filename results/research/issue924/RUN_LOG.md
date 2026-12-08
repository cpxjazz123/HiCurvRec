# Issue #924 RUN LOG

- issue body sha256: `423d36d11ca74940759080fb5662680a6f6d3ca2601f3e7a0d409ee8b8296e7f`
- INFRA_MODE: FROZEN;训练: 否(第一段禁训)
- 机制修改范围: 新树 `TIGER_2018_graphwedge_geokernel_v35_rq` 的 kernel/curvdiff/zero_diag/
  train 接线/tests/scripts + `l1_guard.py`;`model/*.py` 不改。
- 目标构造沿用 #918 管线。

## 执行记录

(见下方时间戳)

## 执行记录

- `2026-12-08T18:39Z` 冻结清单、复制树。
- `2026-12-08T18:40Z` RED:两个测试文件在实现前收集失败。
- `2026-12-08T18:41Z` 实现后 GREEN;两处变异测试修正(组内权重突变需保持组内和=1,并用随机块暴露形状差异)。
- `2026-12-08T18:42Z` 构建目标:`K<1` 占比 1.304%(3,008/230,728),范围 2.907×。
- `2026-12-08T18:44Z` 全量 61 passed;gloo world=4 `DDP_OK`;单卡 CUDA `CUDA_OK`。
