## 实现完成（禁训），等待白盒审计

- 新 active pilot：`stage2_RQ-VAE/TIGER_2018_graphrecip_v25_l1preserve_active_rq`（复制自 `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`）
- 机制：mutual-top-k（k=8）划分 local / long-range；local 边 `w'=w`，long-range 边 `w'=w·exp(g·tanh(c_i·c_j))`
- 零曲率：逐位返回 Phase 1 target，不进入 edge builder
- `model/*.py` 4/4 字节一致；frozen target 未改
- 证据：`results/research/issue1060/{CONTRACT.md,DIAGNOSIS.md,HYPOTHESES.json,TREE_MANIFEST.json,REPORT.md,VERDICT.md,RUN_LOG.md}`

| 检查 | 结果 |
|---|---|
| candidate `pytest tests -q` | **82 passed** |
| independent reference | matches production |
| 5 mutations | 5/5 caught |
| gloo DDP world=4 | `DDP_OK` |
| single-card CUDA | `CUDA_OK` |
| ON identity | `local_edges>0`, `long_range_edges>0`, `kernel_local_all_one=true`, target digest changed |
| `stage2_trees()` | v25 tree visible |

没有启动 Stage2/SID/Stage3/Stage4，也没有跑其他模体。
