# Issue #847 RUN_LOG

- issue #847(body sha256 `701b6e8c…`);INFRA_MODE FROZEN;禁训。
- 修复 `geokernel_v23_ffl.py::score()` 的局部块权重混合,并更新 identity 字段。
- 重建目标:`results/research/issue846/graphffl_geokernel_v23_coords.npz` sha 保持 `e2db5b28…`(逐位不变)。
- `58 passed`;4-rank gloo DDP PASS;新回归 `alpha>0` 下 ffl/m3 score 逐位一致、共同 reference 下 kernel_value 差 0.0。
