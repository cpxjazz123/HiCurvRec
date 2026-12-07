## #853 完成（第一段，无训练）：RQ-VAE 对齐侧负结论 + 五模体 v23 论文级汇总

**结论：不创建 K_geo v25 候选；对齐侧机制在冻结模型与三条硬约束下无可用的合法增益。** 本 Issue 未启动任何 Stage2/Stage3/Stage4。

### 对齐侧白盒审计（冻结 v23 checkpoints，2048 个有效训练样本的前向/反向）

| motif | graph Huber | graph→encoder / recon | 有效比例（×0.02） | cosine(rec, graph) | 码本 graph 梯度 | L1 / 全前缀 R² |
|---|---:|---:|---:|---:|---:|---:|
| wedge | 0.2299 | 69.7× | 1.39× | −0.729 | 0 | 0.2565 / 0.2982 |
| m4 | 0.0827 | 62.8× | 1.26× | −0.358 | 0 | 0.1866 / 0.2012 |
| m3 | 0.0425 | 59.1× | 1.18× | −0.897 | 0 | 0.0883 / 0.0968 |
| recip | 0.0558 | 12.7× | 0.25× | −0.960 | 0 | 0.0766 / 0.0971 |
| ffl | 0.2356 | 50.5× | 1.01× | −0.826 | 0 | 0.0813 / 0.1069 |

确定事实：
1. head 是作用在**累积量化向量**上的单个 `Linear(32→32)`，没有分层读出；分层监督需要改 `model/*.py`（禁止）。
2. `x_q = x + (x_q - x).detach()` 使任何下游损失（含 graph Huber）对码本嵌入的梯度**恒为 0**（五模体 L1/L2/L3 实测 0.0）——对齐项只能经 STE 塑形编码器。
3. graph 梯度并不弱：原始为 recon 的 12.7–69.7×；按冻结 `GRAPH_WEIGHT_MAX=0.02` 与 500→1000 epoch ramp，后期有效比例 0.25–1.39×。
4. 两目标在编码器上系统性冲突：cosine −0.36…−0.96。
5. L1 前缀携带目标可表达方差的主体：L1/全前缀 R² = 76–93%；L2/L3 边际仅 0.008–0.088。
6. 无模型改动的 prefix 对齐不可行：事后码本查表对编码器梯度为 0（实测），分层 STE 必须改模型。

### 假说判定

`H1`（对齐项权重过低）REFUTED；`H2`（码本学目标几何）REFUTED（0 梯度）；`H3`（L1 缺目标信息）REFUTED（L1 占 76–93%）；`H4`（两目标兼容）REFUTED（cos ≤ −0.36）；`H5`（无模型改动的 prefix 对齐可给 L1 编码器梯度）REFUTED（事后 prefix 梯度 0）；`H6`（L1 瓶颈=对齐侧失衡）REFUTED。调 `GRAPH_WEIGHT_MAX`/ramp 属调参（§19g 禁止）。

### 五模体 v23 论文级汇总

| motif | arm | Git SHA | SID sha12 | target sha12 | Stage3 hits | R@10 | Stage4 | R2 |
|---|---|---|---|---|---:|---:|---|---|
| wedge | `TIGER_2018_graphwedge_geokernel_v22_rq` | `5ba9ae1218` | `f7d1faf4dc33` | `59a717cc079a` | 2497 | 0.100799 | audit_20261207T131253Z | r2:genrec/428/ |
| m4 | `TIGER_2018_graphm4_geokernel_v20_rq` | `94caa70ce9` | `4982fe4a2dea` | `7fbf2a332130` | 2372 | 0.095753 | audit_20261207T113332Z | r2:genrec/425/ |
| m3 | `TIGER_2018_graphm3_geokernel_v23_rq` | `a628e57d0d` | `2dde0aa605a1` | `d9ae32121a5c` | 2414 | 0.097449 | audit_20261207T142207Z | r2:genrec/431/ |
| recip | `TIGER_2018_graphrecip_geokernel_v23_rq` | `967e3b6238` | `c321a59e24e4` | `e662d6d174a6` | 2289 | 0.092403 | audit_20261207T145532Z | r2:genrec/432/ |
| ffl | `TIGER_2018_graphffl_geokernel_v23_rq` | `a29c6a4015` | `0679167b04ac` | `e2db5b2807ce` | 2292 | 0.092524 | audit_20261207T153214Z | r2:genrec/433/ |

基线：wedge +46 vs #501 2,451；m4 +66 vs #495 2,306；m3 +112.67 vs #653 2,301.33；recip +54.67 vs #719 2,234.33；ffl +13.00 vs #700 2,279.00。全部 Stage4 `PASS`、`archive_ready=true`、R2 六件套。

完整机读记录：`SUMMARY_V23.json`；渲染表：`SUMMARY_V23.md`；对齐审计：`audit_<motif>.json`、`DIAGNOSIS.md`。
