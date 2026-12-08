## #923 第一段完成 — K_geo v34 有界饱和核 + L1 坍塌守卫

**实现:** 从 `graphcoord/TIGER_2018_graphwedge_rq` 复制到
`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v34_rq`;`model/*.py` 4/4 逐字节一致。
`K=exp(L·tanh(g·Ŝ/L))`,`L=log(1.706)`,`Ŝ=S/RMS_edges(S)`,
`S=Σ_j w_j sign(c_j) exp(-(d_j/σ_j)^2)`,`K_MAX=1.706`(v28 实测上界固定先验),
`g=G_PRIOR=1.0`。零曲率/零增益 `K≡1`,与 `graphwedge.build_arrays` 逐位相等;
目标构造沿用 #918 未改。

**动态范围报告(9,913 valid items,230,728 edges):**
- `RMS(S)=0.465544`;`Ŝ` min/q25/q50/q75/max = `0.13939/0.77138/0.93001/1.12175/1.83775`;
- `K` min/q25/q50/q75/max = `1.14604/1.61254/1.65250/1.67929/1.70413`,mean `1.63842`;
- **动态范围 `1.48698×`**;`K_max=1.70413 ≤ 1.706`(v33 的 6.2824 被压到 27.1%);
- `K<1` / `K>1` = **`0.000 / 1.000`**:S 全正(负曲率权重 0.14184 < 正曲率 0.85816),
  未调参;v34 是单边饱和核,没有恢复 v28 的收缩侧;
- 目标 sha `2cf3e5d7…`,digest `67dbaf16…`;vs v28 Procrustes `0.68095`,vs v33 `0.51593`。

**L1 守卫:** `L1_collision > 0.5` → `COLLAPSE` / `counts_for_mechanism=false`;
用 #922 v33 记录(`L1=0.974602`)实判 `COLLAPSE`。守卫为训练后报告检查,未改训练逻辑。
**预测** L1 collision 应低于 0.5(v33 极值 6.28 已被 1.706 封顶),非实测。

**验证:** 机制+变异+守卫 **25 passed**(5 变异全检出);全量 **61 passed**;
CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100)。未启动 Stage2/SID/Stage3/Stage4。

证据:`results/research/issue923/`(CONTRACT / COPY_MANIFEST / TREE_SHA256SUMS /
MECHANISM_DIFF / PYTEST_RED / PYTEST_KERNEL / BUILD_TARGET / MEASUREMENT /
L1_GUARD_ON_V33 / PYTEST_FULL / DDP_GLOO / CUDA_SMOKE / REPORT / VERDICT)。
