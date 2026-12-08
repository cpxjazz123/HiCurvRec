# Issue #906 VERDICT — K_geo v28 横向迁移至 graphm4(第一段)

## 判定

**PASS(第一段)。** v28 统一核已按冻结公式迁移到 graphm4:`score/caps/amplitude/kernel_value`
与 graphwedge v28 **逐位一致**(14 项机制单测含逐位对比),全量 52 tests 通过,真实
`world_size=4` DDP smoke 通过;**未启动任何 Stage2/SID/Stage3/Stage4 训练**;`model/*.py` 4/4
与 graphm4 冻结欧氏基线逐字节一致。等待第二段实跑授权。

## 验收对账

| # | 要求 | 结果 |
|---|---|---|
| C1 | 基线 SHA/复制清单/逐文件 SHA/机制 diff;model 零 diff | 17 文件:16 恰同、仅 `train_rqvae.py` 修改、5 新增;repo `8255c648…`,源树最后提交 `1165c4ed…`;`model/*.py` 4/4 逐字节一致;`COPY_MANIFEST.json`/`MECHANISM_DIFF.diff`/`TREE_SHA256SUMS.txt` |
| C2 | 公式、纯流形 `c`、零曲率退化、逐位一致 | 仅绑定 graphm4 冻结标定 `results/research/issue553/motif_m4_curvdiff_coords.npz`(sha `b04467a7…`)与 `graphm4.square_motif_adjacency`;`c` 不来自图曲率/度数/Jaccard;`sum(|c|)=0`/`gain=0` → `K≡1` 且与 `graphm4.build_arrays` 逐位相等;`test_formula_functions_bit_identical_to_graphwedge_v28` 对 `caps/score/amplitude/kernel_value` 做 `np.array_equal` 逐位对比 |
| C3 | 全部单测 | 机制 **14 passed**(含逐位一致);全量 **52 passed / 0 failed / 0 skipped**(零曲率逐位、全正/混合、去自环+对称、同度拓扑、未排序 CSR、gradcheck、零权重、active entry、model 零 diff) |
| C4 | world_size=4 DDP smoke | `DDP_OK world=4 loss=1.63077152 coord=0.00829349`,exit 0 |
| C5 | 目标构建(只读) | `graphm4_geokernel_v28_coords.npz` sha `61718b9f…`、digest `407b073c…`、valid 9,754;`kernel_min=0.7929,q50=1.0,max=1.2523,mean=1.0151`;`cap_pos=2.3291`、`cap_neg=2.0`、`gain=0.1163752` |

## 迁移核对

- 公式与 #900 K_geo v28 完全一致(零模体分支、零手调参数);`caps` 的端帽
  `cp=2.0+0.5·tanh(aniso)`、`cn=2.0+1.5·nm` 保持原样。
- graphm4 标定全部曲率为正 → `nm=0`、`cap_neg=2.0`;目标核权范围 0.7929–1.2523(比 wedge v28 更温和,
  完全由 m4 自身曲率标定决定,未手调)。
- 无 `beh`、无全图共现扩散、无模体分支/固定曲率/`K_-·K_+`;未写入 `results/stage2_RQ-VAE` 或
  `results/stage3_T5Train`。
