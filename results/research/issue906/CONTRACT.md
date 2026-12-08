# Issue #906 CONTRACT — K_geo v28 统一核横向迁移至 graphm4(第一段,禁训)

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #906 |
| 标题 | 【图结构监督迭代】第一段:机制实施(严禁启动 Stage2/3 训练)— 锁定 K_geo v28 统一核横向迁移至 graphm4(TIGER_2018_graphm4_geokernel_v28_rq) |
| 正文 sha256 | `108bf443911978823ec9c2d10cfa205cf808ccd59a551d68f7ad1b04fbe1f813` |
| 复制起点 | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`(逐文件) |
| 冻结时间 | 2026-12-08(本地 +11) |

## 1. 模式与授权

- `INFRA_MODE = FROZEN`;本段**严禁** Stage2/SID/Stage3/Stage4 训练与实跑。
- 机制范围:新树 `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq/` 的机制文件与测试;
  不改 `tools/`、不改 `graphcoord/TIGER_2018_graphm4_rq`、不改 `model/*.py`。

## 2. 验收清单

| 编号 | 原文 | 判据 | 输出 |
|---|---|---|---|
| C1 | 基线 SHA、复制清单、逐文件 SHA、机制 diff、冻结输入 SHA;model 零 diff | 机械比对;model 4/4 逐字节一致 | `COPY_MANIFEST.json`、`MECHANISM_DIFF.diff`、`TREE_SHA256SUMS.txt` |
| C2 | 公式、纯流形 `c`、零曲率退化与正定有界;核对 `score/caps/amplitude/kernel_value` 与 graphwedge v28(`7e5d0decac`)逐位一致 | 公式文件 + 逐位对比测试 | `MECHANISM.md`;`test_formula_functions_bit_identical_to_graphwedge_v28` |
| C3 | 全部单测 | pytest 全绿 | `PYTEST_KERNEL.log` / `PYTEST_FULL.log` |
| C4 | 真实 `world_size=4` DDP smoke | exit 0,四 rank | `DDP_SMOKE.log` |
| C5 | 目标坐标构建(只读) | `build_target_v28_m4.py` 成功;kernel 分布记录 | `BUILD_TARGET.log` |

## 3. 机制(与 #900 K_geo v28 完全一致,零模体分支、零手调)

`nm=Σmax(−c,0)/Σ|c|`;`aniso=std(|c|)/mean(|c|)`;`blend=tanh(2nm)`;
`scale=(1−nm)q50(d)+nm q35(d)`;`s_abs=1−(d/scale)²`;`s_global=1−mean((b/s)²)`;
`w_loc=|c|/Σ|c|`;`s_local=Σw_loc(1−(b/s)²)`;
`z=s_abs/(1+aniso)+0.5 s_global+(0.5+0.5 blend) s_local`;
`u=(z−median)/max(IQR/1.349,1e−6)`;`cp=2.0+0.5 tanh(aniso)`;`cn=2.0+1.5 nm`;
`amp=cp tanh(max(u,0)/cp)+cn tanh(min(u,0)/cn)`;`K=exp(clip(gain·amp,−50,50))`。
`c` 仅来自 graphm4 自身冻结流形标定(`results/research/issue553/motif_m4_curvdiff_coords.npz`,
sha `b04467a7…`;gain `0.1163752…`),邻接为 `graphm4.square_motif_adjacency`。
`sum(|c|)==0`/`gain==0` → `K≡1` 且与 `graphm4.build_arrays` 逐位相等。
