# Issue #904 VERDICT — K_geo v30 第一段(机制实施,严禁训练)

## 判定

**PASS(第一段)。** v30 机制已按冻结公式实现,机制单测与真实 `world_size=4` DDP smoke 全通过;
**未启动任何 Stage2/SID/Stage3/Stage4 训练**;`model/*.py` 4/4 与复制起点逐字节一致。
等待第二段实跑授权。

## 验收对账

| # | 要求 | 结果 |
|---|---|---|
| C1 | 基线 SHA/复制清单/逐文件 SHA/机制 diff/冻结输入;model 零 diff | repo sha `2569d96e0c`,源树最后提交 `1165c4ed…`;16 文件:15 恰同、1 修改(`train_rqvae.py`)、6 新增;`model/__init__.py|layers.py|model.py|utils.py` 4/4 逐字节一致;`COPY_MANIFEST.json`/`MECHANISM_DIFF.diff`/`TREE_SHA256SUMS.txt` |
| C2 | 公式、纯流形 `c`、零曲率退化与正定有界 | `MECHANISM.md` + `geokernel_v30_wedge.py`;`c`/`blocks`/`sigmas`/`gain` 仅来自 issue572 冻结校准(`calibration_sha256=28750276…`);无 `beh`、无全图共现扩散、无图曲率/度数/Jaccard、无模体分支、无固定曲率、无 `K_-·K_+` |
| C3 | 全部单测 | 机制 **13 passed**;目标树全量 **49 passed / 0 failed / 0 skipped**(零曲率 `K≡1` 与欧氏 `build_arrays` 逐位相等、`c→0` 连续、全正/混合符号、去自环+显式对称、同度拓扑对照、未排序 CSR 赋权、`curvdiff` gradcheck 非零、零权重等价、四模体无分支、公式复算、model 零 diff) |
| C4 | 真实 `world_size=4` DDP smoke | `DDP_OK world=4 loss=1.63077152 coord=0.00829349`,exit 0 |
| C5 | 目标构建 + 核权审计 | target sha `58fc9996…`、digest `a1f922d8…`、valid 9,913;`kernel_min=0.3441,q50=1.0,q75=1.4057,max=1.6813,mean=0.94247`(enhanced=damped=0.5);全局 `cap_pos=1.9360`、`cap_neg=2.8269`;`TARGET_AUDIT.json` |

## 机制要点

- 评分沿用 v28 已验证的 `1-r` 非负模长加权:`z = s_abs/(1+aniso) + 0.5·s_global + (0.5+0.5·blend)·s_local`。
- v30 只改中位数中性饱和的两个端帽:`cp = 1.85 + 0.35·tanh(aniso)`(稳峰,避免 v29 正侧尖峰)、
  `cn = 2.60 + 1.60·nm`(强阻尼)。
- 实测目标核权:min `0.3441`(v28 `0.4183`,阻尼更强)、max `1.6813`(v28 `1.7062`,峰值更稳)、
  mean `0.94247`(v28 `0.9510`),与「稳峰强阻尼」设计一致。
- `sum(|c|)==0` 或 `gain==0` → `K≡1.0`,端到端与 `graphwedge.build_arrays` 逐位相等。

## 结论

第一段交付完整、可机械复验;未产生任何训练或 SID 产物;等待白盒审查通过后签发第二段。
