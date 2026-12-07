# Issue #904 CONTRACT — K_geo v30 第一段(机制实施,严禁训练)

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #904 |
| 标题 | 【图结构监督迭代】第一段:机制实施(严禁启动 Stage2/3 训练)— K_geo v30 稳峰强阻尼保 L1 统一核(graphwedge 先行,TIGER_2018_graphwedge_geokernel_v30_rq) |
| 正文 sha256 | `c0cb684a5ebfdfc5060c32f1d420b906956f19b91c33687764543467e49aa52e` |
| 复制起点 | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`(逐文件) |
| 冻结时间 | 2026-12-08(本地 +11) |

## 1. 模式与授权

- `INFRA_MODE = FROZEN`:只使用既有资产/校准;本段**严禁** Stage2/SID/Stage3/Stage4 训练与实跑。
- 机制范围:仅新树 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v30_rq/` 的机制文件与测试,
  不改 `tools/`、不改 `graphcoord/TIGER_2018_graphwedge_rq`、不改 `model/*.py`。

## 2. 验收清单

| 编号 | 原文 | 判据 | 输出 |
|---|---|---|---|
| C1 | 基线 SHA、复制清单、逐文件 SHA、机制 diff、冻结输入 SHA;`model/*.py` 零 diff | 机械比对;(`model` 4/4 逐字节一致) | `COPY_MANIFEST.json`、`MECHANISM_DIFF.diff`、`TREE_SHA256SUMS.txt` |
| C2 | 公式、纯流形 `c`、零曲率退化与正定有界 | `geokernel_v30_wedge.py`;`MECHANISM.md` | 文件 |
| C3 | 全部单测(零曲率逐位、全正/混合、去自环对称、同度、gradcheck、零权重、四模体无分支) | pytest 全绿 | `PYTEST_KERNEL.log` / `PYTEST_FULL.log` |
| C4 | 真实 `world_size=4` DDP smoke | 退出码 0,四 rank | `DDP_SMOKE.log` |
| C5 | 目标坐标构建 + 核权审计 | `scripts/build_target_v30.py` 成功;kernel 分布记录 | `BUILD_TARGET.log` |

## 3. 硬约束

- 禁 `beh` 监督;无普通全图共现扩散坐标;`c` 不得由图曲率(Forman/Ollivier-Ricci/度数/
  三角闭合度/Jaccard)推导或初始化;禁止模体分支、固定曲率与 `K_- * K_+` 重写。
- 公式(issue 原文):
  `cp = 1.85 + 0.35*tanh(aniso)`,`cn = 2.60 + 1.60*nm`,
  `amp = cp*tanh(max(u,0)/cp) + cn*tanh(min(u,0)/cn)`,`K = exp(clip(gain*amp,-50,50))`,
  `sum(|c|)==0` 或 `gain==0` → `K ≡ 1.0`。

## 4. 判定

第一段 PASS = C1–C5 全部有机器证据;不启动任何训练,提交并关闭,等待第二段授权。
