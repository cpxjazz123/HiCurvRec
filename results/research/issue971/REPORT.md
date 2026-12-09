# Issue #971 REPORT — graphffl K_geo v39 核强度阻尼(禁训)

## 实施

- 冻结 `graphcoord/TIGER_2018_graphffl_rq` → `TIGER_2018_graphffl_geokernel_v39_rq`;
  16 源文件复制,新增 `geokernel_v39_ffl.py`、`curvediff_v39.py`、构建/冒烟脚本与 3 个测试文件;
  **未从 v37/v38/#683/v23/_archive/任何已关闭候选复制文件**;
- `model/*.py` 4/4、`graphffl.py`、`graphcoord.py`、`graphcoord_reference.py` 逐字节一致;
- 机制:`K_eff = 1 + 0.5·(K_geo − 1)`;`K_geo` 为 v37 有向核(同一标定,gain `0.19803038547465807`);
  β 固定先验 0.5,不做扫描/消融;
- 零曲率 `g=0` 与 `β=0` 均走冻结 `graphffl.build_arrays` 分支,逐位相等(含 `content_digest`);
  `β=1` 核与 v37 完全一致(单测)。

## 目标与谱

| 项 | 值 |
|---|---|---|
| target sha / digest | `dd3ffd03772805ad…` / `90ff5522d598717f…` |
| valid / motif edges / asymmetric edges | `6,883 / 71,310 / 135,030` |
| 阻尼核 min/q50/max/mean | `0.910172/0.974920/1.097503/0.982847` |
| effective rank | **`4.232544091`**(v37 `4.240253347`;阈值 `>4.2402533`) |
| Procrustes vs v37 | `0.129892` |

## 结论(负)

谱秩没有改善(H1 证伪)。根因是有向不对称本身:有向无权诊断 rank `4.245109`,
冻结对称化 rank `31.100766`;核幅度阻尼无法跨过对称化带来的秩差。
按 Issue 指令记录并停止,**不进入第二段**。

## 验证

- 全量 **54 passed**;变异 **7/7** 检出;容量守卫 3 passed;
- 零曲率/β=0 逐位等价、β=1 等价 v37、β 单调与非法 β 拒绝;
- CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100);
- 未启动 Stage2/SID/Stage3/Stage4。
