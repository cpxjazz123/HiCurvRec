# Issue #902 REPORT — K_geo v29 机制实施（graphwedge，第一段，禁训）

## 1. 方法

1. 从唯一允许起点 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制到
   `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v29_rq`（排除 `__pycache__`）。
2. 新增 `curvdiff_v29.py`、`zero_diag_v29.py`、`geokernel_v29_wedge.py`、`MECHANISM.md`、
   `scripts/build_target_v29.py`（第二段入口，未运行）、`tests/test_geokernel_v29_wedge.py`；
   仅修改 `train_rqvae.py` 的 `ARM_NAME`、目标路径、identity 校验与 head schema。
3. `model/*.py` 与源树逐字节比较；生成 `COPY_MANIFEST.json`、`MECHANISM_DIFF.diff`、
   `TREE_SHA256SUMS.txt`、冻结输入 SHA。
4. 目标树全部 pytest 与真实 4 卡 gloo DDP smoke；不启动任何训练入口。

## 2. 结果

- 复制：16 源文件，15 个一致，1 个修改（`train_rqvae.py`）；新增 6 文件；`model/*.py` 4/4 零 diff。
- 机制测试：**13 passed**；目标树全量：**49 passed / 0 failed / 0 skipped**。
- `phi_r(1)=0`；零曲率/零 gain：`K≡1` 且与欧氏 `build_arrays` 逐位相等；激活核 `K>0`、有限、按 caps 有界。
- DDP：4 进程全部 exit 0，`DDP_OK world=4 loss=1.63077152 coord=0.00829349`。
- 未训练；无 `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v29_rq` 产物。

## 3. 命令与墙钟

| 命令 | 结果 | 墙钟 |
|---|---|---:|
| `python3.9 -m pytest tests/test_geokernel_v29_wedge.py -q` | 13 passed | 3.65 s |
| `python3.9 -m pytest tests -q` | 49 passed | 89.33 s |
| `python3.9 -m torch.distributed.run --nproc_per_node=4 scripts/ddp_smoke.py` | DDP_OK world=4 | 33.57 s |
| `python3.9 results/research/issue902/build_manifest.py` | manifest ok | 1.5 s |

## 4. 证据文件

- `COPY_MANIFEST.json`、`MECHANISM_DIFF.diff`、`TREE_SHA256SUMS.txt`、`MANIFEST.log`。
- `PYTEST_KERNEL.log`、`PYTEST_FULL.log`、`DDP_SMOKE.log`。
- 目标树 `MECHANISM.md`、`geokernel_v29_wedge.py`、`curvdiff_v29.py`、`zero_diag_v29.py`、`scripts/build_target_v29.py`。

## 5. 边界

- 第一段只做实施与只读/DDP smoke；不启动 Stage2/SID/Stage3/Stage4。
- 未生成 v29 全量 coords/identity（`scripts/build_target_v29.py` 留待第二段授权后执行）。
