# Issue #897 REPORT — K_geo v27 机制实施（graphwedge，第一段，禁训）

## 1. 方法

1. 从唯一允许起点 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制到
   `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq`（排除 `__pycache__`）。
2. 新增 `curvdiff_v27.py`（可微块测地距离）、`zero_diag_v27.py`（显式零对角扩散）、
   `geokernel_v27_wedge.py`（v27 统一核）、`MECHANISM.md`、`scripts/build_target_v27.py`（第二段入口，未运行）、
   `tests/test_geokernel_v27_wedge.py`；仅修改 `train_rqvae.py` 的 `ARM_NAME`、目标路径、identity 校验与 head schema。
3. `model/*.py` 与源树逐字节比较；生成 `COPY_MANIFEST.json`（16 源文件逐文件 sha256）、
   `MECHANISM_DIFF.diff`、`TREE_SHA256SUMS.txt`、冻结输入 SHA。
4. 运行目标树全部 pytest 与真实 4 卡 gloo DDP smoke；不启动任何训练入口。

## 2. 结果

- 复制：16 源文件，15 个一致，1 个修改（`train_rqvae.py`）；新增 6 文件；`model/*.py` 4/4 零 diff。
- 机制测试：**12 passed**；目标树全量：**48 passed / 0 failed / 0 skipped**。
- 零曲率/零 gain：`K≡1` 且与欧氏 `build_arrays` 逐位相等；激活核 `K>0`、有限、按 caps 有界。
- DDP：4 进程全部 exit 0，`DDP_OK world=4 loss=1.63077152 coord=0.00829349`。
- 未训练；无 `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq` 产物。

## 3. 命令与墙钟

| 命令 | 结果 | 墙钟 |
|---|---|---:|
| `python3.9 -m pytest tests/test_geokernel_v27_wedge.py -q` | 12 passed | 3.49 s |
| `python3.9 -m pytest tests -q` | 48 passed | 6.66 s |
| `python3.9 -m torch.distributed.run --nproc_per_node=4 scripts/ddp_smoke.py` | DDP_OK world=4 | 11.34 s |
| `python3.9 results/research/issue897/build_manifest.py` | manifest ok | 1.24 s |

（复制后首次基线全量 36 passed / 151.35 s；见 `PYTEST_BASELINE.log`。）

## 4. 证据文件

- `COPY_MANIFEST.json`、`MECHANISM_DIFF.diff`、`TREE_SHA256SUMS.txt`、`MANIFEST.log`。
- `PYTEST_BASELINE.log`、`PYTEST_KERNEL.log`、`PYTEST_FULL.log`、`DDP_SMOKE.log`。
- 目标树 `MECHANISM.md`、`geokernel_v27_wedge.py`、`curvdiff_v27.py`、`zero_diag_v27.py`、`scripts/build_target_v27.py`。

## 5. 边界

- 第一段只做实施与只读/DDP smoke；不启动 Stage2/SID/Stage3/Stage4，不调用 `stage2_start`/`launcher.launch`。
- 未生成 v27 全量 coords/identity（`scripts/build_target_v27.py` 留待第二段授权后执行）。
