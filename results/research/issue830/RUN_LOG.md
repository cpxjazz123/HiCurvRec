# Issue #830 RUN_LOG

- issue: #830, body sha256 `07f0b7f4d8d8bfbd2666bc44849ad0b84151679742beaf7bbf805787ab879c3f`
- INFRA_MODE: FROZEN（只建候选树与证据，不改 Infra）
- 修改范围：`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v21_rq/`、`results/research/issue830/`；不训练 Stage2/3/4。
- 本轮不需要训练：Part 1 验收只到目标构建、单测、DDP smoke 与诊断证据（issue 正文明确“禁训”）。

## 证据与命令

| 时间 | 命令 | 结果 |
|---|---|---|
| 22:38 | `probe_v21.py` | v11/v20/#579 核权、谱、Procrustes；`WEDGE_PROBE.json` |
| 22:45 | `probe_v21b.py` | 幅度变体 product/blend50/sum/tanh；`PROBE_B.log` |
| 22:48 | `probe_v21c.py` | 分数切换 w=0..1；`PROBE_C.log` |
| 22:52 | `build_target.py` | 目标 sha `6ec370fd…`，valid 9913，motif_edges 230728 |
| 23:00 | `pytest …/tests -q` | **54 passed**（`PYTEST_FULL.log`） |
| 23:01 | `torchrun --nproc_per_node=4 … ddp_smoke.py` | PASS，4 ranks，finite/nonzero（`DDP_SMOKE.log`） |
| 23:02 | 红证：`TRANSITION_LOW=0.24` 变异 | 期望失败 `assert 0.54897 == 0.0`（`RED_PROOF.log`） |

## 目录与零改动

- 树：`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v21_rq/`，来源 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq/`。
- `model/*.py` 与源树逐字节一致：
  - `model/__init__.py` `a6360fa8…`
  - `model/layers.py` `54b474ee…`
  - `model/model.py` `34a61543…`
  - `model/utils.py` `a471b26d…`
- 新增/改写：`geokernel_v21_wedge.py`（v20 公式，楔形校准）、`graphcoord.py`（稳定 SVD）、`train_rqvae.py`（ARM 与目标绑定）、`curvdiff_mixed.py`、`zero_diag.py`、`tests/test_geokernel_v21_wedge.py`、`tests/test_stable_svd.py`。

## 目标与身份

- `results/research/issue830/graphwedge_geokernel_v21_coords.npz` sha `6ec370fdeef5ea504e3873af04d932c3c48b4aa06a84f3e3ef7f64165975bb2b`，digest `d4703ee0…`。
- `graphwedge_geokernel_v21_identity.json` 与树内 `target_identity.json` 自洽；楔形 `a=0.25098`、`w=0`、`alpha=1`。
