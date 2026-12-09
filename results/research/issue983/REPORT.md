# Issue #983 Stage2 确定性基础设施报告

日期:2026-12-09。只做基础设施与 10-epoch 级验证,未启动正式 Stage2/Stage3。

## 交付

| 文件 | 内容 |
|---|---|
| `tools/research/determinism/core.py` | seed/strict/TF32、loader generator/worker、KMeans 工厂 + threadpool、state/loss/SID/first-batch 哈希、`determinism_block` |
| `tools/research/determinism/run_det.py` | 最外层子进程设置 cuBLAS/OpenMP/PYTHONHASHSEED,导入 torch 前生效;`--tree/--seed/--epochs/--out`;重定向结果目录;调用任意 ARM 的 `main()` |
| `tools/research/determinism/hooks.py` | `(seed,epoch,step)` 派生 generator + 各 ARM 机制随机点登记 |
| `tools/research/determinism/DETERMINISM_TEMPLATE.md` | Phase A 闸门、`PHASE_A_COMPARE.json`、`determinism` 证据块 |
| `.github/ISSUE_TEMPLATE/mechanism.md` | 机制 Issue 强制 Phase A 检查表 |
| `tools/research/determinism/tests` | 2 passed |

## Phase A(2×10 epoch,独立进程,seed 42)

| ARM | first_batch | init | epoch-loss | SID | verdict |
|---|---|---|---|---|---|
| `TIGER_2018_base_rq_deterministic_calib_rq` | `2fbf28ca…` | `bfb38dd0…` | `08bdcd3a…` | `8bdbffcc…` | PASS |
| `TIGER_2018_simcit_rq` | `ba131fb8…` | `18e03f79…` | `e8e28807…` | `58881ffb…` | PASS |

`PHASE_A_COMPARE.json` 的四个字段两边逐位一致;无 `DIVERGENCE` 残余 op。
SimCIT 覆盖 Gumbel 噪声 + KMeans 初始化;base 覆盖 RQ 码本 KMeans。

## 运行时代价

- 严格 base 10 epoch:**6.035 / 5.966 s**(约 0.60 s/epoch,含单线程 KMeans)。
- 同 ARM FAST/TF32:5.771 s;严格约 **+4%**(Stage2)。
- 参考 #975:Stage3 确定性模式(compile 关闭)约 2.5× FAST;Stage2 的额外代价主要来自单线程 sklearn,不改变 GPU 训练。

## 边界

- 未修改 `baseline/TIGER_2018_base_rq` / 任何已验收树的机制代码;代表性 ARM 的 `model/*.py` 零 diff。
- 本 Issue 不重跑已验收的 HG-Rec/CoST 等;正式 Stage2 仍须在机制 Issue 中通过 Phase A 后单独授权。
- `run_det.py --fast` 仅用于测速,不是 Phase A 判定。
