## 任务定位（两段式工作流 — 第一段：最终论文级可复现核验，严禁启动 Stage2/3 训练）

#853（`K_geo v25` RQ-VAE 对齐侧诊断 + 五模体 `v23` 论文级汇总，禁训）已完成并关闭：
- 白盒对齐侧审计确认：在冻结 `model/*.py`（零 diff）与三条硬性数学约束下，由于 `x_q = x + (x_q - x).detach()` 使码本梯度恒为 `0`、graph 梯度与 recon 梯度在编码器上系统性冲突（`cosine = -0.358 .. -0.960`）、且 L1 前缀已占目标可表达方差的 `76–93%`，对齐侧全部 6 条假说（`H1–H6`）均定量证伪（`REFUTED`）；
- 结合 `#849`（核构建与扩散算子层 `H1–H5` 全部 `REFUTED`），**`K_geo v23` 已从核构建侧与 RQ-VAE 对齐侧双重确立为合法通路帕累托最优前沿**；
- 五模体 `v23` 论文级实跑全链已全部 `PASS` 归档（`SUMMARY_V23.json` / `SUMMARY_V23.md`）：
  - `graphwedge`：`TIGER_2018_graphwedge_geokernel_v22_rq`（`5ba9ae1218`）→ `2,497`（`+46` vs `#501`，R2 `428`）
  - `graphm4`：`TIGER_2018_graphm4_geokernel_v20_rq`（`94caa70ce9`）→ `2,372`（`+66` vs `#495`，R2 `425`）
  - `graphm3`：`TIGER_2018_graphm3_geokernel_v23_rq`（`a628e57d0d`）→ `2,414`（`+112.67` vs `#653`，`+48` vs `#579`，R2 `431`）
  - `graphrecip`：`TIGER_2018_graphrecip_geokernel_v23_rq`（`967e3b6238`）→ `2,289`（`+54.67` vs `#719`，`+7` vs `#729`，R2 `432`）
  - `graphffl`（有向）：`TIGER_2018_graphffl_geokernel_v23_rq`（`a29c6a4015`）→ `2,292`（`+13.00` vs `#700`，R2 `433`）

本 Issue 为 **最终收口核验（禁训）**：在不启动任何训练、不改动 5 个已定稿候选树与 `model/*.py` 的前提下，做一次“单一共享公式源码 → 5 个冻结臂真实目标”的端到端可复现性审计，为论文提供无懈可击的审稿级证据。

---

## 1. 核验任务（无训练、不改候选树）

1. **单一共享 `K_geo v23` 参考算子 vs 5 个冻结臂逐项对齐核验**
   - 直接在 `results/research/issue<编号>/` 内编写独立只读复验脚本，只实现**一份**纯流形 `K_geo v23` 统一公式（零手调常数、零模体分支、零查表、零 `K_- * K_+`）；
   - 将该同一份公式依次绑定 5 个模体的冻结校准与邻接矩阵，离线重算 5 个模体的核权重 `weights` 与目标坐标 `coords`，并与 `#853 SUMMARY_V23.json` 中登记的 5 份冻结目标（`59a717cc079a`、`7fbf2a332130`、`d9ae32121a5c`、`e662d6d174a6`、`e2db5b2807ce`）逐项核对：
     - 核权最大绝对误差、坐标 Procrustes 残差、有效秩、零曲率退化 `K≡1`（`<1e-12`）与正定去自环校验。
2. **`SUMMARY_V23.json` 与 5 份 Stage4 / R2 / `model/*.py` 证据一致性总检**
   - 核验 5 个最终候选树的 `model/*.py`（共计 20 个文件）全部与各自源基线 `stage2_RQ-VAE/graphcoord/TIGER_2018_<motif>_rq/model/*.py` SHA-256 逐字节一致；
   - 核验 `SUMMARY_V23.json` 中 5 个臂的 Git SHA、SID SHA、Stage3 `hits@10`/`R@10`/`NDCG@10`、Stage4 审计 `verdict=PASS` & `archive_ready=true` 及 R2 目录/账本（`results/research/issue139/r2_ledger.json`）100% 一致无遗漏。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

---

## 3. 验收清单

1. 产出 `VERIFY_V23.json` 与 `VERIFY_V23.md`，记录单一共享公式重算 5 模体目标的逐项误差与 `model/*.py` 20/20 零 diff 核验结果；
2. 产出 `LEDGER_CROSSCHECK.json`，确认 `SUMMARY_V23.json` 与 5 份 Stage4 审计、5 份 R2 归档、5 份 replay 全部一致；
3. 运行只读核验测试全部通过后关闭本 Issue。

