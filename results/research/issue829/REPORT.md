# Issue #829 — AdaSID v2 重对齐（per-batch 更新、论文参数核对与量级审计）

## 论文核对（`arXiv:2604.23522v1`，无官方仓库）

- 实现细节披露的候选网格：`f_max∈{2.0,3.0}`、`η∈{[0.18,0.24,0.30],[0.14,0.19,0.24]}`、`(T_start,T_end)∈{(10000,200000),(3000,90000)}`、`λ_col^min∈{0.05,0.02}`、`λ_cf^max∈{0.25,0.35}`；最终值只在验证集选择，论文未打印。
- 目标：`L = L_rec + L_rq + λ_col(τ)L_col^ada + λ_cf(τ)L_cf`，`λ_col(τ)=1-(1-λ_col^min)τ`，`λ_cf(τ)=λ_cf^max τ`，`τ=clip((t-T_start)/(T_end-T_start),0,1)`。
- `L_cf` 为配对商品量化嵌入上的 InfoNCE-style 对比（论文未给温度）；`L_col^ada` 为 overlap depth / cosine hinge / semantic gate / load-adaptive strengthening 的组合。
- 通用训练超参（batch、lr、optimizer、scheduler）**未披露**；按冻结项目配方保留，并在 `parameter_alignment` 记录。

## 发现的失配与修复

| 项 | 旧值 | v2 |
|---|---|---|
| `λ_col^min` | 0.1（不在论文网格） | **0.05**（论文候选） |
| `λ_cf^max` | 0.1（不在论文网格） | **0.25**（论文候选） |
| 步频 | 每 epoch 累积、1 次 `optimizer.step()` | **per-batch**，3 步/epoch |
| τ 推进 | 按 epoch（重构后曾退化为 epoch 内 step，τ 恒 ≈0.0003） | **按全局优化步**，跨 epoch 推进 |

其余：`η=(0.18,0.24,0.30)`、`f_max=2.0`、`d_max=16`、margin 0.8/0.5、`L_col` 按 batch size 归一、固定正交 32→64 协同教师均为已记录的近似适配（写入 `information_loss`）。

## 改动

- `config/train_config.json` / `train_config.py`：新增 `SCHEDULE_EPOCHS=1000`。
- `adasid.py`：论文候选 λ 常量；`AdaSID.loss` 返回加权分项；新增 `O_pi`/`K_eff`/perplexity 码本诊断。
- `train_rqvae.py`：`optimizer.step()`/`scheduler.step()` 移入 batch 循环（3 步/epoch）；scheduler 与 τ 都按优化步计，τ 使用跨 epoch 的全局 step；新增 1-epoch 逐项梯度采集与 eval 期动力学记录。
- 新增 `scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`、`scripts/verify_reload.py`。
- `tests/test_adasid.py`：新增 4 个红→绿用例（论文 λ 候选、SCHEDULE 预算、per-batch step、码本诊断）。

## 验证

- `pytest tests -q` → **16 passed**（`results/research/issue829/PYTEST.txt`）。
- 独立参考指标（`results/research/issue829/alignment_metrics.json`）：candidate pairs / overlap depth / collision loss / λ schedules / InfoNCE / joint aux / 诊断误差 **0**；strengthening 1.19e-7（阈值 1e-6）。
- 1-epoch 量级审计：recon **4.709e-4**、quant **6.171e-4**、`λ_col·L_col` **0.0**、`λ_cf·L_cf` **6.445e-4**（raw L_cf 8.167、λ_cf≈6.3e-5）；加权梯度占比 recon **0.801**、quant **0.474**、collision 0、cf **0.00067**（总范数 1.908e-3）。无辅助项主导；`normalization_checked=true` + `imbalance_note` 说明 collision 项被语义门精确置零、cf 由 λ_cf(τ) 缩放。
- 100-epoch 动力学哨兵：τ **0.004→0.099**、λ_cf **0.001→0.025**；`L_col^ada` 在全部 eval **恒为 0**（所有候选对通过语义门），碰撞项未产生梯度；collision **0.231→0.320**（<0.40）；活跃码 **57 / 180 / 256**；perplexity 20.83/122.91/239.66；`O_pi` 0.334/0.721/0.892；`K_eff` **2.998 / 1.386 / 1.121**（min>1.1）。checkpoint 重载 `differing_items=0`。
- v2 证据（`schema: genrec.alignment/2`，`alignment.path: "paper"`，8/8 behaviors passed）：
  `results/research/issue354/mechanism_evidence/TIGER_2018_adasid_rq/alignment/0f4ac531e5fd__1c5731f603b0__issue829.json`
- `audit_ten.py` → **ALIGNED (20/20)**；AdaSID 当前 `ALIGNED`，无 dynamics warning（K_eff 1.121>1.1、collision 0.320<0.40），但报告已显式记录 collision 分支未激活的风险。

## 说明

- 按 Issue #829 未启动完整 1000-epoch Stage2 或 Stage3；仅单元测试、1-epoch 审计与 100-epoch 哨兵。
- 哨兵发现 `L_col^ada` 恒零：这是论文语义门在近似协同教师/冻结初始化下的真实动力学，不是归一化 bug；正式全链前需先诊断该分支为何未被激活。
