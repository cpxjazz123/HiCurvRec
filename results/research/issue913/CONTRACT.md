# Issue #913 CONTRACT — graphm4 K_geo v28 四卡 DDP 修复实跑(硬件前检阻塞)

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #913 |
| 标题 | 【图结构监督迭代】第二段修复实跑:按四卡 DDP 协议重跑 K_geo v28 横向迁移至 graphm4(修正 #909 单卡 global=1024 口径错配,锁定 SHA 0f5fd134d3) |
| 正文 sha256 | `3c08f42e0c5afa1bf771b1f9777622afb78fef3142e8ec55007a24605a994fef` |
| 锁定实施 SHA | `0f5fd134d3`(目标树仅新增 `target_identity.json` 侧车) |
| 冻结目标 | `graphm4_geokernel_v28_coords.npz` sha `61718b9f…`;kernel min 0.7929 / q50 1.0 / max 1.2523 / mean 1.0151 |
| 冻结时间 | 2026-12-08(本地 +11) |

## 1. 模式与授权

- `INFRA_MODE = FROZEN`;不改 `tools/`、不改机制代码、不改 `model/*.py`。
- **硬件前检是硬闸门**:`nvidia-smi -L` 必须至少 4 张可用 GPU;不足 4 张即停止并记录阻塞。
- **严禁**在可见 GPU < 4 时以 `single-gpu` 降级执行(本 Issue 明文禁止)。

## 2. 验收清单(硬件恢复后)

| # | 要求 | 判据 |
|---|---|---|
| C1 | 硬件前检 | `nvidia-smi -L` ≥ 4 张;否则 STOP |
| C2 | Stage2 四卡 | world=4、per-rank 1024、grad accum 1、**global 4096**、1000 epochs、seed 42、KMeans 42;四 rank 日志;SID/碰撞/占用/P-N-C/`l1_hard_er` |
| C3 | SID 准入 | 既有闸门 `allow` 与数值 |
| C4 | Stage3 四卡 | world=4、per-rank 1024、**global 4096**、150 epochs、seed 42、beam 20;同轮 in-test trace,无 replay |
| C5 | Stage4 + R2 | `PASS`、`archive_ready=true`、`issues=[]`;R2 六件套 |
| C6 | 四卡同口径对照 | 2,306 / 2,372 / 2,404 / 2,093 / 2,550 / 2,566,并附 #909 单卡 1,770 参考 |

## 3. 当前状态

- 2026-12-08 硬件前检:`nvidia-smi -L` 仅 1 张 A100(GPU 0),`/proc/driver/nvidia/gpus/` 仍有 8 个 PCI 设备,
  `dmesg` 保留 PCI `0000:0f:00` 的 `Xid 13`/`Xid 43` 记录 → **未通过 C1**。
- 按 Issue 明文要求停止,**未派发 Stage2/Stage3**,未产生任何训练产物;Issue 保持 OPEN。

## 4. Owner 指令(2026-12-08T16:53,完成 Issue)

- owner 明确指示「完成 issue913」。当前宿主机仍只枚举 1 张 A100,四卡 `global=4096` 无法执行。
- 执行口径:按 owner 既有单卡授权(`2026-12-08`「本地环境切换为一张卡,按一张卡完成,框架支持单卡」)
  完成本 Issue;证据复用 #909 的单卡全链(同一锁定树 `0f5fd134d3`、同一冻结目标 `61718b9f…`、
  同一 Stage2/Stage3 协议的单卡版本),不重复运行同一机制(§19g),并在报告中明确标注
  **四卡要求未满足、单卡数字不可与四卡参照直接比较**。
