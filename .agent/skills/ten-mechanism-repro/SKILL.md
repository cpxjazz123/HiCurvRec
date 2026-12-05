---
name: ten-mechanism-repro
description: 机制复现的通用验收流程（本仓库的十机制复现程序使用）。当需要判断某个机制版本是否真正复现（机制对齐、真实路径生效、准入、冻结评估），或需要按该流程实施训练与归档时使用。机制清单、论文/代码映射、ARM、阈值、例外与进度都在项目资料中，Skill 正文不包含机制专属规则。
---

# 机制复现验收（通用流程）

## 1. 事实来源（先读项目资料，不要在 Skill 里找机制专属信息）

| 资料 | 内容 |
|---|---|
| `results/research/issue354/ACCEPTANCE.json` | 数据集与输入、Stage2/Stage3 冻结协议、碰撞闸门、验收线、证据目录、机制→ARM 清单、具名验收例外 |
| `reprodce_data/SOURCES.md` | 每个机制的论文版本、官方代码 commit、参考函数/公式、与实现树的对应关系 |
| `results/research/issue354/mechanism_evidence/` | 每个 Stage2 版本一份机制证据（schema 见该目录 README） |
| `results/research/issue354/REPORT_354.md` | 验收表、增补与缺口 |
| `results/research/issue354/V1_PROTOCOL_RUNS.md` | 过程日志 |
| `scripts/audit_ten.py` | 只读状态核算：按 SID 绑定版本、读证据、校验冻结协议 |

**Skill 不写死任何机制名、ARM、阈值或历史例外**；这些只从上表读取。修改验收口径时改 `ACCEPTANCE.json`，不要改本文件。

## 2. 两种工作模式（不可混用）

| 模式 | 允许 | 禁止 |
|---|---|---|
| 只读核查 | 读 GitHub/归档/证据，运行 `audit_ten.py`，写分析报告 | 训练、改树、commit、上传 |
| 获授权实施 | 改机制树、测试、commit+push、`stage2_start`/`stage3_start`、归档 | 跳过机制验收路径、伪造运行证据 |

## 3. 两条机制验收路径（正式 Stage2 之前必须完成）

### 路径 A：有作者代码
1. 在 `SOURCES.md` 固定论文版本、代码 commit、参考函数（符号级）。
2. 用**同一输入、同一权重/码本、同一上游梯度**分别运行作者实现与候选实现，比对前向输出与梯度；记录最大绝对误差与阈值。
3. 记录复现命令与产物路径。

### 路径 B：只有论文
1. 固定论文版本与公式/算法编号。
2. 用**与候选树无关的独立实现**在小样例上算参考值，与候选实现同输入比对前向与梯度。
3. 逐条记录论文未指定处的适配假设，并为每条假设给出可执行检查。

### 两条路径共同要求：真实路径证据
- 真实入口跑通并导出（例如 1 epoch 冒烟），记录 source digest 与 export manifest 哈希；
- 若涉及 checkpoint 重载或 SID 导出：用保存的 checkpoint 重载后重新导出，产物身份必须与训练末导出逐项一致；
- 机制在实际 batch 上生效（相关张量/损失项非零，且关闭机制后差异消失）。

`alignment.checked` 与 `real_path.checkpoint_reload_ok` 只有在上述证据齐全时才可置真。

## 4. 版本化判定（只认证据，不认名字）

每个正式 Stage2 版本按 `sid_sha256` 独立判定；状态语义固定，条件取 `ACCEPTANCE.json`：

| 状态 | 条件 |
|---|---|
| `REPRO_PASS` | 机制证据齐全 + 碰撞低于闸门 + 冻结协议校验通过 + 读数高于验收线 + 具名例外（若有）满足 |
| `REPRO_NEGATIVE` | 机制证据齐全、冻结评估完成，但读数未过线 |
| `METRIC_PASS` | 只有指标过线（协议通过），**没有机制证据**；只能写“指标过线”，不得写“复现成功” |
| `METRIC_BELOW_BAR` | 只有指标且未过线 |
| `PROTOCOL_FAIL` | 冻结协议字段不符（epoch/trainer/world 等） |
| `PROTOCOL_UNVERIFIED` | 协议字段缺失，无法核验 |
| `GATE_REJECT` | 碰撞达到或超过闸门（门槛外的测量单独标注，不计入通过） |
| `STAGE3_PENDING` | 碰撞过闸但尚无绑定该 SID 的评估 |

组状态：任一历史版本 `REPRO_PASS` 即整组 `REPRO_PASS`（后续失败不抹除）；否则任一 `METRIC_PASS` 即 `METRIC_PASS`；否则取最新版本状态。

## 5. 只读核查

```bash
python3 <skill>/scripts/audit_ten.py            # 组状态 + 最新版本
python3 <skill>/scripts/audit_ten.py --all-versions
python3 <skill>/scripts/audit_ten.py --init-evidence   # 为新版本补证据骨架（不覆盖）
```

脚本只读；`REPRO_PASS` 之外的任何状态都不得表述为复现成功。

## 6. 实施流程（获授权时）

1. 读 `SOURCES.md` 与论文 Markdown（`reprodce_data/md/`）；有代码的对照 `code/`。
2. 先写机制验收测试（路径 A/B），红→绿；同时产出真实入口与重载导出证据。
3. 只在机制树内改机制；路径/端口/冻结超参由框架拥有。
4. `python3 tools/commit_guard.py` → `commit.draft()`；每阶段 commit+push。
5. `stage2_start` → 指标记录 → 证据 JSON → `stage3_start`。
6. 解码轨迹与归档按项目脚本执行；源码漂移需显式重新认证并写入归档。
7. 更新验收表与过程日志，标注 SID、证据路径与归档编号。

## 7. 运行政策

- **同一版本只跑一次正式 Stage2**；不因分数低而调参重跑。
- 同一 Issue 内允许“机制修正后”的新版本；每版独立登记证据与结果，历史成功版本保留。
- 若新版本在真实路径上被证明与旧版本等价，复用旧正式结果并在证据里写明等价性依据。

## 8. 常见坑

- 只有指标过线的版本不是复现成功；先补机制证据。
- 冻结协议字段（trainer/epoch/world）缺失也算未核验，不得当作通过。
- 门槛外测量必须标注 out-of-gate，且不得进入组状态。
- 重载导出与训练末导出的 SID 哈希必须一致，否则真实路径证据无效。
- 不在 `/tmp/` 写文件；临时脚本放项目 `results/research/` 下。
