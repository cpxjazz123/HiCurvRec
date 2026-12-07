---
name: ten-mechanism-repro
description: 判定论文机制是否在现有框架中正确实现的验收流程。只看机制对齐（前向/反向/停止梯度/选码与残差行为），不把正式训练、Stage3 或 Recall@10 当作验收条件；三种结论为 ALIGNED / MISALIGNED / UNVERIFIED。
---

# 机制对齐验收（十机制复现）

## 1. 完成条件

**机制对齐，工作就完成了。** 一个机制在真实运行路径上通过了参考行为对照，就判 `ALIGNED`，停止该组迭代。即使已有实验显示它在 Amazon 2018 上没有收益，这也是应当保留的复现结果。

正式 Stage2、冻结 Stage3、碰撞率与 Recall@10 只作为**实验记录**保存，**不参与验收判定**。

## 2. 事实来源（先读项目资料）

| 资料 | 内容 |
|---|---|
| `results/research/issue354/ACCEPTANCE.json` | `alignment` 验收口径、证据目录、机制→ARM→候选树、参考版本、具名例外；`alignment_policy` 冻结评测边界与可放松的机制耦合参数；`experiment_records` 只记录 Stage2/Stage3/指标 |
| `reprodce_data/SOURCES.md` | 每个机制的论文版本、官方代码 commit、参考函数/公式 |
| `reprodce_data/md/` | 论文 Markdown（公式逐字来源） |
| `reprodce_data/code/` | 官方代码浅克隆（有代码的机制） |
| `results/research/issue354/mechanism_evidence/<ARM>/alignment/` | 每个候选提交+配置+参考版本一份对齐证据 |
| `results/research/issue354/REPORT_354.md`、`V1_PROTOCOL_RUNS.md` | 验收表与过程日志 |
| `scripts/audit_ten.py` | 只读审计：按候选提交、实际启用配置和参考版本查找证据并给出三种判定 |

**证据必须来自 `reprodce_data`。** 每条对齐证据的 `reference.artifacts` 必须列出所依据的 `reprodce_data` 文件（论文 Markdown、作者代码文件或来源清单），带 `path` 与 `sha256`；`reference.id` 必须能在 `reprodce_data/SOURCES.md` 中找到。审计会重新计算文件哈希并拒绝缺失、越界或哈希不符的引用。

## 3. 两种工作模式（不可混用）

| 模式 | 允许 | 禁止 |
|---|---|---|
| 只读核查 | 读 GitHub/归档/证据，运行 `audit_ten.py`，写分析报告 | 训练、改树、commit、上传 |
| 获授权实施 | 改机制树、测试、commit/push、运行真实入口、写对齐证据 | 跳过对齐证据、伪造运行证据 |

## 4. 先定义要对齐的行为

每个机制先列出：

1. 论文公式/算法编号（`reprodce_data/md/`）与官方代码 SHA、函数（`reprodce_data/SOURCES.md`、`code/`）；
2. 在我们框架中必须保持的行为：相关前向、反向、停止梯度；涉及选码、残差或 SID 导出时，再验证对应行为；
3. 作者没有规定多层框架接法时：说明为什么必须适配、哪些数学行为必须保持、每条适配假设用什么可执行检查验证。

例：#632 的旋转算子与作者一致，只能证明算子对齐；要验收整个实现，还必须核对额外的逐层梯度项是否改变了论文要求保留的反传行为。

## 5. 两条机制验收路径

### 路径 A：有作者代码

1. 固定论文版本、代码 commit、参考函数（符号级）；
2. 用**同一输入、同一权重/码本、同一上游梯度**分别运行作者实现与候选实现，比对前向与反向，记录最大绝对误差与阈值；
3. 记录复现命令与产物路径。

### 路径 B：只有论文

1. 固定论文版本与公式/算法编号；
2. 用**与候选树无关的独立实现**在小样例上算参考值，与候选实现同输入比对前向与反向；
3. 逐条记录论文未指定处的适配假设，并为每条假设给出可执行检查。

### 共同要求：真实路径证据

- 在候选树的真实入口/真实 model forward-backward 路径上执行对照，不能只测孤立公式；
- 记录源摘要与运行命令；涉及选码/残差/SID 时再验证对应行为；
- 正式训练、Stage3、完整归档**不是**前置条件。

### 5.1 冻结评测边界 vs 可放松的机制耦合参数（Issue #814）

**必须冻结的公平评测边界**：

- 数据集划分：Amazon-2018 Instruments 的 train/valid/test；
- 输出码本规格：`CODEBOOK_NUM=3`、`CODEBOOK_SIZE=(256,256,256)`、`CODEBOOK_DIM=32`（具名例外除外）；
- Stage3 评测协议：150 epoch、seed 42、beam 20、`NO_EVAL=True`、`SKIP_TEST=False` 及冻结评估路径。

**允许按原论文/作者代码放松并对齐的机制耦合参数**：

- `batch_size`、`lr`/scheduler/warmup、每个 batch 执行 `optimizer.step()`（不强制每 epoch 仅更新一次）；
- 输入/特征归一化方式；
- loss 权重与温度 `τ`。

对齐证据必须显式记录（v2 对 `paper` 与 `code` 路径**都必填**）：

1. `adaptation.parameter_alignment`：逐项列出论文/作者值与本地值；必须包含 4 个核心耦合键：
   - `batch_size`
   - `lr`
   - `step_per_epoch`（明确是每 batch `optimizer.step()` 还是每 epoch 1 步）
   - `loss_weights`（每项含 `paper`/`candidate` 或 `reason`）
   任一关键键缺失或为空 → v2 证据 `UNVERIFIED`。有官方仓库时还要给出作者函数/参数位置。
2. `adaptation.adaptation_level`：`exact` 或 `approximate_adaptation`；后者必须写明 `information_loss`（如伪标签、模态替换、隐参数无法核对）。
3. 受单卡显存等硬约束的调整单独列出，并与论文/作者数值逐项对照。

**更新步频要求**：新复现树不得盲目沿用旧 `train_rqvae.py` 模板的“全集累积梯度、每 epoch 仅 `optimizer.step()` 一次”；须优先对齐原论文/作者代码的 per-batch 更新步频，并在 `step_per_epoch` 中写明。若确因显存/框架约束改为累积更新，必须给出理由与对优化动力学的影响说明。

### 5.2 1-epoch Loss 与梯度范数占比审计

仅"loss 有限、可导出、可重载"不足以放行。1-epoch 冒烟后必须记录：

- 各 loss 分项值（`scale_audit.losses`）；
- 各分项对核心可训练模块（如 encoder/rq/decoder）的梯度范数占比 `||∇L_i||₂ / ||∇L_total||₂`（`scale_audit.grad_norm_share`）。

判定规则：

- `scale_audit.losses` 与 `scale_audit.grad_norm_share` 都必须至少包含一个主项（`recon`/`reconstruction`/`codebook`/`commit`/`quant` 等），否则 v2 证据 `UNVERIFIED`；
- **同时**检查 loss 标量比值与梯度范数占比：辅助项/主项 >10，或辅助项梯度占比 >0.9，即视为失衡；
- 失衡时必须提供结构化核查：`normalization_checked: true` **且**非空 `imbalance_note`（说明输入归一化/MSE 口径与论文/作者对比结论）；仅写 `reviewed: true` 或任意字符串不放行；
- 不能仅凭"loss 有限"放行。

### 5.3 短程动力学哨兵（建议/闸门）

正式 1000-epoch 全链前建议先跑 50–100 epoch 诊断并写入 `dynamics_sentinel`：

- 各层活跃码数/占用率、perplexity、三码碰撞率趋势；
- 适用时的 `O_pi` / `K_eff`、有效秩或量化误差；
- `dynamics_sentinel.epochs` 应 ≥50；缺失或过短只产生 warning（不改变对齐判定），但必须在正式运行前人工确认；
- **退化预警**：当 `metrics.collision > 0.40` 或 `metrics.K_eff`（或 `k_eff`）`≤ 1.1` 时，审计必须输出明确风险 warning（参数/尺度失配或码本塌缩/过平滑），正式全链前先排查。

## 6. 三种结论

| 结论 | 条件 | 动作 |
|---|---|---|
| `ALIGNED` | 参考行为在真实路径上逐项通过；证据含 `reference.id`、`alignment.path`（`code`/`paper`）、非空 `behaviors` 且全部 `passed=true` | 立即验收，停止该组迭代 |
| `MISALIGNED` | 存在可验证的具体偏差：证据给出论文公式/作者函数、候选文件与行号、偏差描述、能复现偏差的检查 | 只有这种偏差进入修复；修复目标在查看指标前确定 |
| `UNVERIFIED` | 证据缺失、不完整、候选源码/配置已变（证据过期），或论文与作者代码存在未解释差异 | 写清缺口，留待核查；不得当作通过 |

`MISALIGNED` 的偏差描述必须能机械判定（例如“VJP 用了 R 而不是 R^T，见 `tests/...`”），不能只写“效果不好”。

## 7. 证据与审计

证据路径：

```
results/research/issue354/mechanism_evidence/<ARM>/alignment/<candidate>__<config>__<reference>.json
```

必备字段（v2；旧 v1 证据无 `schema` 时仍按原规则审计）：

```json
{
  "schema": "genrec.alignment/2",
  "candidate": {
    "tree": "stage2_RQ-VAE/reproduce/<ARM>",
    "commit": "<git commit touching the tree>",
    "source_digest": "<hash of .py outside tests + config>",
    "config_sha256": "<config/train_config.json hash>",
    "config": {"VQ_TYPE": "...", "...": "..."}
  },
  "reference": {
    "id": "arXiv:... / repo@commit::symbol",
    "artifacts": [
      {"path": "reprodce_data/md/09_RotationTrick.md", "sha256": "..."}
    ]
  },
  "verdict": "ALIGNED | MISALIGNED | UNVERIFIED",
  "adaptation": {
    "adaptation_level": "exact | approximate_adaptation",
    "information_loss": "approximate_adaptation 必填：伪标签/模态替换等造成的信息损失",
    "parameter_alignment": {
      "batch_size": {"paper": 128, "candidate": 4096, "reason": "single-card constraint"},
      "lr": {"paper": 0.0003, "candidate": 0.001, "reason": "frozen protocol"},
      "step_per_epoch": {"paper": "per batch", "candidate": "per batch", "reason": "issue #814/#816"},
      "loss_weights": {
        "recon": {"paper": 1.0, "candidate": 1.0},
        "align": {"paper": 1.0, "candidate": 1.0},
        "unique": {"paper": 2.0, "candidate": 2.0}
      }
    }
  },
  "alignment": {
    "path": "code | paper",
    "behaviors": [
      {"name": "...", "input": "...", "reference": "...", "candidate": "...",
       "max_abs_error": 0.0, "threshold": 1e-6, "passed": true, "artifact": "..."}
    ]
  },
  "scale_audit": {
    "losses": {"recon": 0.388, "align": 24.84, "pred": 14.60, "unique": 0.093},
    "grad_norm_share": {"recon": 0.02, "align": 0.90, "pred": 0.07, "unique": 0.01},
    "normalization_checked": true,
    "imbalance_note": "辅助项主导时的归一化/MSE 口径核查结论"
  },
  "dynamics_sentinel": {
    "epochs": 50,
    "metrics": {"active_codes": [256, 256, 256], "collision": 0.2, "O_pi": 0.99, "K_eff": 1.01}
  },
  "deviation": {"candidate_file": "...", "candidate_lines": "...",
                "deviation": "...", "check": "..."},
  "gap": "...",
  "experiment_records": {"sid_sha256": "...", "collision": 0.0, "r10": 0.0},
  "checked_at": "ISO-8601"
}
```

v2 额外审计规则（v1 证据不适用，保持历史判定）：

- `adaptation.adaptation_level` 必须存在且为 `exact` / `approximate_adaptation`；后者必须有非空 `information_loss`；
- `adaptation.parameter_alignment` 对 `paper` 与 `code` 路径都必填，且必须含 `batch_size`、`lr`、`step_per_epoch`、`loss_weights` 四个核心键；每项要有 `paper`/`candidate` 或 `reason`；
- `scale_audit.losses` 与 `grad_norm_share` 都必须至少含一个主项；loss 标量比值与梯度范数占比同时检查，辅助项/主项 >10 或辅助项梯度占比 >0.9 视为失衡；
- 失衡时必须 `normalization_checked=true` 且有非空 `imbalance_note`，否则 `UNVERIFIED`；仅 `reviewed=true` 不够；
- `dynamics_sentinel` 缺失或 `<50` epoch 只给 warning；`collision > 0.40` 或 `K_eff <= 1.1` 时必须输出退化风险 warning，正式运行前人工确认。

审计查找规则：

1. 解析候选树，计算 `source_digest` 与 `config_sha256`；
2. 只接受 `candidate.tree`、`source_digest`、`config_sha256` 与当前候选一致的证据；源码/配置变了，旧证据不匹配；
3. 校验 `reference.id` 出现在 `reprodce_data/SOURCES.md`，且每个 `artifacts` 路径都在 `reprodce_data` 下、sha256 与磁盘一致；
4. 对最新匹配证据套用第 6 节条件；
5. 组状态：任一历史有效 `ALIGNED` → 整组 `ALIGNED`（已完成，停止迭代）；否则取当前候选判定；无证据 → `UNVERIFIED`。

SID 只用于绑定可选的实验记录，**不参与验收查找**。旧的按 SID 命名的证据文件保留为历史，不作为新判定依据。

审计规则由以下用例锁定：

- v1：对齐但低分 → `ALIGNED`；高分但有机制偏差 → `MISALIGNED`；对齐证据不足/过期 → `UNVERIFIED`；
- v2：缺少 `adaptation_level`、`approximate_adaptation` 缺 `information_loss`、code 路径缺 `parameter_alignment`、缺 `scale_audit`、辅助项梯度主导且未核查 → `UNVERIFIED`；
- v2：`dynamics_sentinel` 缺失/过短只产生 warning，不改变 verdict；
- 旧 v1 证据（无 `schema`）保持原判定，全部历史归档不被改写。

## 8. 实施流程

1. 读 `SOURCES.md`、`reprodce_data/md/`，有代码的读 `reprodce_data/code/`；
2. 写机制对齐测试（路径 A/B），红→绿；
3. 在真实路径上执行前向/反向/停止梯度对照，记录行为与误差；
4. 1-epoch 冒烟同时做 loss / 梯度范数占比审计（`scale_audit`）；辅助项主导时写归一化核查结论；
5. 需要正式 1000-epoch 全链时，先跑 50–100 epoch 动力学哨兵（活跃码/碰撞趋势/`O_pi`/`K_eff`）；
6. 写 `alignment/*.json` 证据（v2：`adaptation_level`、`parameter_alignment`、`scale_audit`、`dynamics_sentinel`，含 `reprodce_data` 文件哈希）；
7. 运行 `python3 scripts/audit_ten.py`；`ALIGNED` 即完成该组；
8. `commit_guard` → `commit.draft()` → push；每阶段提交；
9. 需要实验记录时再跑正式 Stage2/Stage3，结果写入 `experiment_records`，不改变对齐判定。

## 9. 运行政策

- 对齐迭代可以产生新的候选提交；每个候选+配置+参考版本独立登记证据，历史 `ALIGNED` 保留。
- 同一机制版本不因指标低而重训；实验政策（一次正式 Stage2、无多种子、不调参）只约束实验记录。
- `MISALIGNED` 的修复目标必须在查看指标前固定；不得用指标反推“实现有 bug”。
- 不把 `METRIC_PASS` 或高分说成复现成功；唯一的成功是 `ALIGNED`。

## 10. 常见坑

- 只测公式、不测真实路径 → `UNVERIFIED`。
- 证据不引用 `reprodce_data`、哈希不符或路径越界 → `UNVERIFIED`。
- 候选源码/配置改了却复用旧证据 → `UNVERIFIED`（当前候选）；已完成的组仍保留 `ALIGNED`。
- 把“指标低”当机制缺陷，或把“指标高”当对齐 → 违反本流程。
- 仅凭“1-epoch loss 有限”放行 → 必须看 `scale_audit`；loss 与梯度占比的辅助/主项比值 >10 或辅助项占比 >0.9 时，未提供 `normalization_checked=true` + `imbalance_note` → v2 `UNVERIFIED`。
- 放松 batch/lr/每 batch 更新等机制耦合参数却不写 `parameter_alignment` → v2 `UNVERIFIED`（paper 与 code 路径都必填，四个核心键缺一不可）。
- 用伪标签/模态替换却标成 `exact`，或不写 `information_loss` → v2 `UNVERIFIED`。
- 动力学哨兵只看 epoch 数不看指标 → `collision > 0.40` 或 `K_eff <= 1.1` 时必须当退化风险处理。
- 在 `/tmp` 写文件；临时脚本放 `results/research/`。
