---
name: ten-mechanism-repro
description: 十机制 RQ-VAE 复现（GeneRec #354）专用 skill。用于（a）只读核查十个机制的版本化验收状态（机制对齐、真实路径生效、Stage2 准入、冻结 Stage3）；（b）在有授权时实施训练与归档。资料在 /home/wlia0047/ar57/wenyu/GeneRec/reprodce_data。
---

# 十机制复现（GeneRec #354）

## 一、资料位置（论文 + 代码）

根目录：`/home/wlia0047/ar57/wenyu/GeneRec/reprodce_data/`
**来源清单（必须先读）**：`SOURCES.md` —— 每组固定论文版本、官方代码 commit、参考函数/公式与复现目标的对应关系。

| # | 机制 | 论文（主） | 原始 PDF | 官方代码 | 实现树 |
|---|---|---|---|---|---|
| 1 | LETTER | `md/01_LETTER.md` (2405.07314) | `papers/01_LETTER.pdf` | `code/LETTER/` | `reproduce/TIGER_2018_letter5_rq/` |
| 2 | CoST | `md/02_CoST.md` (2404.14774) | `papers/02_CoST.pdf` | — | `reproduce/TIGER_2018_cost3_rq/` |
| 3 | QuaSID | `md/03_QuaSID.md` (2603.00632) | `papers/03_QuaSID.pdf` | — | `reproduce/TIGER_2018_quasid2_rq/` |
| 4 | HG-Rec | `md/04_HG-Rec.md` (PMLR v306) | `papers/04_HG-Rec.pdf` | — | `reproduce/TIGER_2018_hgrec3_rq/` |
| 5 | Guided SID | `md/05_GuidedSID.md` (2609.22227) | `papers/05_GuidedSID_2609.22227.pdf` | —（CAT-ID2 为辅助参考） | `reproduce/TIGER_2018_guided_rq/` |
| 6 | DRQ | `md/06_DRQ.md` (2606.01844) | `papers/06_DRQ.pdf` | — | `reproduce/TIGER_2018_drqk_rq/` |
| 7 | R3-VAE | `md/07_R3-VAE.md` (2604.11440) | `papers/07_R3-VAE.pdf` | — | `reproduce/TIGER_2018_r3_rq/` |
| 8 | GRIT-VQ | `md/08_GRIT-VQ.md` (2602.01140) | `papers/08_GRIT-VQ.pdf` | — | `reproduce/TIGER_2018_grit3_rq/` |
| 9 | Rotation Trick | `md/09_RotationTrick.md` (2410.06424) | `papers/09_RotationTrick.pdf` | `code/rotation_trick/` @99104924 | `reproduce/TIGER_2018_rot2_rq/` |
| 10 | QINCo | `md/10_QINCo.md` (2401.14732) | `papers/10_QINCo.pdf` | `code/Qinco/` | `reproduce/TIGER_2018_qinco3_rq/` |

- 9 篇 md 由 arXiv LaTeX 源码经 pandoc 逐字转换；HG-Rec 无源码，公式按 PDF 原文人工重写。审计：`FORMULA_AUDIT.md`。
- 第 5 组论文身份已于 2026-12-05 更正为 arXiv:2609.22227；CAT-ID2（2511.01461）只作辅助参考，二者不得混用。

## 二、冻结口径与验收线

- 数据：Amazon-2018 Instruments。
- Stage2：1000 epoch、单卡全局 batch 4096、seed 42；SID 闸门：三码碰撞率 < 0.40 才可进 Stage3。
- Stage3 冻结协议：150 epoch、EVAL_START 75、beam 20、seed 42、单卡；trainer SHA `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`。
- **最终指标**：Stage3 `test_recall@10` 原始值 > **0.0845**（2018 口径）。辅助/近似/越闸诊断不计入。
- 归档六件套 + 台账 `results/research/issue139/r2_ledger.json`；汇报表 `results/research/issue354/REPORT_354.md`；过程日志 `V1_PROTOCOL_RUNS.md`。

## 三、两条机制验收路径（正式 Stage2 之前必须完成）

**无论走哪条路径，都要在真实 Stage2 入口与 checkpoint 重载导出上各留一份证据**，不能只靠单测。
证据写到 `results/research/issue354/mechanism_evidence/<ARM>/<sid_sha256>.json`（schema 见该目录 README）。

### 路径 A：有官方代码（LETTER、Rotation Trick、QINCo；CAT-ID2 仅辅助）

1. 固定 `SOURCES.md` 里的 commit 与函数（如 `rotation_trick@99104924::VQVAE.get_very_efficient_rotation`、`forward(rot=True)`）。
2. 用**同一输入、同一权重、同一码本、同一上游梯度**分别跑作者实现与候选实现，比对前向输出与梯度（逐张量、给最大绝对误差）。
3. 记录：commit、函数、输入构造、比对脚本路径、误差阈值与实测误差。

### 路径 B：只有论文（CoST、QuaSID、HG-Rec、Guided SID、DRQ、R3-VAE、GRIT-VQ）

1. 固定论文版本（arXiv id + 版本）与公式编号（见 `SOURCES.md`）。
2. 按公式用**独立实现**（不 import 候选树）在小样例上算参考值，与候选实现同输入比对前向与梯度。
3. 论文未指定的适配假设必须逐条记录（例如“累计 Q 的旋转如何推广到残余多层”“类别属性缺失时的退化路径”），并给出该假设的最小可执行测试。

### 两条路径共同的真实路径证据

- 真实入口：`reproduce/<ARM>/train_rqvae.py` 跑通并导出 SID（可用 1 epoch 冒烟），记录 source digest 与 export manifest；
- checkpoint 重载：用保存的 `rqvae_best.pth` 重载后重新导出 SID，与训练末导出逐项一致（SID sha256 相同）；
- 机制生效：在真实 batch 上检查机制相关张量/损失项非零且随开关变化（关闭机制时差异消失）。

`alignment.checked` 与 `real_path.checkpoint_reload_ok` 只有在上述证据齐全时才可置 true。

## 四、两种工作模式（不要混用）

| 模式 | 允许 | 禁止 |
|---|---|---|
| **只读核查**（定时任务/巡检） | 读 GitHub Issue/commit、读归档与 `audit_ten.py`、写分析报告 | 训练、改树、commit、上传 |
| **实施训练**（有授权） | 改 `reproduce/<ARM>/`、测试、commit+push、`stage2_start`/`stage3_start`、归档 | 跳过机制验收路径、伪造运行证据 |

规则辨析（重要）：
- **同一机制/同一版本只跑一次正式 Stage2**；不因分数低而调参重跑。
- **同一 Issue 内允许“机制修正后”的新版本**（如 #623→#625→#628→#630→#632 这条线），每个版本独立登记证据与成绩，历史成功版本不因后续失败被抹掉。
- 复用可比结果：若新版本与旧版本在真实路径上被证明等价，复用旧正式结果并在证据里写明等价性依据。

## 五、版本化状态（只认证据，不认名字）

每个 Stage2 版本（按 `sid_sha256`）独立判定：

| 状态 | 条件 |
|---|---|
| `REPRO_PASS` | 机制路径证据齐全（alignment.checked + real_path.checkpoint_reload_ok）且 collision<0.40 且冻结协议校验通过且 R@10>0.0845 |
| `REPRO_NEGATIVE` | 机制证据齐全、进了 Stage3，但 R@10≤0.0845 |
| `METRIC_PASS` | 只有指标：R@10>0.0845 且协议通过，**但没有机制证据**（只能写“指标过线”，不得写“复现成功”） |
| `METRIC_BELOW_BAR` | 有 Stage3、协议通过、R@10≤0.0845、无机制证据 |
| `GATE_REJECT` | collision≥0.40（`waive_collision` 只作 out-of-gate 测量记录） |
| `STAGE3_PENDING` | collision<0.40 且没有绑定该 SID 的 Stage3 |
| `PROTOCOL_FAIL` | 有 Stage3 成绩但协议字段不符（epoch/trainer sha/world size） |

组状态 = 任一历史版本 `REPRO_PASS` 即整组 `REPRO_PASS`（保留历史）；否则取最新版本状态并列出其它版本。
**HG-Rec 另有 #436 指定验收**：真实流形约束、零点梯度、逐层距离/残差对账、重载复算 SID、冻结 Stage3；#436 未满足时该组不得标成功。

## 六、状态核对（先做）

```bash
python3 /home/wlia0047/.claude/skills/ten-mechanism-repro/scripts/audit_ten.py
```

输出：每组「组状态 + 每版本 collision / Stage3 R@10 / 协议 / 机制证据 / generation」。
脚本只读；`PASS` 一词仅用于 `REPRO_PASS`，指标过线显示为 `METRIC_PASS`。
首次使用新版本时：

```bash
python3 .../audit_ten.py --init-evidence   # 为当前各版本生成证据骨架（不覆盖已有）
```

## 七、实施流程（有授权时）

1. 读机制与来源：`SOURCES.md` + `md/NN_*.md`；有代码的对照 `code/`。
2. 写机制验收测试（路径 A/B），先红后绿；同时补真实入口与重载导出的证据。
3. 改树只在 `reproduce/<ARM>/`；跑 `pytest`（Stage2 用 `genrec_env_v2` py3.9）。
4. `python3 tools/commit_guard.py` → eval `commit.draft()`；每阶段 commit+push。
5. `stage2_start` → 指标记录（§63）→ 机制证据 JSON → `stage3_start`。
6. `decode_trace.py`（必须 `genrec_env` py3.10）→ `upload_stage3.py`；源码漂移用 `--allow-binding-drift`。
7. 更新 `REPORT_354.md` 增补段与 `V1_PROTOCOL_RUNS.md`，标注 R2 编号、SID sha、机制证据路径。

## 八、当前状态（2026-12-05，指标口径）

指标过线（无机制证据，暂为 METRIC_PASS）：LETTER5 0.10225（R2 184）、CoST3 0.09668（R2 235）、QuaSID2 0.08994（R2 185）、GRIT3 0.08615（R2 186）。
未过线：HG-Rec3 0.06693（#436 验收另计）、Guided 0.07367、DRQ-K 0.07993。
闸门拒：R3 0.5667、Rotation2 0.4803、QINCo3 0.8513。
待补：上述每组的机制验收证据（`mechanism_evidence/` 目前为空骨架）——补齐后才可把对应版本升为 `REPRO_PASS`。

## 九、常见坑

- 归档重传必须同一 SID；`upload_stage3.py --generation` 指向该 SID 的代际。
- `decode_trace.py` 必须用 `genrec_env/bin/python3.10`。
- docling 默认 `do_ocr=True`，数字版 PDF 用 `reprodce_data/convert_noocr.py`。
- 六件套缺 `decode_trace_table.csv` 会被 `upload_stage3.py` 拒绝。
- 不在 `/tmp/` 写文件（§86）。
