---
name: ten-mechanism-repro
description: 十机制 RQ-VAE 复现（GeneRec #354）专用 skill。当需要核对/推进 LETTER、CoST、QuaSID、HG-Rec、Guided(CAT-ID2)、DRQ、R3-VAE、GRIT-VQ、Rotation Trick、QINCo 十个机制的 Stage2/Stage3/归档状态，或需要读取论文与官方代码时使用。数据在 /home/wlia0047/ar57/wenyu/GeneRec/reprodce_data。
---

# 十机制复现（GeneRec #354）

## 一、资料位置（论文 + 代码）

根目录：`/home/wlia0047/ar57/wenyu/GeneRec/reprodce_data/`

| # | 机制 | 论文文件 | 原始 PDF | 官方代码 | 实现树 |
|---|---|---|---|---|---|
| 1 | LETTER | `md/01_LETTER.md` | `papers/01_LETTER.pdf` | `code/LETTER/` | `reproduce/TIGER_2018_letter5_rq/` |
| 2 | CoST | `md/02_CoST.md` | `papers/02_CoST.pdf` | —（无官方仓库） | `reproduce/TIGER_2018_cost3_rq/` |
| 3 | QuaSID | `md/03_QuaSID.md` | `papers/03_QuaSID.pdf` | — | `reproduce/TIGER_2018_quasid2_rq/` |
| 4 | HG-Rec | `md/04_HG-Rec.md` | `papers/04_HG-Rec.pdf` | — | `reproduce/TIGER_2018_hgrec3_rq/` |
| 5 | Guided SID (CAT-ID2) | `md/05_GuidedSID_CAT-ID2.md` | `papers/05_GuidedSID_CAT-ID2.pdf` | `code/CAT-ID2/` | `reproduce/TIGER_2018_guided_rq/` |
| 6 | DRQ | `md/06_DRQ.md` | `papers/06_DRQ.pdf` | — | `reproduce/TIGER_2018_drqk_rq/` |
| 7 | R3-VAE | `md/07_R3-VAE.md` | `papers/07_R3-VAE.pdf` | — | `reproduce/TIGER_2018_r3_rq/` |
| 8 | GRIT-VQ | `md/08_GRIT-VQ.md` | `papers/08_GRIT-VQ.pdf` | — | `reproduce/TIGER_2018_grit3_rq/` |
| 9 | Rotation Trick | `md/09_RotationTrick.md` | `papers/09_RotationTrick.pdf` | `code/rotation_trick/` | `reproduce/TIGER_2018_rot2_rq/` |
| 10 | QINCo | `md/10_QINCo.md` | `papers/10_QINCo.pdf` | `code/Qinco/` | `reproduce/TIGER_2018_qinco3_rq/` |

- 9 篇 md 由 arXiv LaTeX 源码经 pandoc 逐字转换；HG-Rec 无源码，公式按 PDF 原文人工重写。审计见 `reprodce_data/FORMULA_AUDIT.md`。
- arXiv 源码在 `reprodce_data/src/<id>/`，pandoc 二进制 `reprodce_data/bin/pandoc-*/bin/pandoc`。
- 论文读法：优先 `md/`（公式可复制），需要页码/图表时读 `papers/*.pdf`。

## 二、复现口径（冻结）

- 数据：Amazon-2018 Instruments（`results/stage0_build_parquet_2018/`、`stage1_GeneEmbedding/output_2018/sentence_t5.npy`）。
- Stage2：`reproduce/<ARM>/` 树内原地修改；1000 epoch、单卡全局 batch 4096、seed 42；**同一机制只跑一次**，禁止调参/多种子/消融（CLAUDE.md §19g）。
- SID 闸门：三码碰撞率 < 0.40 才允许 Stage3（§89）；量化误差与有效秩只记录告警。
- Stage3：冻结协议 150 epoch、EVAL_START 75、beam 20、seed 42；单卡。
- **验收线：Stage3 `test_recall@10` 原始值 > 0.0845**（§25 的 2018 口径）。辅助/近似/越闸诊断不计入。
- 归档：六件套（Stage2 源码、item_sids.json、rqvae_best.pth、recall.json、decode_trace.npz、decode_trace_table.csv），台账 `results/research/issue139/r2_ledger.json`。
- 汇报表：`results/research/issue354/REPORT_354.md`（含 2026-12-05 SID 绑定复核）；过程日志 `results/research/issue354/V1_PROTOCOL_RUNS.md`。

## 三、状态核对（每次先跑）

```bash
python3 /home/wlia0047/.claude/skills/ten-mechanism-repro/scripts/audit_ten.py
```

输出每个机制「最新正式 Stage2 SID 的碰撞率 + 与该 SID sha256 绑定的最佳 Stage3 R@10 + generation」。
**只认 SID 绑定结果**：同名变体不同代的成绩不得混用；历史表中 CoST 0.0781 / QuaSID 0.0780 / GRIT 0.9998 属旧树，已被 SID 绑定复核取代。

判定规则：
- collision ≥ 0.40 → `GATE_REJECT`（不得无 waiver 进 Stage3）。
- R@10 > 0.0845 → 过线；否则未过线。
- 无 Stage3 且 collision < 0.40 → 待跑 Stage3。

## 四、推进流程

1. **读机制**：`reprodce_data/md/NN_*.md` 找机制核心方程；有官方代码的对照 `code/`。
2. **改树**：只在 `stage2_RQ-VAE/reproduce/TIGER_2018_<arm>_rq/` 内改机制；路径/端口/导出/冻结超参由框架拥有（§66-68）。
3. **测试**：`/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest <tree>/tests -q`（Stage2 用 py3.9；Stage3/解码用 `genrec_env` py3.10）。
4. **提交**：`python3 tools/commit_guard.py` 后走 eval `commit.draft()`；每阶段 commit+push。
5. **Stage2**：MCP `stage2_start`（`source_dir: reproduce/<ARM>`）；日志在 `_runs/<run_id>/<ARM>/result/logs/`。
6. **指标**：导出后写 `results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid_sha256>.json`（§63）。
7. **Stage3**：MCP `stage3_start`（`item_sids`: 当前 run 的 item_sids.json）。只有 owner 明确要求才能 `waive_collision: true`，且记 out-of-gate。
8. **归档**：`results/research/issue139/decode_trace.py <ARM> --generation <gen>`（必须用 `genrec_env/bin/python3.10`）→ `upload_stage3.py <ARM> --generation <gen>`；源码漂移时 `--allow-binding-drift` 并把漂移写入归档。
9. **更新表**：把结果追加进 `REPORT_354.md` 的增补段与 `V1_PROTOCOL_RUNS.md`，标注 R2 编号与 SID sha。

## 五、当前状态（2026-12-05，SID 绑定）

过线：LETTER5 0.10225（R2 184）、CoST3 0.09668（R2 235）、QuaSID2 0.08994（R2 185）、GRIT3 0.08615（R2 186）。
未过线：HG-Rec3 0.06693、Guided 0.07367、DRQ-K 0.07993。
闸门拒：R3 0.5667、Rotation2 0.4803、QINCo3 0.8513。
缺口：QINCo3 未实现 spectral-norm 恢复；R3 / Rotation2 已按 §19g 判负；三份早期归档（184/185/186）已补齐第六件。

## 六、常见坑

- 归档重传需要 **同一 SID**：`upload_stage3.py --generation` 必须指向该 SID 对应的代际，否则 ledger 键不同会新开编号。
- `decode_trace.py` 必须用 `genrec_env/bin/python3.10`；用 genrec_env_v2 会因 torchvision/torch 不匹配失败。
- docling 默认 `do_ocr=True`，数字版 PDF 会白跑 OCR；转换用 `reprodce_data/convert_noocr.py`（OCR off）。
- 归档用六件套规则校验，缺件会 `ValueError: missing derived decode-trace table`。
- 不在 `/tmp/` 写任何文件（§86）；临时脚本放 `results/research/<issue>/`。
