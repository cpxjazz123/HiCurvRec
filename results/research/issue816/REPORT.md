# Issue #816 — 修复 v2 scale_audit 漏洞与补全必填项

## 改动

1. **scale_audit 漏洞修复**（`audit_ten.py::_v2_alignment_problems`）
   - `losses` 与 `grad_norm_share` 均必须至少含一个 `PRIMARY_LOSS_KEYS` 主项，缺失即 `UNVERIFIED`（不再因 `primary_share=0` 绕过比值检查）。
   - 同时检查 `losses` 标量比值与 `grad_norm_share` 比值：辅助/主项 >10 或辅助项梯度占比 >0.9 视为失衡。
   - 失衡豁免收紧：必须 `normalization_checked: true` **且**非空 `imbalance_note`；仅 `reviewed: true` 不再放行。

2. **parameter_alignment 必填项**
   - 对所有 `genrec.alignment/2` 证据（`paper` 与 `code`）必填。
   - 必须包含 4 个核心键：`batch_size`、`lr`、`step_per_epoch`、`loss_weights`；每项需有 `paper`/`candidate` 或 `reason`。
   - SKILL §5.1 明确：新树不得盲目沿用旧模板“全集累积梯度、每 epoch 1 次 step”，须优先对齐论文/作者的 per-batch 更新步频。

3. **动力学退化预警**（`evidence_warnings`）
   - `metrics.collision > 0.40` 或 `metrics.K_eff`/`k_eff <= 1.1` 时输出明确风险 warning；正式全链前先排查参数/尺度失配。

## 验证

- `pytest .agent/skills/ten-mechanism-repro/tests/test_audit_ten.py -q` → **21 passed**（新增 5 个 #816 用例：主项缺失×2、loss 标量失衡+结构化豁免、paper 路径四键、动力学退化 warning）。
- `audit_ten.py` 仓库审计 → **ALIGNED (20/20)**，MISALIGNED 0 / UNVERIFIED 0；v1 历史证据判定不变。

## 文件

- `.agent/skills/ten-mechanism-repro/SKILL.md`
- `.agent/skills/ten-mechanism-repro/scripts/audit_ten.py`
- `.agent/skills/ten-mechanism-repro/tests/test_audit_ten.py`
