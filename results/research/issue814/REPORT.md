# Issue #814 — 十机制复现验收方法改进

## 改动

1. **冻结边界 vs 可放松参数**（`SKILL.md` §5.1、`ACCEPTANCE.json::alignment_policy`）
   - 冻结：Amazon-2018 划分、`CODEBOOK_NUM=3`/`CODEBOOK_SIZE=(256,256,256)`/`CODEBOOK_DIM=32`（具名例外除外）、Stage3 评测协议。
   - 可放松并按论文/作者对齐：`batch_size`、`lr`/scheduler/warmup、每 batch `optimizer.step()`、输入归一化、loss 权重与温度。
   - 证据新增 `adaptation.parameter_alignment`（`alignment.path="code"` 时必填）与 `adaptation.adaptation_level`。

2. **1-epoch Loss / 梯度范数审计**（`SKILL.md` §5.2）
   - `scale_audit.losses` + `scale_audit.grad_norm_share`。
   - 辅助项梯度占比 >0.9 或辅助/主项比值 >10 时，必须写 `reviewed=true` 或 `imbalance_note`，否则 v2 证据判 `UNVERIFIED`；不再仅凭“loss 有限”放行。

3. **短程动力学哨兵**（`SKILL.md` §5.3）
   - `dynamics_sentinel.epochs`（建议 50–100）与 `metrics`（活跃码/perplexity/碰撞趋势/`O_pi`/`K_eff`）。
   - 缺失或过短只产生 warning，不改变 verdict，但正式运行前必须人工确认。

4. **近似适配标注**（`SKILL.md` §7、`audit_ten.py`）
   - `adaptation_level=exact|approximate_adaptation`；后者必须写 `information_loss`（伪标签、模态替换、隐参数不可核对等）。

5. **向后兼容**
   - 新规则仅对 `schema="genrec.alignment/2"` 生效；无 `schema` 的 v1 证据完全沿用原判定。
   - `audit_ten.py` 输出新增 `warnings` 字段；v1 判定不变。

## 验证

- `python3 -m pytest .agent/skills/ten-mechanism-repro/tests/test_audit_ten.py -q` → **16 passed**（原 9 个 + 新增 8 个 v2 用例，其中 1 个 legacy 回归）。
- `python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py` → **ALIGNED (20/20)**，MISALIGNED 0，UNVERIFIED 0；全部历史 `mechanism_evidence/` 判定未改写。

## 文件

- `.agent/skills/ten-mechanism-repro/SKILL.md`
- `.agent/skills/ten-mechanism-repro/scripts/audit_ten.py`
- `.agent/skills/ten-mechanism-repro/tests/test_audit_ten.py`
- `results/research/issue354/ACCEPTANCE.json`（`alignment_policy`）

> 注：既有的 HiD-VAE（#811）等证据为 v1，保持原 `ALIGNED`；后续新证据需按 v2 填写
> `adaptation_level`、`parameter_alignment`、`scale_audit` 与 `dynamics_sentinel`。
