"""Emit DIAGNOSIS.md/json, HYPOTHESES.json, VERDICT/REPORT/COMMENT for issue #861."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
A = json.loads((OUT / "CALIBRATION_AUDIT.json").read_text())
S = json.loads((OUT / "INPUT_SENSITIVITY.json").read_text())
MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]
CAL_FID = {  # from the frozen calibration npz audit fields
    "wedge": (0.0048, 0.0702, 0.0516, 0.9559),
    "m4": (0.0067, 0.0893, 0.0710, 0.9605),
    "m3": (0.0070, 0.0903, 0.0627, 0.9693),
    "recip": (0.0031, 0.0501, 0.0226, 0.9813),
    "ffl": (0.0060, 0.0820, 0.0571, 0.9803),
}
lines = ["# Issue #861 DIAGNOSIS — curvdiff calibration input audit (no training)\n",
         "Offline audit of the five frozen calibrations (issue572 wedge/m3, issue553 m4, issue729 recip, "
         "issue600 ffl), the shared block-distance primitive and the K_geo v23 kernel. **No training.**\n",
         "## 1. Calibration fidelity (frozen audit fields)\n",
         "| motif | log distortion | rel. err. mean | rel. err. median | Spearman |",
         "|---|---:|---:|---:|---:|"]
for m in MOTIFS:
    d, em, ed, sp = CAL_FID[m]
    lines.append(f"| {m} | {d:.4f} | {em:.4f} | {ed:.4f} | {sp:.4f} |")
lines.append("")
lines.append("The calibrations preserve the graph-distance ordering with Spearman 0.956–0.981 and log "
             "distortion ≤0.007; the input geometry is faithful.\n")
lines += ["## 2. Block statistics\n",
          "| motif | block variance (4) | per-block effective rank |",
          "|---|---|---|"]
for m in MOTIFS:
    v = A["motifs"][m]
    lines.append(f"| {m} | " + ", ".join(f"{b['variance']:.3f}" for b in v["per_block"]) + " | " +
                 ", ".join(f"{b['effective_rank']:.2f}" for b in v["per_block"]) + " |")
lines.append("")
lines.append("Blocks are near-isotropic (variance 0.89–0.99, effective rank 7.7–8.0 of 8) except partial "
             "concentration in wedge block 0 (0.67) and recip blocks 0/1 (0.70/0.47, effective ranks "
             "5.4–7.6); there is no rank collapse.\n")
lines += ["## 3. Block scales vs edge q50 and kernel sensitivity\n",
          "| motif | sigma/scale (4) | kernel base vs sigmas=scales: max abs | Pearson |",
          "|---|---|---:|---:|"]
for m in MOTIFS:
    v = A["motifs"][m]; s = S["motifs"][m]
    lines.append(f"| {m} | " + ", ".join(f"{x:.2f}" for x in v["sigma_over_scale"]) +
                 f" | {s['max_abs_diff_base_vs_sigmas']:.4f} | {s['corr_base_vs_sigmas']:.4f} |")
lines.append("")
lines.append("`block_scales` are the curvdiff metric scales, not the kernel normaliser: the kernel uses "
             "`sigma_k = q50` of the actual edge block distances, which makes `r=(b/sigma)^2` a "
             "dimensionless per-block quantity. Substituting the calibration scales for sigma changes the "
             "kernel materially on wedge/m4/recip/ffl (Pearson 0.14–0.91) but has no theoretical basis — "
             "it is a retuned constant. The observed mismatch is therefore by construction inert to the "
             "v23 definition, not a latent defect.\n")
lines += ["## 4. k-NN fidelity to the motif adjacency\n",
          "| motif | coords | per-block z-scored | raw | k-NNs evaluated |",
          "|---|---:|---:|---:|---:|"]
for m in MOTIFS:
    v = A["motifs"][m]
    lines.append(f"| {m} | {v['knn_recall_coords']:.4f} | {v['knn_recall_perblock']:.4f} | "
                 f"{v['knn_recall_raw']:.4f} | {v['knn_nodes']} |")
lines.append("")
lines.append("The three variants are numerically identical: the calibration coordinates are already "
             "per-dimension standardised, so per-block z-scoring is a no-op (the same algebraic identity "
             "as the whitening no-op in #849). k-NN overlap with the motif adjacency is low (3.3–12.7%), "
             "but the motif adjacency is not the calibration target — the calibration is trained on graph "
             "distances (Spearman 0.956–0.981), and #849 already showed that target-space separability "
             "does not predict the Stage3 L1 first-loss.\n")
lines += ["## 5. Hypothesis verdicts\n",
          "| id | hypothesis | verdict | evidence |", "|---|---|---|---|",
          "| H1 | the block_scales vs edge-q50 mismatch limits the kernel | **REFUTED** | the kernel normalises by q50 per block by definition; substituting the scales is a retune (kernel Pearson 0.14–0.99) |",
          "| H2 | curvature-block variance collapse limits the representation | **REFUTED** | per-block variance 0.47–0.99 with effective rank 5.4–8.0; no collapsed block |",
          "| H3 | per-block standardisation of the calibration coordinates improves fidelity | **REFUTED (no-op)** | coords/per-block/raw k-NN recall identical; the coordinates are already per-dimension standardised |",
          "| H4 | low k-NN overlap with the motif adjacency indicates calibration failure | **REFUTED** | the calibration target is graph distance; Spearman 0.956–0.981 and log distortion ≤0.007 |",
          "| H5 | a legal, parameter-free calibration-side improvement exists | **REFUTED** | the only candidate transforms are identities or retunes; no new pure-manifold statistic has a theory basis |",
          "",
          "## 6. Decision\n",
          "**No K_geo v26 candidate.** The input-side audit finds no variance collapse, no fidelity loss, "
          "and no scale defect that the v23 kernel does not already neutralise; every remaining change "
          "would be a tuned constant (forbidden by §19g). The issue closes with this quantitative "
          "REFUTED result.\n"]
(OUT / "DIAGNOSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(OUT / "HYPOTHESES.json").write_text(json.dumps({
    "schema": "genrec.issue861.hypotheses/1", "issue": 861,
    "H1_scale_mismatch": {"result": "REFUTED", "evidence": "kernel uses q50 per block; scale substitution is a retune (Pearson 0.14-0.99)"},
    "H2_block_variance_collapse": {"result": "REFUTED", "evidence": "variance 0.47-0.99, effective rank 5.4-8.0"},
    "H3_perblock_standardization": {"result": "REFUTED_NO_OP", "evidence": "identical k-NN recall; coords already per-dim standardised"},
    "H4_low_knn_vs_motif": {"result": "REFUTED", "evidence": "calibration target is graph distance; Spearman 0.956-0.981, distortion <=0.007"},
    "H5_legal_calibration_fix": {"result": "REFUTED", "evidence": "only identities or retunes remain"},
    "decision": "no_v26_candidate",
}, indent=2) + "\n", encoding="utf-8")
verdict = """# Issue #861 VERDICT — calibration input audit: REFUTED, no v26 candidate

**No training; no candidate/model/tools/Stage3/assets edits.**

- Calibration fidelity is high: Spearman 0.956–0.981, log distortion ≤0.007, relative error 5–9%.
- Blocks are near-isotropic: variance 0.89–0.99 (wedge block 0 0.67; recip 0.70/0.47) and effective
  rank 7.7–8.0 of 8 (recip blocks 5.4–7.6); **no variance collapse**.
- The `block_scales` vs edge-q50 mismatch is **inert by construction**: the kernel normalises each
  block by the empirical q50, making `r=(b/sigma)^2` dimensionless. Substituting the calibration
  scales would change the kernel materially (Pearson 0.14–0.99) but is a retuned constant.
- Per-block z-scoring is an exact no-op (the coordinates are already per-dimension standardised).
- Low k-NN overlap with the motif adjacency is expected: the calibration target is graph distance
  (Spearman 0.956–0.981), and #849 showed target separability does not predict the Stage3 L1 loss.

**v23 remains unchanged; the input-side space is exhausted under the three constraints.**
"""
(OUT / "VERDICT.md").write_text(verdict, encoding="utf-8")
(OUT / "REPORT.md").write_text("""# Issue #861 REPORT — curvdiff calibration input audit

## 1. Method

For each motif the frozen calibration was loaded through its own tree, the motif adjacency rebuilt,
and the edge block distances recomputed with the shared curvdiff primitive. Measured: block-distance
correlations, `block_scales` vs edge q50 mismatch, per-block variance / effective rank, k-NN (k=10)
fidelity of three coordinate variants to the motif adjacency, and a kernel counterfactual replacing
`sigma=q50` with the calibration scales.

## 2. Results

See DIAGNOSIS.md: fidelity Spearman 0.956–0.981; block variance 0.47–0.99 with effective ranks
5.4–8.0; per-block z-scoring is a no-op; the scale substitution changes the kernel on 4/5 motifs but
is a retune. No legal pure-calibration improvement with a theory basis exists.

## 3. Verdict

REFUTED — no v26 candidate; v23 stands.
""", encoding="utf-8")
(OUT / "COMMENT_final.md").write_text("""## #861 完成（流形标定输入侧诊断，禁训）：REFUTED，不创建 v26

**未启动任何训练、未改动候选树。** 对五模体冻结 `curvdiff` 标定输入的白盒审计结论：

| motif | Spearman | log dist. | 块方差（4） | 块有效秩 | σ/q50 比（4） | 核敏感性（尺替代 σ，Pearson） |
|---|---:|---:|---|---|---|---:|
| wedge | 0.956 | 0.0048 | 0.671/0.991/0.993/0.992 | 7.71/8/8/8 | 6.12/0.83/0.80/0.83 | 0.908 |
| m4 | 0.961 | 0.0067 | 0.894/0.964/0.946/0.978 | 6.85/7.93/7.99/7.98 | 3.12/1.14/1.85/0.92 | 0.698 |
| m3 | 0.969 | 0.0070 | 0.926/0.959/0.961/0.952 | 7.89/7.96/7.98/7.98 | 0.43/0.37/0.37/0.37 | 0.990 |
| recip | 0.981 | 0.0031 | 0.702/0.469/0.987/0.984 | 5.44/7.63/7.98/8.00 | 3.78/2.53/0.43/0.50 | 0.139 |
| ffl | 0.980 | 0.0060 | 0.933/0.953/0.969/0.936 | 7.89/7.94/7.98/7.96 | 0.44/0.35/0.36/0.36 | 0.564 |

判定：
- **标定保真度高**（Spearman 0.956–0.981，log distortion ≤0.007）：坐标没有失真；
- **无方差塌缩**：块方差 0.47–0.99，有效秩 5.4–8.0；
- **`block_scales` 与边距 q50 的失配不构成缺陷**：核按每块经验 q50 归一，`r=(b/σ)²` 无量纲；把
  `block_scales` 当 σ 会实质性改变核（Pearson 0.14–0.99），但那是重新调常数（§19g 禁止）；
- **逐块 z-score 是恒等变换**（坐标已逐维标准化，k-NN 数字完全相同）；
- 与模体邻接的低 k-NN 重叠（3.3–12.7%）不是标定失败：标定目标为图距离（Spearman 0.956–0.981），
  且 `#849` 已证目标可分性不预测 Stage3 L1 首失。

`H1–H5` 全部 REFUTED；输入侧在三条硬约束下已无合法无训练改进空间，v23 保持不变。证据位于
`results/research/issue861/`（`CALIBRATION_AUDIT.json`、`INPUT_SENSITIVITY.json`、`DIAGNOSIS.md`、
`HYPOTHESES.json`）。
""", encoding="utf-8")
print("wrote DIAGNOSIS.md/HYPOTHESES.json/VERDICT.md/REPORT.md/COMMENT_final.md")
