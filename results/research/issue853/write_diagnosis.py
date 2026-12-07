"""Emit DIAGNOSIS.md and HYPOTHESES.json for issue #853 from the audit JSONs."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]
audits = {m: json.loads((OUT / f"audit_{m}.json").read_text()) for m in MOTIFS}
summary = json.loads((OUT / "SUMMARY_V23.json").read_text())
rows = {r["motif"].replace("graph", ""): r for r in summary["rows"]}


lines = []
lines.append("# Issue #853 DIAGNOSIS — RQ-VAE alignment-side L1 bottleneck + five-motif v23 close-out\n")
lines.append("Offline white-box audit of the frozen v23 Stage2 checkpoints (forward/backward on 2,048 valid training "
             "items; full-coverage audit loss over all valid items) and the five-motif paper-level summary. "
             "**No Stage2/SID export/Stage3/Stage4 run in this issue.**\n")
lines.append("## 1. Alignment-side audit (frozen v23 checkpoints)\n")
lines.append("| motif | graph Huber (all valid) | head input | graph→encoder / recon grad | cosine(encoder rec, graph) | codebook graph grad | prefix R² L1 / +L2 / +L3 (full) | level R² L2 / L3 |")
lines.append("|---|---:|---:|---:|---:|---:|---|---|")
for m in MOTIFS:
    a = audits[m]
    r2 = a["prefix_r2"]
    lv = a["level_r2"]
    lines.append(
        f"| {m} | {a['audit_loss_all_valid']:.4f} | {a['head']['input_dim']} | "
        f"{a['graph_to_rec_ratio_encoder']:.1f}× | {a['cosine_encoder_rec_graph']:.3f} | "
        f"0 (all levels) | {r2['prefix_L1']:.4f} / {r2['prefix_L2']:.4f} / {r2['prefix_L3']:.4f} | "
        f"{lv['level_2']:.4f} / {lv['level_3']:.4f} |")
lines.append("")
lines.append("Facts, identical in kind on all five motifs:\n")
lines.append("1. **The head is a single `Linear(32→32)` applied to the cumulative quantized vector**, not to level slices; "
             "there is no level-specific readout, so level-resolved supervision needs a model change (forbidden, `model/*.py` zero diff).")
lines.append("2. **The graph loss cannot reach any codebook**: `VQLayer.forward` uses `x_q = x + (x_q - x).detach()`, so every "
             "downstream loss (including the graph Huber term) has exactly zero gradient w.r.t. the codebook embeddings "
             "(measured 0.0 for L1/L2/L3 on all five). The alignment term shapes the encoder only, through the STE residual path.")
lines.append("3. **The graph gradient on the encoder is not weak**: raw ratio 12.7–69.7× the reconstruction gradient; after the "
             "frozen `GRAPH_WEIGHT_MAX=0.02` and the epoch-500→1000 ramp the effective late-training ratio is "
             f"{0.02*audits['wedge']['graph_to_rec_ratio_encoder']:.2f}× (wedge), {0.02*audits['m4']['graph_to_rec_ratio_encoder']:.2f}× (m4), "
             f"{0.02*audits['m3']['graph_to_rec_ratio_encoder']:.2f}× (m3), {0.02*audits['recip']['graph_to_rec_ratio_encoder']:.2f}× (recip), "
             f"{0.02*audits['ffl']['graph_to_rec_ratio_encoder']:.2f}× (ffl).")
lines.append("4. **The two objectives conflict on the encoder**: cosine −0.36 to −0.96 on all five motifs; the graph term is "
             "already pushing against the reconstruction direction.")
lines.append("5. **The L1 prefix carries the majority of the target's expressible variance**: L1 alone / full-prefix R² = "
             f"{audits['wedge']['prefix_r2']['prefix_L1']/audits['wedge']['prefix_r2']['prefix_L3']:.0%} (wedge), "
             f"{audits['m4']['prefix_r2']['prefix_L1']/audits['m4']['prefix_r2']['prefix_L3']:.0%} (m4), "
             f"{audits['m3']['prefix_r2']['prefix_L1']/audits['m3']['prefix_r2']['prefix_L3']:.0%} (m3), "
             f"{audits['recip']['prefix_r2']['prefix_L1']/audits['recip']['prefix_r2']['prefix_L3']:.0%} (recip), "
             f"{audits['ffl']['prefix_r2']['prefix_L1']/audits['ffl']['prefix_r2']['prefix_L3']:.0%} (ffl); the marginal L2/L3 target "
             "variance is small (level R² 0.008–0.088). The L1 code is not the target-information bottleneck.")
lines.append("6. **A model-free prefix-resolved alignment is not a viable v25**: building the prefix from codebook lookups has "
             "zero encoder gradient (measured 0.0 for all three prefixes on all five motifs); giving the encoder a per-level "
             "STE gradient would require changing `model/*.py` (forbidden). A post-hoc prefix loss would train codebooks only — "
             "precisely the path the frozen STE detaches — with no established effect on the Stage3 L1 first-loss.")
lines.append("")
lines.append("## 2. Hypothesis verdicts\n")
lines.append("| id | hypothesis | verdict | evidence |")
lines.append("|---|---|---|---|")
lines.append("| H1 | the graph alignment term is under-weighted | **REFUTED** | 12.7–69.7× recon at raw weight; 0.25–1.39× at the frozen late-training weight |")
lines.append("| H2 | codebooks learn the target geometry through the alignment loss | **REFUTED** | exactly 0 gradient to L1/L2/L3 codebooks on all five motifs (STE detaches) |")
lines.append("| H3 | the L1 code lacks target information | **REFUTED** | L1 prefix alone gives 76–93% of the cumulative target R² |")
lines.append("| H4 | graph alignment and reconstruction are compatible objectives | **REFUTED** | encoder-gradient cosine −0.36…−0.96 |")
lines.append("| H5 | a legal model-free prefix alignment can add L1-specific encoder gradient | **REFUTED** | post-hoc prefix loss has zero encoder gradient; per-level STE requires model/*.py changes |")
lines.append("| H6 | the L1 first-loss bottleneck is an alignment-side gradient imbalance | **REFUTED** | gradient magnitude is large, codebooks are unreachable, L1 carries most target variance, and #849 showed the L1 first-loss does not follow target geometry |")
lines.append("")
lines.append("## 3. Five-motif K_geo v23 paper-level summary\n")
lines.append("Full machine record: `SUMMARY_V23.json`; rendered table: `SUMMARY_V23.md`. Key rows:\n")
lines.append("| motif | arm | Git SHA | SID sha12 | target sha12 | Stage3 hits | R@10 | Stage4 | R2 |")
lines.append("|---|---|---|---|---|---:|---:|---|---|")
for m in MOTIFS:
    r = rows[m]
    lines.append(f"| {m} | `{r['arm']}` | `{r['git_sha']}` | `{r['sid_sha256'][:12]}` | `{r['target_sha256'][:12]}` | "
                 f"{r['hits']} | {r['recall@10']:.6f} | {r['stage4_audit']} | r2:genrec/{r['r2']}/ |")
lines.append("")
lines.append("Baselines: wedge +46 vs #501 2,451; m4 +66 vs #495 2,306; m3 +112.67 vs #653 2,301.33; "
             "recip +54.67 vs #719 2,234.33; ffl +13.00 vs #700 2,279.00.\n")
lines.append("## 4. Decision\n")
lines.append("**No K_geo v25 candidate is created.** The alignment mechanism is not under-powered; the codebook path is "
             "structurally closed by the frozen STE; the L1 prefix already carries most of the target information; and the "
             "graph/reconstruction gradients conflict. The only model-free alignment extension (prefix supervision) cannot "
             "provide the encoder-level signal the diagnosis would need, and reweighting the existing term would be "
             "hyperparameter tuning (forbidden by §19g). The five-motif v23 summary is delivered as the series close-out.\n")
(OUT / "DIAGNOSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

hyp = {
    "schema": "genrec.issue853.hypotheses/1",
    "issue": 853,
    "H1_graph_underweighted": {"result": "REFUTED", "evidence": "raw 12.7-69.7x recon; effective 0.25-1.39x at frozen weight"},
    "H2_codebooks_learn_target": {"result": "REFUTED", "evidence": "0.0 gradient to all five codebooks (STE detaches)"},
    "H3_L1_lacks_target_info": {"result": "REFUTED", "evidence": "L1 prefix = 76-93% of cumulative target R2"},
    "H4_objectives_compatible": {"result": "REFUTED", "evidence": "encoder cosine -0.36..-0.96"},
    "H5_model_free_prefix_alignment": {"result": "REFUTED", "evidence": "post-hoc prefix loss has zero encoder gradient; per-level STE needs model changes"},
    "H6_L1_is_alignment_imbalance": {"result": "REFUTED", "evidence": "magnitude ample, codebooks unreachable, L1 carries most target variance"},
    "decision": "no_v25_candidate",
}
(OUT / "HYPOTHESES.json").write_text(json.dumps(hyp, indent=2) + "\n", encoding="utf-8")
print("wrote DIAGNOSIS.md and HYPOTHESES.json")
