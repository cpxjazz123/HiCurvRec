"""Issue #865: merge benchmark + model + Stage3 parameter facts into the three tables."""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MOTIFS = ["wedge", "m4", "m3", "recip", "ffl"]
ARMS = {
    "wedge": ("TIGER_2018_graphwedge_geokernel_v22_rq", "Dec-08-2026_00-03-51"),
    "m4": ("TIGER_2018_graphm4_geokernel_v20_rq", "Dec-07-2026_22-24-51"),
    "m3": ("TIGER_2018_graphm3_geokernel_v23_rq", "Dec-08-2026_01-12-45"),
    "recip": ("TIGER_2018_graphrecip_geokernel_v23_rq", "Dec-08-2026_01-45-51"),
    "ffl": ("TIGER_2018_graphffl_geokernel_v23_rq", "Dec-08-2026_02-23-32"),
}


def parse_model_log():
    text = (OUT / "MODEL_PARAMS.log").read_text()
    rows = {}
    tree = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("== "):
            tree = line[3:].strip()
        elif re.match(r"^\d+ \{", line):
            total, _, nparams = line.partition(" ")
            rows[tree] = {"total": int(total), "named_parameters": int(nparams.split()[-1])}
    return rows


def parse_stage3():
    rows = {}
    for motif, (arm, gen) in ARMS.items():
        log = REPO / f"results/stage3_T5Train/{arm}/logs/Amazon_2018_Instruments/{gen}/HG_Rec.log"
        text = log.read_text(errors="replace")
        vocab = int(re.search(r"'vocab_size': (\d+)", text).group(1))
        emb = int(re.search(r"#Embedding parameters: (\d+)", text).group(1))
        non = int(re.search(r"#Non-embedding parameters: (\d+)", text).group(1))
        total = int(re.search(r"#Total trainable parameters: (\d+)", text).group(1))
        rows[motif] = {"vocab_size": vocab, "embedding": emb, "non_embedding": non, "total": total}
    return rows


def main():
    bench = json.loads((OUT / "OVERHEAD_TABLE.json").read_text())
    if "motifs" not in bench:
        bench = {"motifs": bench["benchmark"]}
    model = parse_model_log()
    stage3 = parse_stage3()
    arm_totals = {v["total"] for v in model.values() if isinstance(v, dict) and "total" in v}
    stage3_non = {v["non_embedding"] for v in stage3.values()}
    assert len(arm_totals) == 1, arm_totals
    assert len(stage3_non) == 1, stage3_non
    for v in stage3.values():
        assert v["total"] == v["embedding"] + v["non_embedding"]
    payload = {
        "schema": "genrec.issue865.overhead_final/1",
        "benchmark": bench["motifs"],
        "models": model,
        "stage3": stage3,
        "stage2_model_total_params": next(iter(arm_totals)),
        "extra_readout_params": 32 * 32 + 32,
        "stage3_non_embedding_params": next(iter(stage3_non)),
        "stage3_vocab_size_min": min(v["vocab_size"] for v in stage3.values()),
        "stage3_vocab_size_max": max(v["vocab_size"] for v in stage3.values()),
        "stage3_total_params_min": min(v["total"] for v in stage3.values()),
        "stage3_total_params_max": max(v["total"] for v in stage3.values()),
        "kernel_extra_parameters": 0,
    }
    (OUT / "OVERHEAD_TABLE.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = ["# OVERHEAD_TABLE — K_geo v23 construction cost and inference overhead\n",
             "## 1. Offline construction cost (single CPU run, wall clock)\n",
             "| motif | edges | valid | kernel (s) | target SVD (s) | total (s) | zero-curvature (s) | relative increment | peak RSS (MB) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in MOTIFS:
        b = payload["benchmark"][m]
        lines.append(f"| {m} | {b['edges']} | {b['valid']} | {b['t_kernel_s']:.3f} | {b['t_target_s']:.3f} | "
                     f"{b['t_total_s']:.3f} | {b['t_euclid_s']:.3f} | {b['relative_increment']:+.3f} | "
                     f"{b['peak_rss_mb_after_target']:.1f} |")
    lines += ["",
              "## 2. Model parameters (CPU instantiation, no training)\n",
              f"- RQ-VAE parameter total: **{payload['stage2_model_total_params']}** on every arm and on the "
              f"`graphcoord` source baseline (identical `model/*.py`, identical parameter inventory).",
              f"- Auxiliary graph readout (`Linear(32->32)`): **{payload['extra_readout_params']}** parameters, "
              f"used only during Stage2 training and discarded for Stage3 inference.",
              f"- Stage3 T5: non-embedding parameters **{payload['stage3_non_embedding_params']}** on all five "
              f"arms; the vocabulary is {payload['stage3_vocab_size_min']}--{payload['stage3_vocab_size_max']} "
              f"(total {payload['stage3_total_params_min']}--{payload['stage3_total_params_max']}), a "
              f"data-determined SID token range (the embedding table scales with it; the kernel itself adds "
              f"**{payload['kernel_extra_parameters']}** parameters).",
              "- The curvature kernel runs only in the offline target construction; the Stage3 architecture and "
              "SID namespace are unchanged, so the kernel adds zero inference parameters or FLOPs.",
              ""]
    (OUT / "OVERHEAD_TABLE.md").write_text("\n".join(lines), encoding="utf-8")

    tex = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
           r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
           r"Motif & edges & kernel (s) & SVD (s) & total (s) & zero-curv. (s) & rel. incr. & peak RSS (MB) \\",
           r"\midrule"]
    for m in MOTIFS:
        b = payload["benchmark"][m]
        tex.append(f"{m} & {b['edges']} & {b['t_kernel_s']:.3f} & {b['t_target_s']:.3f} & "
                   f"{b['t_total_s']:.3f} & {b['t_euclid_s']:.3f} & {b['relative_increment']:+.3f} & "
                   f"{b['peak_rss_mb_after_target']:.1f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Offline K\_geo v23 construction cost per motif versus the zero-curvature "
            r"(Euclidean) path, single CPU run.}",
            r"\label{tab:overhead}", r"\end{table*}", ""]
    tex += [r"\begin{table}[t]", r"\centering", r"\small",
            r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
            r"Component & parameters & inference & training only \\", r"\midrule",
            f"RQ-VAE (Stage2) & {payload['stage2_model_total_params']} & no & yes \\\\",
            f"graph readout Linear(32$\\to$32) & {payload['extra_readout_params']} & no & yes \\\\",
            f"Stage3 T5 non-embedding & {payload['stage3_non_embedding_params']} & yes & yes \\\\",
            f"Stage3 T5 embedding (SID vocab) & {min(v['embedding'] for v in stage3.values())}--"
            f"{max(v['embedding'] for v in stage3.values())} & yes & yes \\\\",
            r"Kernel parameters & 0 & yes & no \\",
            r"\bottomrule", r"\end{tabular}",
            r"\caption{Parameter accounting: the curvature kernel adds no parameters at inference or "
            r"training time. The Stage3 embedding scales with the data-determined SID token range.}",
            r"\label{tab:params-overhead}", r"\end{table}"]
    (OUT / "LATEX_OVERHEAD_TABLE.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps({"stage2_params": payload["stage2_model_total_params"],
                      "readout": payload["extra_readout_params"],
                      "stage3_non_embedding": payload["stage3_non_embedding_params"],
                      "stage3_total_range": [payload["stage3_total_params_min"], payload["stage3_total_params_max"]],
                      "vocab_range": [payload["stage3_vocab_size_min"], payload["stage3_vocab_size_max"]],
                      "kernel_extra_parameters": payload["kernel_extra_parameters"]}, indent=2))


if __name__ == "__main__":
    main()
