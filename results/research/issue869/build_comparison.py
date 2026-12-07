"""Issue #869: external tokenizer baselines vs K_geo v23 under the frozen Stage3 protocol."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LEDGER = json.loads((REPO / "results/research/issue139/r2_ledger.json").read_text())

BASE_ARM = "TIGER_2018_base_rq"
V23_ARMS = [
    ("K_geo v23 (wedge)", "TIGER_2018_graphwedge_geokernel_v22_rq"),
    ("K_geo v23 (m4)", "TIGER_2018_graphm4_geokernel_v20_rq"),
    ("K_geo v23 (m3)", "TIGER_2018_graphm3_geokernel_v23_rq"),
    ("K_geo v23 (recip)", "TIGER_2018_graphrecip_geokernel_v23_rq"),
    ("K_geo v23 (ffl)", "TIGER_2018_graphffl_geokernel_v23_rq"),
]
# One label per canonical external-method tree under stage2_RQ-VAE/reproduce/.
# SOURCES.md item n -> reproduce/<ARM> is the canonical reproduction of that external mechanism.
REPRO_LABELS = {
    "TIGER_2018_letter5_rq": "LETTER",
    "TIGER_2018_cost3_rq": "CoST",
    "TIGER_2018_quasid2_rq": "QuaSID",
    "TIGER_2018_hgrec3_rq": "HG-Rec",
    "TIGER_2018_guided_rq": "Guided SID",
    "TIGER_2018_drqk_rq": "DRQ",
    "TIGER_2018_drqcl_rq": "DRQ+CL",
    "TIGER_2018_r3_rq": "R3-VAE",
    "TIGER_2018_grit3_rq": "GRIT-VQ",
    "TIGER_2018_rot2_rq": "Rotation Trick",
    "TIGER_2018_qinco3_rq": "QINCo",
    "TIGER_2018_adasid_rq": "AdaSID",
    "TIGER_2018_diger_rq": "DIGER",
    "TIGER_2018_geohrq_rq": "GHRQ-VAE",
    "TIGER_2018_hypervq_rq": "HyperVQ",
    "TIGER_2018_hyprq_rq": "HypRQ-VAE",
    "TIGER_2018_mmesid_rq": "MME-SID",
    "TIGER_2018_resid_rq": "ReSID",
    "TIGER_2018_rqopq_rq": "RQ-OPQ",
    "TIGER_2018_sdq_rq": "SDQ-VAE",
    "TIGER_2018_simrq_rq": "SimVQ",
}


def archived_sids(arm):
    out = set()
    for entry in LEDGER.values():
        key = str(entry.get("key", ""))
        if key.startswith(arm + "/"):
            out.add(key.split("/", 1)[1][:12])
    return out


def generations(arm):
    root = REPO / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments"
    rows = []
    if not root.is_dir():
        return rows
    for path in sorted(root.glob("*/test_final.json")):
        d = json.loads(path.read_text())
        cfg = d.get("stage3_input_config", {})
        if d.get("n_eval") != 24772 or cfg.get("num_epochs") != 150 or d.get("stage3_completed_epochs") != 150:
            continue
        rows.append((path, d))
    return rows


def select(arm):
    rows = generations(arm)
    if not rows:
        return None
    # the current HEAD's final reproduction for this arm (chronological generation name)
    return rows[-1]


def archived(arm):
    rows = generations(arm)
    sids = archived_sids(arm)
    for path, d in rows:
        if (d.get("sid_sha256") or "")[:12] in sids:
            return path, d
    return None


def completed_repro_arms():
    root = REPO / "stage2_RQ-VAE/reproduce"
    arms = []
    for tree in sorted(root.iterdir()):
        if tree.is_dir() and generations(tree.name):
            arms.append(tree.name)
    return arms


def roster():
    """base_rq + every canonical external reproduction tree with a completed protocol run + the v23 arms."""
    arms = completed_repro_arms()
    missing_labels = [a for a in arms if a not in REPRO_LABELS]
    if missing_labels:
        raise SystemExit(f"unlabelled completed reproduction arms: {missing_labels}")
    methods = [("baseline", "base_rq", BASE_ARM)]
    methods += [("external", REPRO_LABELS[a], a) for a in arms]
    methods += [("k_geo_v23", m, a) for m, a in V23_ARMS]
    return methods


def excluded_repro_arms():
    root = REPO / "stage2_RQ-VAE/reproduce"
    out = []
    for tree in sorted(root.iterdir()):
        if tree.is_dir() and not generations(tree.name):
            out.append({"arm": tree.name, "reason": "no completed protocol-matching test_final.json"})
    return out


def main():
    entries = []
    for group, method, arm in roster():
        got = select(arm)
        if got is None:
            raise SystemExit(f"no completed protocol-matching generation for {arm}")
        path, d = got
        entries.append({
            "group": group, "method": method, "arm": arm, "generation": path.parent.name,
            "test_final": str(path.relative_to(REPO)),
            "hits": round(d["test_recall@10"] * d["n_eval"]),
            "recall_at_10": float(d["test_recall@10"]),
            "recall_at_5": float(d["test_recall@5"]),
            "ndcg_at_10": float(d["test_ndcg@10"]),
            "ndcg_at_5": float(d["test_ndcg@5"]),
            "n_eval": int(d["n_eval"]),
            "num_epochs": int(d["stage3_input_config"]["num_epochs"]),
            "completed_epochs": int(d["stage3_completed_epochs"]),
            "sid_sha256": d.get("sid_sha256"),
            "archived_in_ledger": (d.get("sid_sha256") or "")[:12] in archived_sids(arm),
        })
        arch = archived(arm)
        if arch is not None:
            apath, ad = arch
            entries[-1]["archived_generation"] = apath.parent.name
            entries[-1]["archived_hits"] = round(ad["test_recall@10"] * ad["n_eval"])
            entries[-1]["archived_test_final"] = str(apath.relative_to(REPO))
        else:
            entries[-1]["archived_generation"] = None
            entries[-1]["archived_hits"] = None
            entries[-1]["archived_test_final"] = None
    base = next(e for e in entries if e["method"] == "base_rq")
    v23 = [e for e in entries if e["method"].startswith("K_geo")]
    v23_best = max(e["hits"] for e in v23)
    v23_mean = sum(e["hits"] for e in v23) / len(v23)
    for e in entries:
        e["delta_vs_base_rq"] = e["hits"] - base["hits"]
        e["delta_vs_v23_best"] = e["hits"] - v23_best
        e["delta_vs_v23_mean"] = round(e["hits"] - v23_mean, 2)
    payload = {"schema": "genrec.issue869.baseline_comparison/1",
               "protocol": {"n_eval": 24772, "num_epochs": 150, "beam_size": 20, "seed": 42,
                            "beam_size_source": "stage3_T5Train/train_HG-Rec.py BEAM_SIZE=20 (frozen constant)",
                            "seed_source": "stage3_T5Train/train_HG-Rec.py SEED=42 (frozen constant)"},
               "roster": {"rule": "base_rq + every canonical external reproduction tree under "
                          "stage2_RQ-VAE/reproduce/ with a completed protocol-matching Stage3 generation "
                          "+ the five K_geo v23 arms",
                          "external_arms": len([e for e in entries if e["group"] == "external"]),
                          "excluded": excluded_repro_arms()},
               "base_rq_hits": base["hits"], "v23_best_hits": v23_best,
               "v23_mean_hits": round(v23_mean, 2), "entries": entries}
    (OUT / "BASELINE_COMPARISON_V23.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = ["# BASELINE_COMPARISON_V23 — external tokenizers vs K_geo v23 (frozen 2018 protocol)\n",
             "Protocol filter: `n_eval = 24,772`, `num_epochs = 150`, completed epochs = 150; beam 20 and seed 42 are the "
             "frozen Stage3 constants. Roster: `base_rq`, every canonical external-method tree under "
             "`stage2_RQ-VAE/reproduce/` with a completed protocol-matching generation (21 arms; `TIGER_2018_hidvae_rq` "
             "has no completed `test_final.json` and is recorded as excluded), and the five K_geo v23 arms. One row per "
             "arm; `DRQ` and `DRQ+CL` are two separately completed arms of arXiv:2606.01844. The table uses each arm's "
             "latest completed generation at the recorded HEAD; the `archived_in_ledger` flag in the JSON records "
             "whether that exact SID is in the R2 ledger.\n",
             "| method | arm | generation | hits@10 | R@10 | R@5 | NDCG@10 | NDCG@5 | Δ vs base_rq | Δ vs v23 best | Δ vs v23 mean |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in entries:
        lines.append(f"| {e['method']} | `{e['arm']}` | `{e['generation']}` | **{e['hits']}** | "
                     f"{e['recall_at_10']:.6f} | {e['recall_at_5']:.6f} | {e['ndcg_at_10']:.6f} | "
                     f"{e['ndcg_at_5']:.6f} | {e['delta_vs_base_rq']:+d} | {e['delta_vs_v23_best']:+d} | "
                     f"{e['delta_vs_v23_mean']:+.2f} |")
    lines.append("")
    diffs = [e for e in entries if e["archived_hits"] is not None and e["archived_hits"] != e["hits"]]
    if diffs:
        lines.append("Archived-generation note (R2 ledger SID differs from the latest completed run): "
                     + "; ".join(f"{e['method']}: latest {e['hits']} vs archived {e['archived_hits']} "
                                 f"({e['archived_generation']})" for e in diffs) + ".")
    lines.append("")
    lines.append(f"base_rq = {base['hits']}; K_geo v23 five-arm mean = {v23_mean:.2f}; best v23 arm = {v23_best}.")
    (OUT / "BASELINE_COMPARISON_V23.md").write_text("\n".join(lines), encoding="utf-8")

    tex = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
           r"\begin{tabular}{@{}lllrrrrrrrr@{}}", r"\toprule",
           r"Method & arm & generation & hits@10 & R@10 & R@5 & NDCG@10 & NDCG@5 & $\Delta$base & $\Delta$v23 best & $\Delta$v23 mean \\",
           r"\midrule"]
    for e in entries:
        tex.append(f"{e['method']} & \\texttt{{{e['arm']}}} & {e['generation']} & {e['hits']} & "
                   f"{e['recall_at_10']:.6f} & {e['recall_at_5']:.6f} & {e['ndcg_at_10']:.6f} & "
                   f"{e['ndcg_at_5']:.6f} & {e['delta_vs_base_rq']:+d} & {e['delta_vs_v23_best']:+d} & "
                   f"{e['delta_vs_v23_mean']:+.2f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\caption{External tokenizer baselines vs K\_geo v23 under the frozen 2018 Instruments Stage3 "
            r"protocol (24{,}772 evaluation rows, 150 epochs; beam 20, seed 42).}",
            r"\label{tab:baseline-comparison}", r"\end{table*}"]
    (OUT / "LATEX_BASELINE_COMPARISON_TABLE.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(json.dumps({"entries": len(entries), "base_rq": base["hits"],
                      "v23_best": v23_best, "v23_mean": round(v23_mean, 2)}, indent=2))


if __name__ == "__main__":
    main()
