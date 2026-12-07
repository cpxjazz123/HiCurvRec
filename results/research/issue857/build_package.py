"""Issue #857: build PAPER_PACKAGE_V23 (read-only, no training).

Emits MAIN_TABLES.json/md, FORMULA_AND_REFUTATIONS.md and REPRODUCIBILITY_MANIFEST.json
from the frozen evidence in issues 828/836/840/844/848/849/853/855.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

ARMS = {
    "graphwedge": dict(issue="836", tree="TIGER_2018_graphwedge_geokernel_v22_rq", git="5ba9ae1218",
                       baseline="baseline_ref_501", baseline_name="#501",
                       stage1="expert_604", stage1_name="#604 (Stage-1)",
                       best="v11_786", best_name="v11 #786",
                       target=("834", "graphwedge_geokernel_v22_identity.json")),
    "graphm4": dict(issue="828", tree="TIGER_2018_graphm4_geokernel_v20_rq", git="94caa70ce9",
                    baseline="m4_495_baseline", baseline_name="#495",
                    stage1="stage1_663", stage1_name="#663 (Stage-1)",
                    best="v5_754", best_name="v5 #754",
                    target=("827", "graphm4_geokernel_v20_identity.json")),
    "graphm3": dict(issue="840", tree="TIGER_2018_graphm3_geokernel_v23_rq", git="a628e57d0d",
                    baseline="baseline_seed_a_653", baseline_name="#653 (3 seeds)",
                    stage1="stage1_579", stage1_name="#579 (Stage-1)",
                    best="v7_763", best_name="v7 #763",
                    target=("839", "graphm3_geokernel_v23_identity.json")),
    "graphrecip": dict(issue="844", tree="TIGER_2018_graphrecip_geokernel_v23_rq", git="967e3b6238",
                       baseline="baseline_seed_a_719", baseline_name="#719 (3 seeds)",
                       stage1="stage1_729", stage1_name="#729 (Stage-1)",
                       best="v9_772", best_name="v9 #772",
                       target=("843", "graphrecip_geokernel_v23_identity.json")),
    "graphffl": dict(issue="848", tree="TIGER_2018_graphffl_geokernel_v23_rq", git="a29c6a4015",
                     baseline="ffl_700_r1", baseline_name="#700 (3 seeds)",
                     stage1="stage1_683", stage1_name="#683 (Stage-1)",
                     best="v9_774", best_name="v9 #774",
                     target=("846", "graphffl_geokernel_v23_identity.json")),
}
SEED_KEYS = {
    "graphm3": ("baseline_seed_a_653", "baseline_seed_b_653", "baseline_seed_c_653"),
    "graphrecip": ("baseline_seed_a_719", "baseline_seed_b_719", "baseline_seed_c_719"),
    "graphffl": ("ffl_700_r1", "ffl_700_r2", "ffl_700_r3"),
}
REF_KEYS = {"base_rq": 2093, "r2_163_graphcoord": 2550, "r2_123_beh": 2566}


def load(issue, name):
    return json.loads((REPO / f"results/research/issue{issue}/{name}").read_text())


def build_tables():
    summary = load(853, "SUMMARY_V23.json")
    srows = {r["motif"]: r for r in summary["rows"]}
    tables = {"schema": "genrec.issue857.main_tables/1",
              "repo_sha": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
              "arms": {}}
    for motif, spec in ARMS.items():
        s3 = load(spec["issue"], "STAGE3_ANALYSIS.json")
        s2 = load(spec["issue"], "stage2_metrics.json")
        cand = s3["candidate"]
        refs = s3["references"]
        paired = s3["paired"]
        srow = srows[motif]
        tf = json.loads((REPO / f"results/stage3_T5Train/{spec['tree']}/logs/Amazon_2018_Instruments/"
                                f"{srow['stage3_generation']}/test_final.json").read_text())
        base_hits = refs[spec["baseline"]]["hits"]
        seeds = [refs[k]["hits"] for k in SEED_KEYS.get(motif, ())] or None
        entry = {
            "arm": spec["tree"], "issue": "#" + spec["issue"], "git_sha": spec["git"],
            "sid_sha256": s2["sid"]["sha256"],
            "stage2": {
                "l1_hard_er": s2["l1_hard_er"], "l1_collision": s2["l1_collision"],
                "l2_collision": s2["l2_collision"], "l3_collision": s2["l3_collision"],
                "occupancy": s2["codebook_occupancy"],
                "positive_hit_rate": s2["l1_positive_hit_rate"],
                "negative_hit_probability": s2["l1_negative_hit_probability"],
                "conditional_enrichment_bits": s2["conditional_log_enrichment_bits"],
            },
            "stage3": {
                "hits": cand["hits"], "rows": cand.get("rows", tf["n_eval"]),
                "recall_at_10": tf["test_recall@10"],
                "conditional_L2_given_L1": cand["conditional_L2_given_L1"],
                "conditional_L3_given_L2": cand["conditional_L3_given_L2"],
                "first_loss": cand["first_loss"],
                "test_final_recall@5": tf["test_recall@5"],
                "test_final_ndcg@10": tf["test_ndcg@10"],
                "test_final_ndcg@5": tf["test_ndcg@5"],
            },
            "baseline": {"name": spec["baseline_name"], "hits": base_hits, "seeds": seeds,
                         "mean": (sum(seeds) / len(seeds)) if seeds else base_hits,
                         "delta_hits": cand["hits"] - ((sum(seeds) / len(seeds)) if seeds else base_hits)},
            "stage1": {"name": spec["stage1_name"], "hits": refs[spec["stage1"]]["hits"],
                       "delta_hits": cand["hits"] - refs[spec["stage1"]]["hits"]},
            "best_historical": {"name": spec["best_name"], "hits": refs[spec["best"]]["hits"],
                                "delta_hits": cand["hits"] - refs[spec["best"]]["hits"]},
            "references": {k: {"hits": v, "delta_hits": cand["hits"] - v} for k, v in REF_KEYS.items()
                           if k in paired},
            "paired": {k: {"reference_hits": paired[k]["reference_hits"],
                           "delta_hits": paired[k]["delta_hits"],
                           "gained_rows": paired[k]["gained_rows"],
                           "lost_rows": paired[k]["lost_rows"]}
                       for k in (spec["baseline"], spec["stage1"], spec["best"],
                                 "base_rq", "r2_163_graphcoord", "r2_123_beh")
                       if k in paired},
            "target_sha256": srows[motif]["target_sha256"],
            "stage3_generation": srows[motif]["stage3_generation"],
            "stage3_checkpoint_sha256": srows[motif]["stage3_checkpoint_sha256"],
            "stage4_audit": srows[motif]["stage4_audit"],
            "r2": srows[motif]["r2"],
        }
        tables["arms"][motif] = entry
    (OUT / "MAIN_TABLES.json").write_text(json.dumps(tables, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = ["# PAPER MAIN TABLES — five-motif K_geo v23 vs frozen baselines\n",
             "All five arms: shared zero-hand-tuned K_geo v23 operator, four-card Stage2 (1000 epochs, "
             "global batch 4096, seed 42), frozen Stage3 (150 epochs, beam 20, in-test trace).\n",
             "## Table A — final results and gains\n",
             "| motif | arm | baseline (hits) | Δ vs baseline | Stage-1 (hits) | Δ vs Stage-1 | best historical single kernel (hits) | Δ | hits@10 | R@10 | R@5 | NDCG@10 | NDCG@5 |",
             "|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for motif, e in tables["arms"].items():
        s = e["stage3"]
        b = e["baseline"]
        if b["seeds"]:
            btxt = f"{b['name']} mean {b['mean']:.2f} (seeds {'/'.join(str(x) for x in b['seeds'])})"
        else:
            btxt = f"{b['name']} ({b['hits']})"
        lines.append(f"| {motif} | `{e['arm']}` | {btxt} | "
                     f"{e['baseline']['delta_hits']:+.2f} | {e['stage1']['name']} ({e['stage1']['hits']}) | "
                     f"{e['stage1']['delta_hits']:+d} | {e['best_historical']['name']} ({e['best_historical']['hits']}) | "
                     f"{e['best_historical']['delta_hits']:+d} | **{s['hits']}** | {s['recall_at_10']:.6f} | "
                     f"{s['test_final_recall@5']:.6f} | {s['test_final_ndcg@10']:.6f} | {s['test_final_ndcg@5']:.6f} |")
    lines.append("")
    lines.append("## Table B — paired win/loss on the same 24,772 rows\n")
    lines.append("| motif | baseline (gained/lost; seed a where 3 seeds exist) | Stage-1 | best historical | base_rq 2,093 | R2 163 2,550 | R2 123 2,566 |")
    lines.append("|---|---|---|---|---|---|---|")
    for motif, e in tables["arms"].items():
        p = e["paired"]
        b = p.get({"graphwedge": "baseline_ref_501", "graphm4": "m4_495_baseline",
                   "graphm3": "baseline_seed_a_653", "graphrecip": "baseline_seed_a_719",
                   "graphffl": "ffl_700_r1"}[motif], {})
        st = p.get({"graphwedge": "expert_604", "graphm4": "stage1_663", "graphm3": "stage1_579",
                    "graphrecip": "stage1_729", "graphffl": "stage1_683"}[motif], {})
        bh = p.get({"graphwedge": "v11_786", "graphm4": "v5_754", "graphm3": "v7_763",
                    "graphrecip": "v9_772", "graphffl": "v9_774"}[motif], {})
        def fmt(x):
            return f"{x.get('delta_hits', 0):+d} ({x.get('gained_rows', 0)}/{x.get('lost_rows', 0)})"
        lines.append(f"| {motif} | {fmt(b)} | {fmt(st)} | {fmt(bh)} | "
                     f"{fmt(p.get('base_rq', {}))} | {fmt(p.get('r2_163_graphcoord', {}))} | "
                     f"{fmt(p.get('r2_123_beh', {}))} |")
    lines.append("")
    lines.append("## Table C — first-loss distribution and conditionals\n")
    lines.append("| motif | L1 | L2 | L3 | full SID | L2\\|L1 | L3\\|L2 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for motif, e in tables["arms"].items():
        fl = e["stage3"]["first_loss"]
        lines.append(f"| {motif} | {fl['L1']} | {fl['L2']} | {fl['L3']} | {fl['full_SID']} | "
                     f"{e['stage3']['conditional_L2_given_L1']:.4f} | {e['stage3']['conditional_L3_given_L2']:.4f} |")
    lines.append("")
    lines.append("## Table D — Stage2 codebook diagnostics\n")
    lines.append("| motif | l1_hard_er | L1/L2/L3 collision | occupancy | P / N | C (bits) |")
    lines.append("|---|---:|---|---:|---:|---:|")
    for motif, e in tables["arms"].items():
        s = e["stage2"]
        lines.append(f"| {motif} | {s['l1_hard_er']:.4f} | {s['l1_collision']:.4f}/{s['l2_collision']:.4f}/{s['l3_collision']:.4f} | "
                     f"{s['occupancy']} | {s['positive_hit_rate']:.6f} / {s['negative_hit_probability']:.6f} | "
                     f"{s['conditional_enrichment_bits']:.4f} |")
    lines.append("")
    lines.append("Reference rows: base_rq 2,093; R2 163 2,550; R2 123 2,566 (24,772 rows).\n")
    (OUT / "MAIN_TABLES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_manifest():
    summary = load(853, "SUMMARY_V23.json")
    rows = {r["motif"]: r for r in summary["rows"]}
    manifest = {"schema": "genrec.issue857.reproducibility_manifest/1",
                "repo_sha": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
                "arms": {}, "checks": {}}
    all_ok = True
    for motif, spec in ARMS.items():
        r = rows[motif]
        target_path = r["target_path"]
        sid_path = f"results/stage2_RQ-VAE/_runs/{r['run_id']}/{r['arm']}/result/item_sids.json"
        ckpt_path = (f"results/stage3_T5Train/{r['arm']}/logs/Amazon_2018_Instruments/"
                     f"{r['stage3_generation']}/../")  # parent check below
        log_root = REPO / f"results/stage3_T5Train/{r['arm']}/logs/Amazon_2018_Instruments/{r['stage3_generation']}"
        ckpt = log_root / "test_final.json"
        audit = f"results/research/stage4/audits/{r['stage4_audit']}.json"
        ledger = "results/research/issue139/r2_ledger.json"
        entry = {
            "arm": r["arm"], "issue": "#" + spec["issue"], "git_sha": spec["git"],
            "target_path": target_path, "target_sha256": r["target_sha256"],
            "sid_path": sid_path, "sid_sha256": r["sid_sha256"],
            "stage3_generation": r["stage3_generation"], "test_final": str(ckpt.relative_to(REPO)),
            "stage3_checkpoint_sha256": r["stage3_checkpoint_sha256"],
            "stage4_audit": audit, "r2": f"r2:genrec/{r['r2']}/", "r2_ledger": ledger,
        }
        checks = {
            "target_exists": Path(target_path).exists(),
            "sid_exists": (REPO / sid_path).exists(),
            "test_final_exists": ckpt.exists(),
            "audit_exists": (REPO / audit).exists(),
            "ledger_exists": (REPO / ledger).exists(),
        }
        manifest["arms"][motif] = entry
        manifest["checks"][motif] = checks
        all_ok = all_ok and all(checks.values())
    manifest["all_paths_present"] = bool(all_ok)
    (OUT / "REPRODUCIBILITY_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_formula():
    import numpy as np
    ref = __import__("importlib").import_module("results.research.issue855.verify_reference") if False else None
    sys.path.insert(0, str(REPO / "results/research/issue855"))
    import verify_reference as V
    params = {}
    for motif, spec in ARMS.items():
        tree = REPO / "stage2_RQ-VAE" / spec["tree"]
        sys.path.insert(0, str(tree))
        mod = __import__({"graphwedge": "geokernel_v22_wedge", "graphm4": "geokernel_v20_m4",
                          "graphm3": "geokernel_v23_m3", "graphrecip": "geokernel_v23_recip",
                          "graphffl": "geokernel_v23_ffl"}[motif])
        cal = mod.load_calibration()
        c = np.asarray(cal["curvatures"], dtype=np.float64)
        params[motif] = {
            "tree_norm": {"graphffl": "left"}.get(motif, "sym"),
            "curvatures": [float(x) for x in c],
            "gain": float(cal["gain"]),
            "alpha": V.asymmetry(c),
            "gate": V.effective_local_gate(c),
            "w": V.score_transition(c),
            "abs_weight": V.effective_abs_weight(c),
            "norm_weight": V.effective_norm_weight(c),
            "local_weight": V.effective_local_weight(c),
            "curvature_gain": V.curvature_gain(c, float(cal["gain"])),
        }
    (OUT / "FORMULA_PARAMS.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    hyps = {}
    for issue, fname in (("830", "HYPOTHESES.json"), ("834", "HYPOTHESES.json"),
                         ("839", "HYPOTHESES.json"), ("849", "HYPOTHESES.json"),
                         ("853", "HYPOTHESES.json")):
        p = REPO / f"results/research/issue{issue}/{fname}"
        hyps[issue] = json.loads(p.read_text())

    lines = ["# K_geo v23 — unified formula, per-motif calibration, refutation matrix\n",
             "## 1. Shared operator (one implementation, no motif branch)\n",
             "For motif adjacency `A` (stored CSR order), `D = diag(row-sum)` and:\n",
             "```\nS = D^-1/2 A D^-1/2          (undirected arms)\nS = D^-1/2 A                 (directed ffl arm)\nG = S + (1/2) S S            (zero diagonal, explicit subtraction)\n```\n",
             "Four block distances `b_k` come from the frozen calibration (`curvdiff` exp/mobius/log; one shared "
             "implementation across all five arms); `sigma_k` is the block-median distance. With `r = (b/sigma)^2`:\n",
             "```\nalpha = rho exp(-(rho-1)^2),  rho = sum(-c)_+ / sum|c|\ngate  = 1 - exp(-max(rho-1,0)^2)\nw     = clip((std|c|/mean|c| - 0.265)/0.02, 0, 1)\ns_abs    = 1 - (||b||/scale)^2,  scale = (1-alpha) q50 + alpha q25\ns_global = 1 - mean(r)\nw_local  = (1-alpha) c/sum|c| + alpha |c|/sum|c|\ns_local  = sum_k w_local,k (1 - r_k)\nscore    = 2(1-gate)(1-w) s_abs + 0.5 s_global + [(1-w)(0.2+0.8 gate)+w] s_local\n```\n",
             "Amplitude (v23 canonical, alpha-weighted centring):\n",
             "```\nz_bal = z - alpha q50(z);  u = z_bal / scale(z_bal)\nf_bal = cap u/(cap+|u|),  cap = 0.40509366/gain\nf_blend = (1-w) f_bal + w tanh(z);  amp_bal = (1-gate) f_blend + gate tanh(z)\nm_asym = clip(-0.27813 + 0.26995 z, -4.51394, 0.50510)\namp = (1-alpha) amp_bal + alpha m_asym\nK = exp(gain * clip(||c||/||c_ref||,0,1) * amp)\n```\n",
             "Zero curvature (`c = 0`) returns `K ≡ 1` exactly (verified); `K` is positive, finite, and the "
             "undirected weighted adjacency is explicitly zero-diagonal and symmetric.\n",
             "## 2. Per-motif calibration\n",
             "| motif | norm | curvatures | gain | alpha | gate | w | abs/norm/local weight |",
             "|---|---|---|---:|---:|---:|---:|---|"]
    for motif, p in params.items():
        c = ", ".join(f"{x:.4f}" for x in p["curvatures"])
        lines.append(f"| {motif} | {p['tree_norm']} | [{c}] | {p['gain']:.6f} | {p['alpha']:.4f} | "
                     f"{p['gate']:.4f} | {p['w']:.4f} | {p['abs_weight']:.4f} / {p['norm_weight']:.1f} / {p['local_weight']:.4f} |")
    lines.append("")
    lines.append("## 3. Refutation matrix\n")
    lines.append("| issue | hypothesis | result | evidence |")
    lines.append("|---|---|---|---|")
    for issue, d in hyps.items():
        for key, val in d.items():
            if isinstance(val, dict) and "result" in val:
                lines.append(f"| #{issue} | {key} | **{val['result']}** | {str(val.get('evidence', ''))[:220]} |")
    lines.append("")
    lines.append("The operator space (#849 H1–H5) and the alignment space (#853 H1–H6) are both exhausted under "
                 "the three hard constraints; v23 is the legal Pareto frontier.\n")
    (OUT / "FORMULA_AND_REFUTATIONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_tables()
    manifest = build_manifest()
    build_formula()
    print(json.dumps({"all_paths_present": manifest["all_paths_present"],
                      "arms": list(manifest["arms"])}, indent=2))
