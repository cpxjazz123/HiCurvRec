"""Offline issue1209 audit of existing SID artifacts (no training, no remapping)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.stage3_runtime.sid_quality import evaluate  # noqa: E402

ARMS = [
    ("TIGER", "TIGER_2018_base_rq"),
    ("Full graph", "TIGER_2018_motifgraphsid_G_full_rq"),
    ("P4", "TIGER_2018_motifgraphsid_G_p4_rq"),
    ("K1,3", "TIGER_2018_motifgraphsid_G_k13_rq"),
    ("C4", "TIGER_2018_motifgraphsid_G_c4_rq"),
    ("Direct uniform fusion", "TIGER_2018_motifgraphsid_G_direct_uniform_rq"),
    ("Learnable projection uniform fusion", "TIGER_2018_motifgraphsid_G_uniform_rq"),
    ("Adaptive fusion", "TIGER_2018_motifgraphsid_G_continuous_rq"),
    ("Hyperbolic structure supervision", "TIGER_2018_motifgraphsid_v85_hyperbolic_rq"),
]


def main() -> int:
    rows = []
    for label, arm in ARMS:
        metrics_dir = ROOT / "results/stage2_RQ-VAE" / arm / "stage2_metrics"
        reports = sorted(metrics_dir.glob("*.json")) if metrics_dir.is_dir() else []
        if not reports:
            rows.append({"label": label, "arm": arm, "status": "N/A",
                         "reason": "stage2_metrics record missing"})
            continue
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        sid = Path(report.get("sid_path", ""))
        checkpoint = sid.parent / "rqvae_best.pth"
        if not sid.is_file() or not checkpoint.is_file():
            rows.append({"label": label, "arm": arm, "status": "N/A",
                         "sid_path": str(sid),
                         "reason": "SID or checkpoint missing",
                         "old_l3_collision": report.get("l3_collision"),
                         "old_overall_gate_pass": (
                             report.get("l3_collision") is not None
                             and report.get("l3_collision") < 0.4),
                         "recorded_codebook_occupancy": report.get("codebook_occupancy")})
            continue
        verdict = evaluate(sid)
        rows.append({
            "label": label,
            "arm": arm,
            "status": "PASS" if verdict.get("allow") else "FAIL",
            "sid_path": str(sid),
            "sid_sha256": verdict.get("sid_sha256"),
            "checkpoint_sha256": verdict.get("checkpoint_sha256"),
            "dataset": verdict.get("dataset"),
            "old_l3_collision": report.get("l3_collision"),
            "old_overall_gate_pass": (
                report.get("l3_collision") is not None
                and report.get("l3_collision") < 0.4),
            "overall_collapse": verdict.get("overall_collapse"),
            "recorded_codebook_occupancy": report.get("codebook_occupancy"),
            "layers": verdict.get("layers", []),
            "reason": verdict.get("reason"),
        })
    payload = {"schema": "genrec.issue1209.historical_audit/1", "rows": rows}
    out = Path(__file__).resolve().parent / "HISTORICAL_AUDIT.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# Issue #1209 historical SID gate audit",
        "",
        "Offline audit of existing artifacts only. No retraining, no SID remapping, no",
        "historical experiment is re-marked invalid; the table records what the new",
        "hard gate would say about the existing SID rows.",
        "",
        "| Arm | Old overall collapse | L1 used/cap (util) | L2 used/cap (util) | L3 used/cap (util) | New gate |",
        "|---|---:|---|---|---|---|",
    ]
    for row in rows:
        if row["status"] == "N/A":
            lines.append(f"| {row['label']} | {row.get('old_l3_collision', 'N/A')} | N/A | N/A | N/A | N/A |")
            continue
        layers = row.get("layers", [])
        cells = []
        for layer in layers:
            cells.append(f"{layer['used']}/{layer['capacity']} ({layer['utilization']:.4f})")
        while len(cells) < 3:
            cells.append("N/A")
        lines.append(
            "| {label} | {collision:.6f} | {l1} | {l2} | {l3} | {status} |".format(
                label=row["label"], collision=row["overall_collapse"],
                l1=cells[0], l2=cells[1], l3=cells[2], status=row["status"]))
    lines += ["", "Failure reasons:"]
    for row in rows:
        if row["status"] == "FAIL":
            lines.append(f"- **{row['label']}**: {row.get('reason', '')}")
    (Path(__file__).resolve().parent / "HISTORICAL_AUDIT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
