"""Issue #308: the 8-model scatter (all four-piece-complete 2018 sets)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
audit = json.loads((OUT / "AUDIT_308.json").read_text())
rows = audit["table_all"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for axis, metric, label in ((axes[0], "P", "L1 positive hit rate (P)"),
                            (axes[1], "l2_pos", "L2 positive retention")):
    for row in rows:
        comparable = bool(row["protocol_comparable"])
        tag = row["arm"].replace("TIGER_2018_", "")
        if tag == "beh_rq":
            tag = "beh_rq/" + str(row["run_id"])[-6:]
        if not comparable:
            tag += " (n_ep=0)"
        axis.scatter(row[metric], row["recall10"], zorder=3,
                     facecolor="tab:blue" if comparable else "none",
                     edgecolor="tab:blue" if comparable else "tab:red")
        axis.annotate(tag, (row[metric], row["recall10"]),
                      textcoords="offset points", xytext=(4, 4), fontsize=8)
    axis.set_xlabel(label)
    axis.set_ylabel("Stage3 test Recall@10")
    axis.grid(alpha=0.3)
    axis.set_title("n=%d models (2018; red outline = protocol-inconsistent)" % len(rows))
fig.tight_layout()
fig.savefig(OUT / "SCATTER_308_N8.png", dpi=150)
fig.savefig(OUT / "SCATTER_308_N8.svg")
print("saved", OUT / "SCATTER_308_N8.png")
