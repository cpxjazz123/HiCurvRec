"""Issue #308: the P / L2-retention vs Stage3 R@10 scatter (reads TABLE_308.json)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent
df = pd.read_json(OUT / "TABLE_308.json")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for axis, metric, label in ((axes[0], "P", "L1 positive hit rate (P)"),
                            (axes[1], "l2_pos", "L2 positive retention")):
    x = df[metric].to_numpy(dtype=float)
    y = df["recall10"].to_numpy(dtype=float)
    axis.scatter(x, y, color="tab:blue", zorder=3)
    for index, (xi, yi) in enumerate(zip(x, y)):
        tag = df.loc[index, "arm"].replace("TIGER_2018_", "")
        if tag == "beh_rq":
            tag = "beh_rq/" + str(df.loc[index, "run_id"])[-6:]
        axis.annotate(tag, (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=8)
    axis.set_xlabel(label)
    axis.set_ylabel("Stage3 test Recall@10")
    axis.grid(alpha=0.3)
    axis.set_title(f"n={len(x)} models (2018, same protocol)")
fig.tight_layout()
fig.savefig(OUT / "SCATTER_308.png", dpi=150)
fig.savefig(OUT / "SCATTER_308.svg")
print("saved", OUT / "SCATTER_308.png")
