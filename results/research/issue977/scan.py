"""Post-hoc equivalence scan: k and refinement-iteration variants (no training)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
REPO = Path('.').resolve(); TREE = REPO/'stage2_RQ-VAE/reproduce/TIGER_2018_prq_rq'
sys.path.insert(0, str(TREE))
import prq
x = np.load(REPO/'stage1_GeneEmbedding/output_2018/sentence_t5.npy').astype(np.float64)
proj = PCA(n_components=32, random_state=42).fit_transform(x)
variants = [(1, 25), (2, 10), (2, 25), (5, 25)]
out = []
for topk, iters in variants:
    t0 = time.time()
    state = prq.fit_prq(proj, (256, 256, 256), topk=topk, beta=15,
                        iterations=iters, seed=42)
    tokens, residuals, _ = prq.encode_prq(proj, state)
    diag = prq.diagnostics(tokens, state["codebooks"], residuals)
    out.append({"topk": topk, "iterations": iters,
                "collision": diag["collision"],
                "active_codes": diag["active_codes"],
                "perplexity": diag["perplexity"],
                "O_pi": diag["O_pi"], "K_eff": diag["K_eff"],
                "wall_s": round(time.time() - t0, 2)})
    print(json.dumps(out[-1]), flush=True)
(REPO/'results/research/issue977/scan.json').write_text(json.dumps(out, indent=2) + "\n")
