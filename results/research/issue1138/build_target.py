from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v58_formanorth_rq"
sys.path.insert(0, str(TREE))
import formanorth as FS
import graphrecip as GR
target = ROOT / "results/research/issue1138/target/motif_recip_formanorth_coords.npz"
identity_path = ROOT / "results/research/issue1138/target/target_identity.json"
ref = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
with np.load(ref, allow_pickle=False) as d:
    ids = np.asarray(d["item_ids"], dtype=np.int64)
start = time.time()
arrays, identity = FS.build_target(GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz"), ids)
print("build seconds", time.time() - start)
print("gate", identity.get("quality_gate", {}).get("status"))
print("rho", identity.get("edge_degree_spearman"), "raw", identity.get("raw_edge_degree_spearman"))
print("moved", identity.get("moved_fraction"), "tvar", identity.get("t_component_var"), "r", identity.get("distinct_r_values"))
print("rank", identity.get("rank_scope_min"), identity.get("rank_bad_coverage"), identity.get("excluded_rank_coverage"))
print("tri", identity.get("orth_triangle_pearson"), "pairs", identity.get("distinct_t_beta_pairs"))
if identity.get("quality_gate", {}).get("status") != "PASS":
    print(json.dumps(identity.get("quality_gate"), indent=2))
    raise SystemExit(2)
FS.save_target(arrays, identity, target, identity_path)
ident = json.loads(identity_path.read_text())
copied = ROOT / "results/research/issue1138/TARGET_IDENTITY.json"
copied.write_text(identity_path.read_text())
print(json.dumps({"sha": ident["target_sha256"], "digest": ident["target_digest"], "valid": ident["valid"], "components": ident["components"]}))
