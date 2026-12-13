## Evidence correction complete

- Clean checkout: target tests now **skip** with
  `host-local assets missing: assets/behavior_graph_2018/forward.npz, results/research/issue956/graphrecip_k64_base_coords.npz`
  (no `FileNotFoundError`).
- `AUDIT.md` E1 is corrected to **NOT SATISFIED / HOST-LOCAL**; the earlier
  `E1 PASS` and "target NPZ not required" claims are retracted.
- `WHITEBOX.md` documents the host-local dependency and a portable `python3`
  command without absolute paths.
- Identity adds `host_inputs` with both paths + SHA-256, `host_local=true`,
  `git_reproducible=false`, `moved_threshold=1e-8`,
  `mean_displacement_norm=0.0229434`, `beta_zero_components=218`,
  `beta_degree_component_spearman=0.681123`.
- Host tests: target 12 passed, full tree 76 passed.
- Target SHA `e49da2f50b9d...` and digest `6b9dea94000f...` unchanged.
- No mechanism math, graph, target, or training changed.
