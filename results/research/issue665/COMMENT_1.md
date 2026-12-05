## #665 freeze / admission — FROZEN, target equivalence proved

- Issue body sha256: `d2e8474…`; checklist C1–C12 written to `results/research/issue665/RUN_LOG.md`.
- `INFRA_MODE = FROZEN` (issue authorizes only the FFL motif migration; no public Infra change).
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphffl_overlapdamp_v2_rq`, copied from `graphcoord/TIGER_2018_graphffl_rq`; `model/*.py` byte-identical (`PROVENANCE.json`).
- Mechanism: `#647/#648` v2 math unchanged; only FFL calibration/target/path bindings.
- FFL calibration reused from `#600`: `results/research/issue600/motif_ffl_curvdiff_coords.npz` (sha256 `ca2eca4…`), curvatures `[0.6000, 0.3752, 0.6018, 0.2942]`, `beta_minus=0`, `beta_plus=0.1191657`.
- β=0 end-to-end equivalence: `raw/coords/mu/sd/valid/item_ids/content_digest` all equal `graphffl.build_arrays` (`zero_curve_all_equal=true`, `build_target.py`).
- Target: `results/research/issue665/graphffl_overlapdamp_v2_coords.npz`, sha256 `26d5e714…`; 136,034 motif edges, 7,432 valid nodes, kernel weight mean `1.05894`.
- Tests: 54 passed (`tests/`), v2 mutation set 5/5 detected, gradient check PASS (encoder grad nonzero), 4-rank DDP smoke PASS.
- Stage2 started `stage2_bb8019d7…`; smoke entry PASS, collision `0.0897`; training running.
