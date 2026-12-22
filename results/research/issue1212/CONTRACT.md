# Issue #1212 contract

- Scope: Amazon 2018 Instruments; exactly four new independent candidate trees derived from #1210 `TIGER_2018_base_cbkrevive_rq`.
- Fixed structural targets (original RQ2 continuous next-item JSD similarity, no re-generation):
  - `G_full` → `TIGER_2018_motifgraphsid_G_full_cbkrevive_rq`
  - `G_p4` → `TIGER_2018_motifgraphsid_G_p4_cbkrevive_rq`
  - `G_k13` → `TIGER_2018_motifgraphsid_G_k13_cbkrevive_rq`
  - `G_c4` → `TIGER_2018_motifgraphsid_G_c4_cbkrevive_rq`
- Frozen targets: `results/research/motifgraphsid/stage5_targets/rq2_G_{full,p4,k13,c4}/target.npz`; verify sha256/digest with original `motifgraphsid.py` loaders (already verified).
- Structural path: copied original `motifgraphsid.py` (hash-bound `MotifTarget`, `build_readout`, `structure_distillation_loss`) into each tree; trainer adds readout head to optimizer, uses `model(batch, return_quantized=True)` public cumulative hard quantized tensor, Huber weight `0.05`, delta `1.0`, DDP broadcast of head init and mean all-reduce of head gradients; original model/config/quantization and inference path unchanged.
- #1210 revival: exact same `CODEBOOK_REVIVAL_INTERVAL=10`, `revive_dead_codes` algorithm, rank-0 residual source, broadcast order and optimizer semantics; no per-arm tuning.
- Training protocol: 4-card DDP, per-rank batch 4096, seed 42, 1000 epochs, 3×256 codebooks, latent 32, same config JSON hash; no warm-start; no T5 unless public `issue1209.v1` gate PASS (overall collapse <0.40 and every layer >=128/256).
- Stage4: native dynamic vocab per SID; frozen T5 protocol (150 epochs, seed 42, beam 20, deterministic, validation selection, test once); Stage5 diagnostics per existing framework.
- Non-goals: no new fusion/quantization search, no multi-seed, no old SID Stage4, no modifications to baseline or historical artifacts.
