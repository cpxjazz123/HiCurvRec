## Layout correction: formal run is four-card

The first dispatch used the single-card branch because I read the issue's closing "冻结单卡口径" as a
layout freeze. The owner corrected this: the host has four L40S cards and the frozen Stage2 recipe is
four ranks. The single-card Stage2/Stage3 are therefore diagnostic only; the Stage3 launched from the
single-card SID was stopped before producing any result.

Formal four-card Stage2:
- run_id `stage2_bb6510c338e84c0188dbbda3d1a5124c`, `world_size=4`, per-rank batch 4096, total batch 16,384, seed 42, 1000 epochs, 35.1 s.
- SID sha256 `a391f88c3e4827d085f0418faf632932315ef0046eb7536d89442bf43ab253c2`; collision **0.073272**.
- occupancy L1/L2/L3 = **110 / 253 / 256**; max bucket **491 / 127 / 65**.
- §63 record `results/stage2_RQ-VAE/TIGER_2018_graphcoord_rq/stage2_metrics/a391f88c3e4827d085f0418faf632932315ef0046eb7536d89442bf43ab253c2.json`; L3 refinement 1.548 bits.
- Stage3 quality gate passed (collision 0.0733, quant error 0.0728, effective rank 5.67); Stage3 is now running in the four-rank layout.
- The single-card diagnostic (`stage2_82f217…`: collision 0.065914, occupancy 125/254/256) is recorded in `RUN_LOG.md` and is not used for the formal conclusion.
