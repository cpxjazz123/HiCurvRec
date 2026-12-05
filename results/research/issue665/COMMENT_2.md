## #665 Stage2 complete — SID admitted

- Run: `stage2_bb8019d722534795a83d061eb6f2ca0f` (4 ranks, 1000 epochs, seed 42, 49 s).
- SID: `results/stage2_RQ-VAE/_runs/stage2_bb8019d7…/TIGER_2018_graphffl_overlapdamp_v2_rq/result/item_sids.json`
- SID sha256: `a9ff36aa68536f795b728c540532af6eb4faf2a916eb1f4b3b79bbe34b826204`
- Collision: `0.0746825` (training count), layer `l3_collision 0.0743802`; allowed by the Stage3 `<0.4` gate.
- Occupancy: `[239, 256, 256]`; L1 max bucket 193.
- `l1_hard_er 11.8158723`; positive prefix hit `0.0896980`; negative `0.0075913`; L3 refinement gain `1.0493688` bits.
- Distinct L2 prefixes `5635`; distinct trigrams `9184`; full SIDs `9922`.
- Stage2 metrics recorded before Stage3: `results/stage2_RQ-VAE/TIGER_2018_graphffl_overlapdamp_v2_rq/stage2_metrics/a9ff36aa….json`.
- Target digest `1bf46a2e…`; coverage `0.7490425`.
- Next: Stage3 frozen protocol (150 epochs, beam 20), then Stage4/R2.
