Fixed in `ad0bfd903` (`stage2_RQ-VAE/TIGER_2018_hop2diff_rq/hop2diff.py`).

`TwoHopDiffusion.loss` now applies the same `valid_anchor` index to anchors, support ids, target probabilities and mask. Mixed `[0, 1, 1920]` (1920 isolated) gives the same loss and valid-row count as `[0, 1]`; an all-isolated batch returns a finite zero and zero gradients; a single valid anchor runs. Regression: `tests/test_isolated_anchor.py`; the candidate suite is 40 passed (only the two frozen-baseline `test_r48k_geometry` failures remain).
