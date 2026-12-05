## #673 freeze / admission — simplicial m3 expert

- `INFRA_MODE=FROZEN`; issue is a new m3 mechanism, not Infra work.
- Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_simplicialcurv_rq`, copied from `graphcoord/TIGER_2018_graphm3_rq`; `model/*.py` byte-identical (`PROVENANCE.json`).
- Mechanism: 2-simplex faces from the m3 triangle-motif graph; `P(λ)=(1-λ)P_E+λP_T`, λ from mean training local clustering (`0.4290848290`), not test-tuned; 204,756 faces.
- λ=0 end-to-end equality: all arrays and `content_digest` equal `graphm3.build_arrays`.
- Target: `results/research/issue673/graphm3_simplicialcurv_coords.npz`, sha256 `f1876301…`, digest `8d1104f5…`; relative spectral difference `1.4155`.
- Tests: 54 passed; 5 mechanism mutations detected; grad_check PASS (encoder/readout gradients nonzero); 4-rank DDP PASS.
- Stage2: `stage2_a13ee202ab724effbfae024526250d29`, 1000 epochs, 4 ranks, collision `0.0291272`, SID `b16e83f2…`; layer `l3_collision 0.0287240`, `l1_hard_er 11.5618216`.
- Stage3 started with admission `allow=true`.
