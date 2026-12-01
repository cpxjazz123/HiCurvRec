# Issue #389 — source provenance for the GraphRole candidate

- Local baseline: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`, introduced by commit
  `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a`; `train_rqvae.py` sha
  `99f3bece6d3c132905a4e297d7742c4669bddfdcd85bb900415a119122cb8009`.
- Existing run `stage2_2855cfd6a9a644259f8b78ecf8857b47` source: R2 163 snapshot, `train_rqvae.py` sha
  `184f9875a9c2992f8438132b0575abe88fd343302763933604be54fd7b60580e`; it already contains the #380 batch
  and #379 head-sidecar changes, plus the #386 role mechanism. This conflicts with the local baseline
  (diff includes `graphcoord.py`, `model/model.py`, `train_rqvae.py`, wiring tests and the new role test).
- Per the issue, the historical R2-snapshot run is retained as evidence and is **not** retroactively
  relabelled; the local baseline is now the declared source for future GraphRole runs. The mechanism diff
  is exactly the role target/head, both-heads plumbing, and the #380 global-batch + #379 sidecar changes
  already documented in #379/#380.
- No new training is started by this provenance-only issue; the existing #386 result is additionally
  invalidated by #387's corrected role target.
