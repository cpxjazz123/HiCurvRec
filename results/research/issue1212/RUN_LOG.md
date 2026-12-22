# Issue #1212 RUN LOG

- 2026-12-22T03:55Z: Read issue #1212; INFRA_MODE=FROZEN. Verified four frozen RQ2 continuous targets via original `motifgraphsid.py` loaders:
  - full: sha256 `c98d0123...`, digest `7b3005c8...`, coverage 9885/9922
  - p4: sha256 `a9bbdf6b...`, digest `810d3d10...`, coverage 9885/9922
  - k13: sha256 `4e262db1...`, digest `fef213a1...`, coverage 9883/9922
  - c4: sha256 `15aeac4e...`, digest `b338a917...`, coverage 9416/9922
- Candidate trees created from `stage2_RQ-VAE/TIGER_2018_base_cbkrevive_rq` (not from historical motif trees):
  - `TIGER_2018_motifgraphsid_G_full_cbkrevive_rq`
  - `TIGER_2018_motifgraphsid_G_p4_cbkrevive_rq`
  - `TIGER_2018_motifgraphsid_G_k13_cbkrevive_rq`
  - `TIGER_2018_motifgraphsid_G_c4_cbkrevive_rq`
- Structural integration: copied per-variant original `motifgraphsid.py`; added `return_quantized=True` path to candidate `model/model.py`; trainer includes `MotifTarget`, readout head, Huber loss weight 0.05/delta 1.0 on cumulative hard-quantized tensor, DDP head broadcast/grad all_reduce, while retaining `revive_dead_codes` every 10 epochs and all #1210 config/loss/export semantics.
- Tests: each candidate `python3.9 -m pytest <tree>/tests -q` → **17 passed** (full 10.06s, p4 10.03s, k13 10.76s, c4 11.62s); logs `pytest_<g>.log`, `TEST_RECEIPTS.txt`.
- Source hashes and pre-dispatch infra fingerprint: `CANDIDATE_HASHES.txt`, `INFRA_BEFORE.sha256` (50 files).
- No training launched yet.
