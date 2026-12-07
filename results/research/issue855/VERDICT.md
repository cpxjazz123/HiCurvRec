# Issue #855 VERDICT — PASS: the five-motif K_geo v23 series is reproducibly closed

**C1, C2, C3 satisfied. No training; no candidate tree or model change.**

- One shared K_geo v23 formula (single implementation, no motif branch, no lookup, no `K_- * K_+`)
  reproduces every arm's kernel weights **bit-identically (max abs 0.0)** and every frozen
  kernel distribution **exactly (0.0)**; targets match at SVD tolerance (Procrustes 2.42–2.52e-8,
  max |Δcoord| ≤3.3e-6).
- Zero-curvature degeneration K≡1 holds; all weights are positive, finite, zero-diagonal; the four
  undirected arms are explicitly symmetric; ffl is the directed arm (stored CSR order, one-sided
  diffusion).
- `model/*.py` **20/20** byte-identical to the `graphcoord/TIGER_2018_<motif>_rq` baselines.
- SUMMARY_V23 cross-check **PASS** for all five arms: SID sha, target sha, hits/R@10/NDCG@10,
  checkpoint sha, Stage4 `PASS` + `archive_ready`, R2 ledger (arm + SID sha12), replay
  `reduction_match=true`/`sid_chain=PASS`.
- Read-only acceptance test: **3 passed**.
