## #290 — mechanism verified, curvature study passed (AUC 0.692), R01 dispatched

**Original mechanism (C2/C7/C14)**, `results/research/issue290/VERIFY_ORIGINAL.json`:
* sampling: 396,958 rows → 339,519 `(seen_history[-1], target)` pairs, 0 self-pairs, 323,633 distinct
  (15,886 duplicates), 57,439 rows without history;
* the loss is an in-batch contrastive (the diagonal = the observed successor); the distance is the
  frozen asinh Poincaré metric at the pair's per-item κ (GEOMETRY_OFF=False): loss 70.424 (geometry on)
  vs 7.617 (Euclidean), so the frozen run is the curvature-loss form;
* **gradient routing: the behaviour loss reaches the encoder only** — encoder grad 0.5061, the three
  codebooks `None`; one AdamW step moves the encoder by 0.5509 (w=0.20) vs 0.5024 recon-only. The
  issue's "behaviour term must update the Encoder" holds in the original; no conflict to escalate.

**§2 curvature study** (pre-registered in `CURVATURE_STUDY.md`; temporal isolation: the early-half
graph's curvature vs the late-half persistence; matched on degree bucket × CN bucket × directed
pattern; no leakage): **AUC 0.6921, bootstrap 95 % CI [0.6766, 0.7049]**, both directed patterns
HIGHER ((1,0) 0.6902, (1,1) 0.6957), coverage 2500/2500 per side. Direction fixed: **HIGHER**.

**R01** (`TIGER_r48c10_rq`): the restored r48k2's byte-identical loss/geometry/schedule/codebooks +
the pre-registered **10 % positive replacement** (the highest-κ legal candidate in the observed
successor's cell; the anchors, the pair count and the tensor contract unchanged; fallback keeps the
observed pair). Tests: the ratio-0 stream is bit-identical to the original, legality/determinism/
fallback/manifest, plus the original r48k2 suite — 30 passed. One visible GPU → the original *global*
batches (16,384 items / 8,192 pairs) run single-process, recorded in `INFRA.md`.
