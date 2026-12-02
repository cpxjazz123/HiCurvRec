# Issue #476 contract

- Mode: `FROZEN`. The Issue is code-acceptance only: no analysis, training,
  Stage2/Stage3, replay or report execution.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphcut2_rq`, copied file-by-file from
  `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` at baseline commit
  `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a`.
- Queue: the eight earlier graph candidates are implemented with zero Stage2;
  this candidate is queued and is not trained here.

## Only changed level: L2 codebook initialization

1. Initialize L1 exactly as the baseline (same KMeans, seed and `argmin`).
2. On the L1 residual, run the baseline L2 KMeans (`random_state=42`) to get
   global L2 members; initialize L3 KMeans on the L2 residual to get
   `hetero(k) = |unique(L3 label in M_k)| / |M_k|`.
3. `eligible = {k: |M_k| >= 30 and hetero(k) >= median(hetero)}`.
4. Split each eligible **global** L2 member set on the frozen training-induced
   graph using the same normalized-cut partition (Fiedler/median for connected
   components, deterministic component fallback for fragmented graphs).
   Replace the original center with the means of the two `L1 residual` sides.
5. Restore exactly 256 centers with un-split-pair structural merges ordered by
   `x(p,q)=cross_edges/(|M_p||M_q|)`; encoding distance is not the primary key.
   Never merge a split code. Record `x`, sizes and `ncut` changes.
6. L3 initialization then follows the baseline order on the final L2 residual.
   L1 weights, L2/L3 assignment rules, losses, gradients and SID export are
   unchanged.

The candidate rejects `low_edges` as a split blocker only when the induced
graph has no edges; zero-edge codes remain unsplittable.

## Data identity

- graph: `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b`
- item ids: `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d`
- train: `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`

## Falsifiable predictions / verification

- `hetero` is distinct L3 subcodes / L2 size; eligibility is size>=30 and
  hetero>=median.
- A global L2 code whose members span two L1 parents is split as one global
  set; L1 centers remain bitwise unchanged.
- K5+K5 one bridge splits 5/5, cross=1, ncut=2/21; star+isolated records the
  isolate.
- Structural merge selects dense-cross-edge pairs, not close centers without
  edges.
- Zero-overload path returns baseline KMeans centers bitwise.
- Final count 256 with no duplicate centers; split-only/merge-only/both
  receipts are reported.
- Loss, quantization, coordinate readout and gradient norms equal baseline;
  four-rank DDP passes.
- Future criteria: `er = pos/neg`, L1/L2 margins, and per-level zero-hit shares
  (R2 163: 44.0%/33.2%/36.0%). L2 zero-hit share must fall; not evaluated here.
