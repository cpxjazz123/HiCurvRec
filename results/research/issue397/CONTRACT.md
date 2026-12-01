# Issue #397 contract

- Base: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`, copied file by file; Git SHA and hashes recorded.
- Target: frozen GraphCoord 32-d coordinates preserved; add truncated Ollivier-Ricci signatures:
  each node support has mass 1/2 at itself and 1/2 over its top-8 weighted neighbours (item_id ties);
  ground cost is the unweighted training-graph shortest path capped at 3; W1 solved exactly per edge;
  `kappa = 1 - W1`; per item weighted mean/std over incident edges, bucket-standardised by
  `floor(log2(degree))`, low-variance columns zero, isolated rows excluded.
- Heads: coordinate Huber with cap 0.015 and curvature Huber with cap 0.005, same epoch ramp.
- Unchanged: public hard quantization, Sinkhorn, SID export, Stage3 protocol, global batch 4096,
  four cards, KMeans random_state=42.
- Falsifiable: if L2 losses come from missing neighbourhood transport, Stage3 Recall@10 should exceed
  GraphCoord 0.102939; otherwise H1 is refuted for this target.
