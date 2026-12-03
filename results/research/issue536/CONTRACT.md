# Issue #536 contract — RicciFlowRQ

## Mode
`FROZEN`: candidate `stage2_RQ-VAE/TIGER_2018_graphm3_ricciflow_rq`, copied file-for-file
from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; `model/` stays byte-identical.
The only mechanism change is the offline target: raw triangle adjacency ->
zero-bias discrete Ricci-flow weighted triangle adjacency.

## Mechanism
- Support `B_M = 1[A_M>0]`, `d_u = sum_x B_M(u,x)`, `T_M = (B_M^2) . B_M`.
- `kappa_M(u,v) = 2/d_u + 2/d_v - 2 + 2 T_uv/max(d_u,d_v) + T_uv/min(d_u,d_v)`.
- `gamma_raw = Cov(log A_M, kappa_M)/Var(kappa_M)`;
  `gamma* = 1.5 tanh(gamma_raw/1.5)`.
- `W_M = A_M .* exp(-gamma* kappa_M)`; support and edge count unchanged.
- `S = D_W^-1/2 W_M D_W^-1/2`, `G = S + 0.5 S^2` (diagonal removed), rank-32
  `svds(v0=default_rng(42))`, sign-locked, column z-score over valid nodes — the exact
  #488 protocol, so `gamma*=0` is bitwise the #488 target.
- Training: unchanged `#488 graphm3` backbone, `nn.Linear(32,32)` readout, full-code
  `q1+q2+q3` Huber, cold 1–500, ramp 0→0.02 over 501–1000, no prefix term.

## Target identity
`results/research/issue536/motif_tri_ricciflow_coords.npz`
(`issue536`, not `issue535`: the issue text carries the reproduction issue's number).
Declared in the candidate `graphcoord.py` as `TARGET_REL/TARGET_SHA256/TARGET_DIGEST/
TARGET_RULE_ID = curvature_gain.discrete_ricci_flow.v1` and persisted in the §63 record.

## Frozen inputs and protocol
`train.parquet 813b24be...`, `undirected.npz 21307d05...`, `item_ids d425d664...`,
`metadata 7b6ccc7f...`. Four ranks, 1024/rank, global 4096, seed 42, 1000 epochs;
SID gate < 0.40; Stage3 150/seed42/beam20 same-run trace; Stage4 PASS; R2; one run.
