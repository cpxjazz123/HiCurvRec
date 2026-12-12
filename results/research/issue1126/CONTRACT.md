# Issue #1126 contract - nested curvature gate targets/loss

## Mode / scope

- `INFRA_MODE = FROZEN`; no public Infra/assets/Stage2/Stage3 entry changes.
- First-stage only: target + hierarchical loss wiring + unit tests; **no training**.
- Source: `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_v52_nestedgate_rq`.

## Frozen targets

For each weak component `C` (235 total):

```
v_C=D_C^{1/2}1/sqrt(V_C), P0=v v^T
G_C=(1-beta_C)I+beta_C exp(-t L_C)
Z1=G_C(G_C Z_C)
Z2=G_C Z_C
Z3=Z_C
```

`beta_C=mean|kappa_C|/(1+mean|kappa_C|)`, `t=exp(-kappa_mean)`, same as v51b.
Each target is standardized with the v51b Phase 1 standardization.

## Hierarchical prefix loss

Hard tokens `tokens[:,0:3]`, shared readout `head` (no new head):

```
Q1=embed_code(tokens[:,0])
Q2=Q1+embed_code(tokens[:,1])
Q3=Q2+embed_code(tokens[:,2])   # cumulative quantized
L_graph=(1/3)[Huber(head(Q1),Z1) on beta>0 rows
             +Huber(head(Q2),Z2) on beta>0 rows
             +Huber(head(Q3),Z3) on valid rows]
```

The existing graph ramp 501-1000 and final weight 0.02 are unchanged.

## Shapes / boundaries

| item | requirement |
|---|---|
| targets | `Z1/Z2/Z3` `(9922,32)`, valid 2,052; Z3 rank 32 |
| components | 235; beta min 0, max 1/3; beta>0 rows 1,563 |
| P0 | Z1/Z2 errors `< 1e-10` before standardization |
| beta=0 | all three targets equal `Z` bitwise |
| kappa=0 | zero gate loads Phase 1 for all three |
| prefix | `Q1+embed1+embed2 == quantized` numerically |
| masks | L1/L2 beta>0 only; L3 valid only; equal 1/3 |
| graph/model | A/L unchanged; model 4/4; codebook 256 |
| training | forbidden in this issue |

## Specification note

`G^2 = G(GZ)` is implemented exactly. The additional test phrase
"`G^2 Z` equals `exp(-2tL)Z`" holds only at `beta=1`; with the frozen
`G=(1-beta)I+betaH`, `beta<1` contains the identity term. The measured
actual-beta difference and synthetic beta=1 difference are recorded in
`TARGET_SUMMARY.json` and `SPEC_NOTE.md`.
