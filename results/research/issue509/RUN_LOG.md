# Issue #509 run log

## Mode

`FROZEN`: the issue authorizes a candidate mechanism and its dedicated tests,
not public infrastructure. Candidate is a file-for-file copy of
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` per the issue's explicit path.

## Inputs verified (sha256)

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be…b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05…5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664…15712d` |
| `results/research/issue488/motif_tri_coords.npz` | `25cc820c…19c5ca1` |

## Infra checkpoint 1 (start)

`results/research/issue509/infra_start.json`: 74 files in the import closure of
`tools/iteration/`, `tools/research/stage2/`, `tools/research/verification/`,
`assets/manifest.json`, `stage3_T5Train/train_HG-Rec.py`, `CLAUDE.md`, this
skill; no missing seeds. Unresolved dynamic imports are the two known
non-literal imports of the iteration tooling (plan-time forced RUN).

## Implementation and tests

- Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_prodcurv_rq`: file-for-file copy
  of `graphcoord/TIGER_2018_graphm3_rq` plus `curvature.py` (#507 primitives,
  unchanged), `productcurv.py`, `productcurv_reference.py`, two test files and
  the rewritten product DDP smoke; `train_rqvae.py` wiring is the only modified
  inherited file (its diff is the head/product creation, loss call, gradient
  sync, per-epoch gate/curvature record and audit/export block).
- `PROVENANCE.json`: 5 added files, 2 changed, 0 removed; baseline commit
  recorded.
- Suite: `53 passed` in 9.60 s (`tests.log`; the first cold run was 210 s).
- Mutations A-D all caught (`mutation_a..d.log`, `MUTATIONS.md`).
- Four-rank gloo, two steps (cold `weight=0` then `weight=0.02` + non-zero
  target): `DDP_OK world=4 loss=1.58571982 coord=0.63956624 rel=0.10243078
  gate=[0.333555,0.333555,0.332889] c=[0.125062,0.124938]
  alpha_h=1.90821e-05 alpha_s=8.38437e-06 gamma=0.000219343`; all-gather
  equality across the four ranks passed (`ddp_smoke.log`).

## Infra checkpoint 2 (pre-dispatch)

`infra_prelaunch.json`: 74 files, zero drift versus `infra_start.json`.
