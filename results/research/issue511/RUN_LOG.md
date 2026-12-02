# Issue #511 run log

## Mode

`FROZEN`: the issue authorizes the candidate mechanism and its dedicated
tests. The candidate is a file-for-file copy of
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` per the issue's explicit path.

## Inputs verified (sha256)

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be…b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05…5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664…15712d` |
| `assets/behavior_graph_2018/metadata.json` | `7b6ccc7f…08fa2` |
| `results/research/issue488/motif_tri_coords.npz` | `25cc820c…19c5ca1` |

## Infra checkpoint 1 (start)

`results/research/issue511/infra_start.json`: 74 files in the import closure of
the iteration tooling, Stage2 admission, verification, `assets/manifest.json`,
the Stage3 entry, `CLAUDE.md` and this skill; no missing seeds.

## Implementation and tests

- Candidate: copy of `graphcoord/TIGER_2018_graphm3_rq`; added `curvature.py`
  (#507 primitives), `mobiusq.py`, `mobius_reference.py`, `model/mobius.py`,
  two test files; modified `model/model.py`, `train_rqvae.py` and the DDP smoke.
- Suite: `51 passed` in 11.63 s (`tests.log`).
- Mutations A-D caught (`mutation_a..d.log`, `MUTATIONS.md`).
- Four-rank gloo, cold `c=0` then warm `graph=0.02`:
  `DDP_OK world=4 loss=1.06246305 graph=0.01052952 quant=0.99137592
  c=[0.00075,0.00075,0.00075,-0.00075] alpha_grad=0.00654036
  head_grad=0.0354257`; all-gather equality passed (`ddp_smoke.log`).

## Infra checkpoint 2 (pre-dispatch)

PENDING.
