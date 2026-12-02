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

## Aborted first dispatch (engineering fault, no SID)

- run `stage2_13b52c744c8d4027a8c698d951cf87f5`: cold ramp ran to epoch
  500 with `c=(0,0,0,0)` and occupancy `219/254/256`; at epoch 501 the warm
  curvature crashed all four ranks with
  `RuntimeError: Trying to backward through the graph a second time`.
- Cause: the trainer built `bank.curvatures()` once per epoch and reused the
  same autograd graph across every batch of that epoch.
- Fix: rebuild the curvature tensor inside the batch loop; regression test
  `test_curvature_graph_must_be_rebuilt_for_every_batch` pins both the failure
  (shared tensor raises) and the working per-batch pattern.
- The aborted run produced no `item_sids.json`; the corrected dispatch below is
  the single formal run. Suite after the fix: `52 passed`.

## Stage2 formal run (corrected dispatch)

- run `stage2_d3e14557bb6848da8385cc9bd501be12`, four ranks, 1024/rank,
  global 4096, 1000 epochs, seed 42; smoke entry PASS, behavior graph
  NOT_APPLICABLE.
- SID sha256 `8987679ed43c2f36607d07c1ee1b3602538cebcbe8813a86bbc8b2e97d5ea1e9`;
  occupancy `230/256/256`, collision `0.079419`, `l1_hard_er 16.550`;
  gate `allow=true`, quant `0.059838`, rank `4.127`, warnings `[]`.
- Curvature: cold `0` to epoch 500; `[-1.20e-4,-1.51e-4,-2.09e-4,-1.38e-4]` at
  501, about `-6e-5` at 550, `-3e-5` at 750, `[-4.3e-6,-4.8e-6,-3.1e-6,-4.7e-6]`
  at 1000. Tangent radii mean `0.163-0.185`, max `1.25-1.60`.
- Audit `0.044990`, swap Δ `+6.42e-5`.
- Layer record `8987679e….json` written before any Stage3 score
  (`measure_stage2.py`, record sha `9f07bfba…`).

## Stage3 and closure

- generation `Dec-03-2026_02-39-16`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07577103181010819`, `R@10=0.09345228483772` (2,315 hits).
- paired: vs `base_rq` +222, vs `graphm3` −153, vs #507 −3, vs #505 +78,
  vs #509 +214, vs `graphwedge` −136, `graphm3w` −112, `graphm4` +9,
  `graphm34` −11, `graphffl` +11, `graphrecip` +183, R2 163 −235, R2 123 −251.
- first failures `12,504/7,790/1,315/848`; conditional `0.3650/0.7063/0.2681`;
  zero-hit `0.5048/0.8192/0.8723/0.9065`; `l1_hard_er=16.550`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/218/`.
- Outcome: H53/H54/H57 SUPPORTED, H55/H56 REFUTED; cross-motif stage not
  started. See `VERDICT.md`.

## Infra checkpoint 3 (close)

Pending recomputation before the closure commit.
