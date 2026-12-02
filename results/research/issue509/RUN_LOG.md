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

## Stage2 formal run

- run `stage2_c83ab6cb53bd4c0c8c7f426f7e9f19da`, four ranks, 1024/rank,
  global 4096, 1000 epochs, seed 42; smoke entry PASS (254/245/248,
  collision 0.090103), behavior graph NOT_APPLICABLE.
- SID sha256 `3ab7266fae76f4f4244bc98167b232794be7737a43dc6962ddc573a235b8bc72`;
  occupancy `250/255/256`, collision `0.042431`, `l1_hard_er 17.907`;
  gate `allow=true`, quant `0.066524`, rank `5.673`, warnings `[]`.
- Stage2 layer record `3ab7266f….json` written before any Stage3 score
  (`measure_stage2.py`, record sha `50ba0cf7…` after the audit-field extension).
- Geometry: gate `0.3250/0.3175/0.3575`, c `0.14641/0.10342`; relational loss
  `0.2806 -> 0.0125 -> 0.00726` over epochs 501/751/1000; point audit
  `0.064671` (swap +`1.686e-4`), relational audit `0.010106` (swap +`1.044e-4`).
- Compressed radii: H max `1.370`, E max `2.123`, S max `0.949`.

## Stage3 and closure

- generation `Dec-03-2026_01-39-26`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07056353948005813`, `R@10=0.08481349911190053` (2,101 hits).
- paired: vs `base_rq` +8, vs `graphm3` −367, vs #507 −217, vs #505 −136,
  vs `graphwedge` −350, `graphm3w` −326, `graphm4` −205, `graphm34` −225,
  `graphffl` −203, `graphrecip` −31, R2 163 −449, R2 123 −465.
- first failures `11,862/9,468/663/678`; conditional `0.2666/0.8074/0.2440`;
  zero-hit `0.4788/0.8611/0.8878/0.9152`; `l1_hard_er=17.907`.
- Stage4 `PASS/archive_ready=true/issues=[]`
  (`results/research/stage4/audits/audit_20261202T145006Z.json`); replay
  13/13 PASS from the generation directory; R2 six-piece `r2:genrec/216/`.
- Outcome: H48/H49/H52 SUPPORTED, H50/H51 REFUTED; cross-motif transfer not
  started (issue stage-two condition unmet). See `VERDICT.md`.

## Infra checkpoint 3 (close)

Pending recomputation after the closure commit.
