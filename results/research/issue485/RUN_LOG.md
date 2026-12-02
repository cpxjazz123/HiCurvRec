# Issue #485 run log

## Mode

`FROZEN`: the issue authorizes a candidate mechanism and its dedicated tests, not public
infrastructure. The candidate is a file-for-file copy of
`stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`.

## Inputs verified

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be...b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05...5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664...15712d` |
| `results/research/issue378/graph_coords.npz` | `a386926a...9971ef` |

## Target

`results/research/issue485/square_cluster_target.npz`
sha256 `17613ce2aec92d7c5f95ecf62b487e27a14bc8cf3b29091167740eb78ce20e9d`.
Valid 9,882; masked 40 (9 isolated + 31 degree-one); non-zero C4 9,755;
total four-cycles 28,566,452; Pearson after bucket z-score `0.018968`,
Spearman `0.040698`; both pass the `<0.05` gate.

## Tests

- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphsq_rq/tests -q` -> 36 passed.
- Four-rank gloo smoke: `DDP_OK world=4 loss=1.62283814 sq=0.03600852`.
- Machine admission: entry PASS (254/248/246 codewords, collision 0.091111);
  behavior graph `NOT_APPLICABLE` (the frozen asset is read directly, no canonical
  behavior-graph declaration).

## Next

Freeze the immutable Stage2 run, launch four ranks, then SID quality, Stage3, Stage4,
analysis and R2.

## Stage2 formal run

- immutable run `stage2_issue485_r1`, entry
  `results/stage2_RQ-VAE/_runs/stage2_issue485_r1/TIGER_2018_graphsq_rq/src/execution_entry.py`;
  result `.../result`.
- four ranks, 1024/rank, global 4096, 1000 epochs, seed 42; wall `50.269 s`.
- epoch 1 / 500: `sq_weight=0`, `sq_loss=0`; epoch 501 `sq_weight=2e-05`,
  `sq_loss=0.398651`; epoch 750 `0.005`, `0.103295`; epoch 1000 `0.01`, `0.035830`.
- final raw unique `6677/9922`, collision `0.327051`; occupancy L1/L2/L3 unique
  `72/249/256`, max buckets `5217/486/69`.
- SID sha256 `5c22f22a4976bc981a22ca96aa61f53c27567861c5522f547378bbac82dba7dd`.
- `sq_audit_loss=0.0362521969`, `sq_audit_swap_delta=6.9201e-05`.
- layered record: `results/stage2_RQ-VAE/TIGER_2018_graphsq_rq/stage2_metrics/5c22...json`;
  L3 collision `0.327353`, `l1_hard_er=1.339436`, encoding change vs R2 163 L1
  `0.996271`, L1+L2 `1.0`, L1+L2+L3 `1.0`.

Engineering note: the copied `_repo_root` accepted `results/` as the repository root
inside `_runs` (because `results/stage1_GeneEmbedding` exists). The candidate now
requires `stage2_RQ-VAE/baseline` and the real `stage1_GeneEmbedding/output_2018/sentence_t5.npy`
before accepting a root; this is a candidate-path fix, not a public Infra change.

## Stage3 formal run

- generation `results/stage3_T5Train/TIGER_2018_graphsq_rq/logs/Amazon_2018_Instruments/Dec-02-2026_18-55-00`;
  four ranks, 150/150 epochs, seed 42, beam 20; frozen protocol check `ok=true`.
- `test_recall@5=0.06729371871467786`, `test_recall@10=0.08473276279670595`,
  `test_ndcg@5=0.05733176259734734`, `test_ndcg@10=0.06293643843522033`, `n_eval=24772`.
- same-run trace written by the test phase (`decode_trace.npz` `rank_mismatches=0`,
  `decode_trace_manifest.json`, `decode_trace_shards/`, `predictions/`,
  `decode_trace_table.csv` + `meta.json`); no test-time replay.

## Stage4 audit

- `arm=TIGER_2018_graphsq_rq`, `verdict=PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/issue485/stage4_audit.json`, audit `audit_20261202T080417Z.json`).

## Analysis, reconciliation, archive

- `analyze_stage3.py` -> `stage3_analysis.json` (log `analysis_r1.log`): paired vs R2 163
  `-451` hits (`-1.8206` pp), vs R2 123 `-467` hits (`-1.8852` pp); L1/L2/L3/full first
  failures `195/11341/9873/1264`; conditional `L2|L1=0.538552`, `L3|L2=0.254080`.
- `tools/iteration/replay.py` -> `replay_r1.log`: all SID-chain, independent-reduction and
  artefact checks PASS; `sq_audit_loss` independently rebuilt `0.0362360` vs recorded
  `0.0362522` (float64 vs float32, tolerance `1e-4`); archived state dict hash
  `3e77e28a…` equals the audited one.
- `l2_target_alignment.json`: between-L2-code share of the C4 target variance `0.945650`
  versus `0.289361` for the frozen GraphCoord SID.
- tests re-executed with persisted log: `tests_r1.log` (37 passed, exit 0);
  `ddp_smoke_r1.log` (`DDP_OK world=4`, exit 0).
- R2 six-piece archive `r2:genrec/195/` (`r2_upload.log`), ledger key
  `TIGER_2018_graphsq_rq/5c22f22a4976`.
- Outcome: negative vs both references, protocol-compliant; `VERDICT.md` closes the issue
  as a completed experiment, H6/H9 REFUTED, H7 SUPPORTED, H8 INCONCLUSIVE.
