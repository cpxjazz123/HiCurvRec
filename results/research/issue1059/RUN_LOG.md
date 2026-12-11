# Issue #1059 run log — v24 recip pilot formal Stage2/Stage3

## Issue snapshot

- issue: 1059
- title: 【图结构监督迭代】【实跑】授权 v24 recip pilot 单卡 Stage2/Stage3（锁定 25943592f；首负即停；禁 Stage4/R2）
- state at start: OPEN
- body sha256: `aaea24467f266f6168c8d599de9ab94102d5fed86e63ed94f1569cc1c7dbc0d6`
- local issue snapshot: `results/research/issue1059/issue.json`
- HEAD at start: `93a42fb14cac864935924e653a87d354fb0d9f9e`

## INFRA_MODE

`FROZEN`. The issue does not authorize new/updated public infrastructure; no
`tools/`, `assets/`, frozen target, or Stage3 training entry is modified here.
The mechanism tree is the locked pilot from #1058.

## Does this issue require training?

Yes. The acceptance metric is Stage3 hits@10 against the Phase 1 recip
baseline 2,136; it cannot be recovered from existing artifacts because the v24
pilot has never trained. This run is the single authorized formal run.

## Locked candidate

- tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v24_edgeweight_active_rq`
- locked implementation commit: `25943592f`
- tree file list hash: `results/research/issue1059/tree_sha256.txt`
  (`sha256: 70ac8c74297fb1987d9db92d0c178ef5a8a32b1546ff178fc9cfd5aa9f12334e`)
- model files: 4/4 byte-identical to the Phase 1 recip base (#1058 evidence)
- frozen target: `results/research/issue956/graphrecip_k64_base_coords.npz`
  (`e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23`)

## Acceptance checklist (frozen from issue body)

| id | criterion | mechanical check |
|---|---|---|
| C1 | only recip pilot, exact locked tree | tree path + `git diff 25943592f -- tree` empty |
| C2 | Stage2 single card, micro 1024 + accumulation 4 = global 4096, 1000 epochs, seed 42, KMeans 42 | run metadata/log; tree constants |
| C3 | 2x10 determinism gate and 2x≥520 graph-regime probe pass before formal run | phase-a receipts + graph probe receipts |
| C4 | record SID SHA, three-level collision, occupancy, P/N/C, `l1_hard_er`, edge-weight distribution | `STAGE2_EVIDENCE.json` |
| C5 | Stage3 single card, per-rank 1024, 150 epochs, seed 42, beam 20, same-run beam, no replay | launch metadata + trace |
| C6 | record `test_final.json`, layer hits, R@10, L1/L2/L3/full, conditional hits, first full-SID loss, collision/occupancy | `STAGE3_EVIDENCE.json` |
| C7 | compare against Phase 1 recip baseline 2,136; positive only if hits > 2,136; negative stops and diagnoses layers | `VERDICT.md` |
| C8 | no Stage4/R2, no multi-seed/repeat/replay, no other motifs, no model/frozen/runtime edits | reports + git diff |
| C9 | evidence under `results/research/issue1059/` | directory |

## Pre-blocker status

Issue #1056 recorded `tools/stage2_runtime.anticollapse` as missing. The current
formal launch path (owner change `1913f6f47`) no longer performs MCP admission or
pre-run smoke; `stage2_start` freezes source and starts the trainer directly.
No anticollapse module is imported by the current launch path. We therefore do
not modify public infra, and we run the issue-mandated probes manually as
evidence. This is recorded as a **superseded pre-blocker**, not silently skipped.
The frozen candidate does not import anticollapse.

## Assets and environment

- assets manifest: `assets/manifest.json` (`sha256` in `infra_baseline.sha256`)
- dataset: `results/stage0_build_parquet_2018/` and
  `stage1_GeneEmbedding/output_2018/sentence_t5.npy`
- Python: Stage2 `genrec_env_v2/bin/python3.9`; Stage3 `genrec_env/bin/python3.10`
- GPU: one visible NVIDIA A100-SXM4-80GB
- infra baseline: `results/research/issue1059/infra_baseline.sha256`
  (`sha256: 2ad41720fbee06b81ad001a00647d41d5c22ae33e3b7e89c5a6ebbb5c2f2e687`)

## Executed steps

- [x] frozen issue and acceptance checklist
- [x] confirmed locked candidate tree matches `25943592f`
- [x] confirmed one visible GPU and deterministic MCP defaults
- [ ] 2x10 determinism probe
- [ ] 2x520 graph-regime probe
- [ ] formal Stage2 1000 epochs
- [ ] SID evidence
- [ ] formal Stage3 150 epochs
- [ ] metric reconciliation and verdict

## Stage2 sealed run

- run_id: `stage2_4ef672ac6a7243b6871ef8b295517376`
- immutable source: `results/stage2_RQ-VAE/_runs/stage2_4ef672ac6a7243b6871ef8b295517376/TIGER_2018_graphrecip_v24_edgeweight_active_rq/src`
- world_size: 1; micro-batch 1024; gradient accumulation 4; global 4096; epochs 1000; seed 42
- train_end epoch: 1000; final collision: `0.03799637169925418`
- SID sha256: `69920877bb9a43ef96248d250964feff04145991082242ad0c9cd47b08518b8b`
- checkpoint sha256: `038e4faf8a2a94df8b762c13fc1e8e3ca8bae1e6feef76281575678847cf3ee2`
- evidence: `STAGE2_EVIDENCE.json`, `stage2_metrics/69920877...json`, `stage2/start_r4.json`, `stage2/status_completed.json`

The worker's completion receipt was not written because the refactor left `_stage2_finished` outside the wildcard import; the error is recorded, the fixed service is committed, and the actual 1000-epoch artifacts are the authoritative result. No retraining was performed.

## Stage3 sealed run

- SID: `results/stage2_RQ-VAE/_runs/stage2_4ef672ac6a7243b6871ef8b295517376/TIGER_2018_graphrecip_v24_edgeweight_active_rq/result/item_sids.json`
- variant: `TIGER_2018_graphrecip_v24_edgeweight_active_rq`
- single GPU; per-rank 1024; 150 epochs; seed 42; beam 20; same-run beam
- start evidence: `stage3/start_r2.json`

## Final Stage3 result

- Stage3 status: `finished`; live processes: none
- n_eval: 24,772; R@10: `0.07883901178750202`; R@5: `0.06567899241078637`
- full hits@10: **1,953** vs Phase 1 **2,136** → **NEGATIVE**
- layer hits: L1 9,957; L2 3,229; L3 2,515; full 1,953
- trace merge: `rank_mismatches=0`; rows 24,772
- evidence: `STAGE3_EVIDENCE.json`, `LAYER_DIAGNOSIS.md`, `VERDICT.md`, `stage3/status_finished.json`
- stopped per issue negative branch: no other motif, Stage4, R2, replay, or second seed.
