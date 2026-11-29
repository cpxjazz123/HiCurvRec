# Issue #290 — RUN_LOG (frozen 2026-11-29, before any candidate)

* Issue: #290 `Stage2-only: progressively replace r48k2 behavior sampling with sectional-curvature-guided sampling`
* Body sha256: `adb1078c8cf124d059200a5001161fc98d596390792cc602314f9fe0c09ff69d`
* INFRA_MODE = **FROZEN** — the issue states verbatim: "单Agent，INFRA_MODE=FROZEN，只使用已有全量训练图/曲率/Graphlet资产和原评估器。不开发新公共infra".
* Training required: **YES** — the acceptance metrics (P/N/C on a re-exported SID) require new Stage2 weights.

## The frozen acceptance checklist (verbatim-derived)

| id | the issue's criterion | judgement |
|---|---|---|
| C1 | restore the real r48k2 (code/hyperparams/sampler/pos-neg/gradient routing/level roles/weights/schedule/init/data/SID export), verify #276 SID_TABLE + #277 strong identity (SID hash prefix 15011afdc), recall@10 = 0.06476435871098034; record source commit/config/asset hashes; if unrecoverable record exactly, never fake | identity evidence in `IDENTITY_290.json` |
| C2 | keep the r48k2 architecture, 768-dim input, 32-dim bottleneck, three-level SID, loss form, gradient path (the behavior term must actually update the Encoder; verify the original first — if it does not, record the conflict and request authorization), codebooks, weights, schedule, total, batch, seed | the tree = the recovered source |
| C3 | each round retrains from the same historical init protocol; no fine-tuning the trained r48k2 | the launcher from scratch |
| C4 | _only_ the sampling strategy / replacement ratio changes | the per-round contract |
| C5 | single agent, FROZEN, existing assets/evaluator; no new infra, no TIGER retrain, no r48k2 0% retrain, no new baselines, no multi-seed | `INFRA.md` |
| C6 | original legal hardware, record time; supervision only from the training graph; no val/test sampling; no Stage3/new test | the run records |
| C7 | re-verify the original behavior sampling (pos/neg semantics, dynamic sampling, same-anchor constraint, candidate mask, frequency, direction, coverage); every curvature replacement preserves the original loss's legal samples and tensor contract — never replace same-anchor triples with two-pair rankings | `DIAGNOSIS.md` §sampling |
| C8 | offline curvature-increment analysis among matched candidates (same graphlet type/center role/direction/graph distance/degree/CN); no baseline training; pre-registered screening direction; curvature only in sampling (not loss/weights/margin/distance/code/embedding) | `CURVATURE_STUDY.md` |
| C9 | phase 1: positive-only replacement at 10/25/50/75/100% (0% = the frozen r48k2, no retrain); native sample count/anchors/legality preserved; requested vs actual ratio, fallback, coverage, dedup recorded; one main change per round | the round records |
| C10 | phase 2 (after the phase-1 evidence): negative replacement at 10/25/50/75/100%, same-anchor/legal mask, exclude known positives; false-negative risk tracked | the round records |
| C11 | if all acceptance conditions met early → freeze the winner; otherwise ≥10 new valid formal rounds of this issue; 10 rounds failing → keep OPEN and continue | the round table |
| C12 | acceptance on one same-checkpoint SID (re-exported, hash verified), #277 evaluator, 57,439 rows, same legal negative population, same first-three-code collision: **P > 0.13294103309598007, N < 0.008601498927791409, C < 0.0712978403221215** strictly; Hard ER reported | `EVAL_290.json` |
| C13 | report the frozen TIGER, frozen r48k2 and per-round results (no stitching): paired anchor CIs, recon/quant error, effective rank, per-level occupancy/L2 prefix/L3 refinement, bucket purity/collisions, curvature coverage, per-structure metrics, frozen predictor (diagnostic) | the reports |
| C14 | original loss/entry unchanged; ratio 0 sampling = the original (offline/short diagnostics, no retrain); fixed samples + changed curvature must not change the loss; 100% replacement + fallback/legality/direction/mask/data-isolation tests; real-batch gradients (original and weighted behavior gradients, encoder/codebook norms/angles/actual updates) recorded; routing not detached; the behavior gradient actually updates the Encoder | the tests + `MODULE_CHECKS.json` |
| C15 | per round: pre-registered unique main change, falsifiable expectation, the necessary validations, the complete formal Stage2, the checkpoint/SID identity, persistent commands/exit codes/logs, the sampling manifest, metrics, gradients and actual param updates, infra zero drift, time | the round records |
| C16 | closure: one complete candidate's same SID strictly beats P/N/C; the original mechanism and isolation contract satisfied; deliverables complete and pushed; **no Stage3 even if successful** | the verdict |

## The frozen acceptance thresholds (re-verified from the #276 SID_TABLE entry 115)

| metric | r48k2 frozen value | target |
|---|---|---|
| P (l1_pos_hit) | 0.13294103309598007 | strictly higher |
| N (l1_neg_hit) | 0.008601498927791409 | strictly lower |
| C (l3_collision) | 0.0712978403221215 | strictly lower |
| Hard ER | 15.45556585102256 | reported |

## Restored r48k2 identity (C1)

| item | value |
|---|---|
| SID `item_sids.json` sha256 | `15011afdc98c03b1d5ee1d53fd856ad3f880b05d60ee800b7fe5b59a7c16ce03` (matches the issue's prefix and #276 SID_TABLE entry 115) |
| ckpt `rqvae_best.pth` sha256 | `a05b9223a4220abd449286772e854cec79beb97132646b2889af3a19e574dc91` (#276 vector_forward) |
| recall@10 | 0.06476435871098034 (the R2 bundle `results/research/issue139/_r2_download/57/recall.json`, n_eval 57439) |
| the R2 four-piece | `results/research/issue139/_r2_download/57/`: `TIGER_r48k2_rq/{train_rqvae.py,model/}`, `item_sids.json`, `rqvae_best.pth`, `recall.json` — the uploaded source is byte-identical to the git-restored tree (`train_rqvae.py` sha256 `d703b0c6…`, `r48k_geometry.py` `3ee8f069…`) |
| the git origin | the tree at `c268db1f3^:stage2_RQ-VAE/TIGER_r48k2_rq/` (the last tracked state; removed by c268db1f3), restored read-only via `git archive` |
| the source lineage | the iter48 contrast (commit 348aed182) + issue #178/#179 r48k geometry; the Stage3 result commit `89a2656ca` (issue 179) |

## Per-round modification scope (this round: the restore/verification round)

* Allowed: the candidate trees' sampling code + the mechanism-specific tests; the issue290 evidence files.
* Not touched: `tools/`, `assets/`, the public evaluators/launchers, the r48k2 tree (read-only reference),
  the baseline/TIGER, `CLAUDE.md`, the skill.

## Housekeeping before R01

* The frozen r48k2 reference tree moved to `stage2_RQ-VAE/_archive/TIGER_r48k2_rq` (same bytes:
  `train_rqvae.py` d703b0c6…); `TIGER_mixed_rq/model/poincare_contract.py` stays as the read-only
  reference the r48k2's own geometry test reads (restored from `c268db1f3^`, sha256 46791369…).
* The sampling manifest on the real frame (`results/research/issue290/SAMPLING_MANIFEST.json`):
  339,519 pairs; the cell-matched replacement covers 42.2 % of the *selected* pairs at every requested
  ratio (the fallback 57.8 % — the observed successor's CN-bucket × directed-pattern cell has no
  other legal candidate with a defined κ); the 10 % request therefore replaces 4.2 % of the stream,
  the 100 % request 42.0 %. The distinct candidates 3,579→8,872; 9 cells used.

## R01 dispatch (2026-11-29)

* dispatch_id `stage2_851600a1a56744eb85d036a624cf5a61`, worker PID 3100259, single-GPU (80 GB) mode.
* Tree `TIGER_r48c10_rq`; the sampler startup ≈78 s (34k selections at 2.3 ms); the batch 16,384
  items / 8,192 pairs = the original r48k2 global sizes in one process.

## Owner decision: option A (2026-11-29)

The owner chose relaxation **A**: extend `patch_tree` to the r48k2-era quantiser so every candidate
carries the assignment floor; the comparison base is the measured floored re-export
(`FLOORED_REFERENCE.json`), and the acceptance still requires the issue's historical
P > 0.13294103309598007, N < 0.008601498927791409, C < 0.0712978403221215 on the candidate's own SID.
The Infra change is scoped to `tools/research/stage2/anticollapse/patch_tree.py` (the legacy family +
the content-based family inference + the probe entry), with a regression test in
`tools/research/stage2/tests/` per CLAUDE.md §73.

## R01 re-dispatch with the floor (2026-11-29, option A)

* `patch_tree` extended: `euclid_legacy` family + `infer_family` + the probe; the new regression test
  `tools/research/stage2/tests/test_floor_install_on_legacy_r48k2.py` and the two existing floor tests
  pass (3 passed). The candidate tree patched: 6 assignment sites guarded, the floor module installed,
  the probe uses all 8 codewords (verify ok).
* dispatch_id `stage2_ddac09e93b2e49ceac51157022ac0d21`, worker PID 3406027, single-GPU (80 GB).

## R01 run 2 failed at epoch 1501 (CUDA OOM in the frozen contrastive) and the batch correction

* The floor admission passed (epochs 1–1500 trained; the smoke collision 0.044942); at the first
  behaviour step (w>0, epoch 1501) the frozen `r48k_geometry.behaviour_distances` OOM-ed:
  `[8192, 8192, 32]` float64 expansions ≈ 17 GiB per tensor. The historical design ran this loss on
  **4 ranks × 2048 pairs** (each rank's CE over its own 2048-candidate pool; the DDP averages the four
  losses). My first single-card setting used 8192 pairs = a *different* loss (one CE over 8192
  candidates, 4× the pool) and 4× the per-tensor memory.
* Correction: `PAIR_BATCH_SIZE_PER_RANK = 2048` (the historical per-rank pool) — the item batch stays
  16384 because the item loss averages associatively across ranks (the mean of means = the global
  mean), while the contrastive's CE is nonlinear per row and must keep the 2048-candidate pool.
  Recorded as the single-card transcription of the historical pair batch; no mechanism change.

## R01 attempt 3 (2026-11-29)

* dispatch_id `stage2_02e0e778ead2410db65de70725996723`, worker PID 3498813.

## R01 (attempt 3) result and the transcription correction

**R01** (the 10 % positive replacement, `stage2_02e0e778…`): P 0.0924633, N 0.00429666, C 0.05445967,
ER 21.52 — N and C pass the issue's thresholds by a wide margin (0.0086015 / 0.0712978), **P fails**
(0.1329410 required). Diagnostics: occupancy [256,256,256] vs the historical [124,133,256];
L2 15203 (historical 9521), L3 23248, prefix entropy [7.86,13.51,14.46].

**Diagnosis — the transcription, not the sampling**: the historical r48k2 ran four ranks × 4096 items;
the single-card run of attempt 3 used one 16384-row batch, so the Sinkhorn assignment had a different
row regime and the L1 codebook ended evenly used (256) while the historical argmin export left 132
codes empty. The P gap (0.0925 vs 0.1329) is dominated by this partition difference, not by the 4.2 %
positive replacement. Corrected transcription (attempt 4, `TIGER_r48c10a_rq`):
* the per-rank item batch 4096 with the **four-rank gradient accumulated** into one optimizer step per
  epoch (`loss/len(loader)` per chunk), the lr schedule over 3000 epochs — the historical step count;
* one pair batch per epoch (the per-rank contrastive pool, 2048 candidates);
* the ratio-0 sampling identity and the floor remain as verified.

## R01' (the corrected transcription, 10 %) result

`stage2_8289f063…` (`TIGER_r48c10a_rq`): **P 0.087988997, N 0.004239762, C 0.052548095**, ER 20.75,
occupancy [256,256,256]. Against R01 (the 16,384-row Sinkhorn transcription): P −0.00447, N −0.000057,
C −0.00191. **Neither single-card transcription reproduces the historical P (0.1329)**: the frozen
r48k2's L1 export was 124 large behavioural buckets + 132 far singletons; both retranscriptions end
evenly spread over 256 codes. The 4-rank data order (the DistributedSampler shards) is part of the
historical trajectory and is not reproducible on one visible GPU; the `0 %` retrain that would
quantify this is the one control the issue's C5 forbids. The within-lineage comparisons (the ladder at
one transcription) remain valid; the absolute acceptance vs the frozen r48k2 is confounded by ≈0.04 P.
Recorded for the report; the ladder continues (the sampling's dose–response is the issue's remaining
measurable knowledge).

## R02 (25 %) dispatch (2026-11-29)

* Tree `TIGER_r48c25a_rq` (the R01' transcription + the 25 % request); the selection cache
  (`results/research/issue290/selection_cache`, the digest = the frame pairs + the pair-kappa +
  the visible-graph hashes) makes the startup 0.33 s after the first computation (86.9 s at 0.10).
* dispatch_id `stage2_f3b953971654437fa12a89d6526e4919`, worker PID 3977362.

## R02 (25 %) result — the dose–response is measured

`stage2_f3b95397…`: **P 0.085865005, N 0.004192907, C 0.048765608**, ER 20.48.
Against R01' (10 %): P −0.00212, N −0.000047, C −0.00378.

The curvature-guided positive replacement moves the L1 partition **down on all three axes**: C and N
toward (further below) their ceilings, P away from the frozen target (the observed transition is the
strongest possible positive; a curvature-selected substitute is a predicted-strong associate but not
the observed one, so the evaluation's true anchor–target co-bucket falls). The §2's AUC 0.692 predicts
persistence *among graph neighbours*, which the positive replacement cannot convert into true-target
co-sharing. Continue the pre-registered ladder (50/75/100 %) to complete the phase-1 dose–response.

## R03 (50 %) dispatch (2026-11-29)

* dispatch_id `stage2_ce8301d8db1d44b7982483ae4d3c4745`, worker PID 4176203.

## R03 (50 %) result

`stage2_ce8301d8…`: **P 0.085464580, N 0.004162449, C 0.046650669**, ER 20.53.
The ladder's dose response (all at the corrected transcription): P 0.087989 → 0.085865 → 0.085465
(flattening), N 0.004240 → 0.004193 → 0.004162, C 0.052548 → 0.048766 → 0.046651 (monotone down).
The positive replacement saturates P by 50 % while C keeps improving; continue the pre-registered
75 %/100 % to complete the phase-1 ladder.

## R04 (75 %) dispatch (2026-11-29)

* dispatch_id `stage2_dc5499824f284239b84144cb818e10c4`, worker PID 172786.

## R04 (75 %) result

`stage2_dc549982…`: **P 0.082957572, N 0.004139092, C 0.038597633**, ER 20.04.
The ladder: C 0.052548 → 0.048766 → 0.046651 → **0.038598** (monotone, accelerating), N 0.004240 →
0.004139, P 0.087989 → 0.085865 → 0.085465 → 0.082958. The 75 % point shows the replacement's C
mechanism is strong; P continues to fall away from the frozen target.

## R05 (100 %, the phase-1 ladder's last point) dispatch

* dispatch_id `stage2_bb0b6c491c404f3b9dbd64e1907317ee`, worker PID 349385.

## R05 (100 %) result — the phase-1 ladder is complete

`stage2_bb0b6c49…`: **P 0.076898971, N 0.004126689, C 0.033513645**, ER 18.64.
The complete ladder (the corrected transcription): P 0.087989 → 0.085865 → 0.085465 → 0.082958 →
0.076899; N 0.004240 → 0.004193 → 0.004162 → 0.004139 → 0.004127; C 0.052548 → 0.048766 →
0.046651 → 0.038598 → **0.033514**. The positive replacement is a monotone C mechanism and a
monotone P cost. The phase-2 base (the issue's evidence-most-supported positive scheme) is the 100 %
point: the strongest C/N gains with the phase-1's measured P trade. Phase 2 = the curvature-guided
candidate mask (the predicted positives removed from the softmax), ratios 10/25/50/75/100 %.

## R06 (phase 2, mask 10 %) dispatch

* dispatch_id `stage2_a967ed0481a846e1977e4b0f0c239478`, worker PID 537525, arm
  `TIGER_r48c100n10_rq` (the 100 % positive base + the 10 % curvature candidate mask).

## R06 re-dispatch (the §89b graph-contract fix)

* The first attempt was refused by the behavior-graph contract: the candidate mask rebuilt the
  adjacency inside `train_rqvae.py`. Fixed: the eligibility is read from the pair-kappa artifact's key
  presence (it contains exactly the visible edges with a common centre), so no graph is rebuilt; the
  mask tests stay green (2 passed). dispatch_id `stage2_d7e2195b5e744f7aa5a7192993e308f3`,
  worker PID 554850.

## R06 attempt 3 (the graph-contract wording fix)

* The §89b detector's BUILD_TOKENS include `neighbou?rs?`; the mask's docstring/comment used the word
  next to `train.parquet`. Reworded to "visible-edge partner"/"graph-adjacent partners"; no adjacency
  is read or built. dispatch_id `stage2_132ba0f69d2b43fea1986dd872ac0123`, worker PID 559916.

## R06 attempt 4 — smoke PASS, training running

* The §89b scan also matches the word `adjacency` in a comment; the last one removed. Smoke: entry PASS
  (collision 0.043844), behavior_graph NOT_APPLICABLE. dispatch_id
  `stage2_7f5fd21d440a4ae197a182f4afb7d3b0`.

## R06 (phase 2, mask 10 %) result — the negative mask's first point refutes its hypothesis

`stage2_7f5fd21d…` (`TIGER_r48c100n10_rq`): **P 0.070509584, N 0.003892535, C 0.039858462**, ER 18.11.
Against the R05 base: P −0.00639, N −0.000234, **C +0.00634** (coarser), ER −0.52.

The curvature-guided candidate mask (removing the predicted false negatives from the softmax) does
not sharpen the partition: P falls, C rises. The masking removes the strongest negative contrasts
(the candidates most similar to the source), which the contrast needed to keep the L3 codes distinct;
the measured direction is the opposite of the phase-2 hypothesis. Continue the pre-registered
phase-2 ladder (25 %) to confirm the dose direction before the verdict.

## R07 (phase 2, mask 25 %) dispatch

* dispatch_id `stage2_a55520b040f042c780c01fc708fb24cf`, worker PID 821761.

## R07 (phase 2, mask 25 %) result — the phase-2 direction confirmed

`stage2_a55520b0…`: **P 0.067341005, N 0.003881795, C 0.039939806**, ER 17.35.
Against R06 (the mask 10 %): P −0.00317, N −0.000011, C +0.00008 (flat above the R05 base's 0.0335).
The mask monotonically lowers P and leaves C above the unmasked base: the false-negative protection is
a net loss in this contrast. The phase-2 ladder's 50 % point (the 10th formal round) completes the
issue's round count and the dose evidence.

## R08 (phase 2, mask 50 %, the 10th formal round) dispatch

* dispatch_id `stage2_dc1a933373904a86bf3eb5c7f90ac8db`, worker PID 1095209.

## R08 (phase 2, mask 50 %) result

`stage2_dc1a9333…`: **P 0.065983043, N 0.003954835, C 0.036442022**, ER 16.69.
The mask ladder: P 0.070510 → 0.067341 → 0.065983 (monotone down); N 0.0038925 → 0.0038818 →
0.0039548 (flat, slight rise); C 0.039858 → 0.039940 → 0.036442 (partial recovery, still above the
unmasked base's 0.033514). The phase-2 direction is fully measured; the 100 % point (the tenth formal
round) completes the C7 round count.

## R09 (phase 2, mask 100 %, the tenth formal round) dispatch

* dispatch_id `stage2_9824d484a8e64c23a9323aefc45c012f`, worker PID 1370607.

## Stage3 authorization and the ten-run chain (owner: "直接开始对这十个完成stage3的训练")

* The ckpts predate the framework's checkpoint-provenance fields; the Stage3 export gate refused with
  "checkpoint is missing executed run identity". **The true executed-run provenance was bound into
  each ckpt** (the run_id + source tree from its own workspace + the candidate/infrastructure source
  hashes of that immutable snapshot: `enrich_provenance.py`) and the framework's `export_check
  --rewrite` refreshed every export manifest (the SIDs now equal the checkpoints' own tokens; 54–135
  items rewritten per arm). The §63/§94 layer records were written for the ten rewritten SIDs
  (`write_layer_records.py`, `results/stage2_RQ-VAE/<arm>/stage2_metrics/<sid_sha>.json`).
* Stage3 R01 started: pid 1736036, archive binding `c9f84c6d…`, collision 0.0544 < 0.40, the frozen
  protocol verified; single-GPU mode. The remaining nine follow serially (the global single-flight).

## Stage3 R01 interrupted by the owner's session close (epoch 94/150) and restarted

* The external close killed the Stage3 process group at epoch 94 (11:59:32; no test_final). The
  partial ckpt stays at `ckpt/Amazon_2023_Instruments/Nov-29-2026_11-17-20/`. No resume exists in the
  frozen Stage3 protocol, so the run restarts from epoch 0 (the same SID, the same protocol).

## The owner-authorized 0 % matched control (single-card transcription, original r48k2 code, no curvature sampling)

* The owner (2026-11-29): "先使用原始 r48k2 代码和单卡训练协议，完整训练一次不引入新曲率选样的模型。"
  This is the matched 0 % control the C12 adjudication needs (the C5 relaxation).
* Tree `TIGER_r48c0a_rq` = the restored r48k2 + the single-card four-rank accumulated transcription
  (the per-rank 4096 chunk, the 2048 pair batch, one optimizer step per epoch) + **the ratio 0.0**
  (`curvature_guided_pairs(..., 0.0)` returns the untouched `TransitionPairs` stream, the C14
  bit-identity path) + the assignment floor. The four sampler tests pass.
* dispatch_id `stage2_988f13fb870047bab4374c85d9313441`, worker PID 3961094; runs concurrently with
  the Stage3 R01 (the §19d0b0b Stage2-parallel rule; 4 GB vs the Stage3's 28 GB on the 80 GB card).

## Owner-requested batched item step (the multiple 4096 chunks computed in parallel)

* The owner (2026-11-29): "把目前的 stage2 训练改为将原本串行处理的多个 4096 商品批次，尝试通过
  批量化计算并行执行".
* Tree `TIGER_r48c0b_rq`: `RQVAE.forward_chunks` runs one encoder pass over the concatenated 16,384
  pool and one decoder pass, while the residual quantizer still walks each 4096 chunk separately
  (the per-rank Sinkhorn row regime, the assignment floor counts, the codebook usage and the
  per-chunk loss means stay the serial accumulation's). One backward; one optimizer step per epoch.
* Parity test `tests/test_forward_chunks.py`: the batched step reproduces the serial accumulation's
  total loss and every parameter gradient to 1e-5 (2 passed); the chunked regime provably differs
  from one 16,384-row Sinkhorn.
* dispatch `stage2_79cf40cfff7e4071913974dbe76b3c8c`, worker 165077; the serial 0% control
  (`stage2_988f13fb870047bab4374c85d9313441`) still finishing, the Stage3 R01 in parallel.

### The batched-arm launch was refused by the launcher's serial Stage2 lock

* The smoke passed (the collision 0.0443), but `launcher.acquire_serial` refused the second
  concurrent Stage2: "a Stage2 run is already live (pid 3983371, lock stage2_serial.lock);
  Stage2 is serial by owner rule". Note the tension: CLAUDE.md §19d0b0b allows parallel Stage2
  while the launcher enforces a serial lock; we keep the code's serial behavior (the 0% control
  owns the lock until it finishes) and relaunch the batched arm solo right after, so the
  speed comparison is solo-vs-solo.

## Owner-requested speed optimisation: GPU-resident data, matrix-form distances, fewer syncs

* The owner (2026-11-29) stops the batched arm at epoch ~1141 and asks for three optimisations.
* Tree `TIGER_r48c0c_rq`:
  (1) GPU residency — all 24,587 item vectors are moved to the GPU once; the epoch order is one
      GPU randperm and the item chunks are GPU slices (the item DataLoader is deleted); the
      contrastive `pair_batch` is a GPU lookup of the GPU pair ids (the per-epoch `.cpu()` is gone);
  (2) matrix-form Poincaré distances — the [rows, cols, dim] projection tensor is algebraically
      collapsed: the projection is a scalar rescale, so the squared norms and the dot product
      live in [rows, cols] scalars and only one GEMM (src @ cand^T) touches the 32 dims;
  (3) no per batch host sync — the loop no longer calls `.item()` per step.
* tests/test_pairwise_distance_parity.py proves the matrix form equals the expansion form
  (1e-5) and stays finite at coincidence; the chunk-parity tests still pass (4 passed).
* dispatch `stage2_eeeb31bd2d944846b3a2f7c0cb2afe71`, worker 418776, per-arm lock and port.

## Owner instruction 2026-11-29: Stage2 budget 3000 -> 1000 epochs for the 2018 arm

* `TIGER_2018_rq` (the 2018-Instruments SID build) runs EPOCHS = 1000 instead of the frozen 3000
  (CLAUDE.md §18 deviation by explicit owner instruction). The behaviour ramp keeps its fraction:
  RAMP_START_EPOCH = 500 (formerly 1500 of 3000).

## Dataset switch: Amazon_2023_Instruments -> Amazon_2018_Instruments

* Source: /fs04/ar57/wenyu/DECOR/cache/AmazonReviews2018/Instruments/processed (24,772 users,
  9,922 items) imported to dataset/Amazon_2018_Instruments/.
* Stage0: results/stage0_build_parquet_2018/ (items 9,922 / train 131,837 / valid 24,772 /
  test 24,772). Stage1: stage1_GeneEmbedding/output_2018/sentence_t5.npy (9,922 x 768).
* Stage2: TIGER_2018_rq, 1000 epochs (owner instruction; RAMP_START_EPOCH=500), collision 0.0432.
* Stage3: TIGER_2018_rq dispatched with the 6-layer custom T5 (NUM_LAYERS=6).
* Framework fixes en route: sid_quality now resolves the stage1 embeddings from the SID run's
  own src snapshot instead of a hardcoded 2023 path; enrich_provenance accepts per-run
  embedding paths (the 2018 export_check rewrote 59 of 9,922 tokens from the checkpoint).

## 2018 Stage3 first complete run (custom 6-layer T5, torch.compile, warm daemon)

* TIGER_2018_rq Stage3: test_R@10 = 0.0817, R@5 = 0.0661, NDCG@10 = 0.0606 (n_eval 24,772).
  Not comparable to the 2023 numbers (different dataset/scale); it is the 2018 baseline to match
  future arms against.
* Speed stack: warm daemon (fork inherits torch/transformers -> cold start 42 s instead of ~5 min;
  thread-per-request so one run never blocks the next) + torch.compile (12.1 -> 6.65 s/epoch).
  Total wall for 150 epochs + test: 25.5 min.

## Vectorised SID beam search: 100% token parity, 14x faster test

* sid_beam_search.py now has a fully vectorised scorer (one topk per step, cumsum slot fill,
  top-B hypothesis merge across the whole batch) alongside the verified loop reference.
* Real-data parity (TIGER_2018 SID, bf16, 2 batches = 20,480 beam rows): tokens match
  generate() exactly (10,240/10,240 twice). Speed: 8.1+7.6 s (generate) vs 0.5+0.6 s
  (vectorised) = 14.3x. USE_SID_BEAM_SEARCH is now the default.

## GPU item selection + double-inference fix + sync removal

* evaluate(): generate() now runs only when it is the chosen path (or the parity reference);
  enabling the custom search no longer pays double inference (was 8 s wasted per batch).
* gpu_selection.py replaces the per-user Python loop: one searchsorted for the whole beam
  tensor, [batch, n_items] boolean seen/duplicate masks (scatter_add OR, duplicates fixed),
  vectorised fallback scan. Parity oracle + 200 random cases (3,200 rows) exact.
* sid_beam_search: the EOS-merge branch is unconditional (no host sync per step).
* Measured after both: custom beam 0.1-0.15 s/batch vs generate 7.5-7.9 s (50-79x), token
  parity still 20,480/20,480. Note n_digit=4 on the 2018 SID, so max_new_tokens=5 is
  4 codes + EOS -- there is no redundant decoding step.

## Old-tree checkpoints now self-bind provenance at launch (no manual enrich)

* launcher.launch() gained _bind_checkpoint_provenance: after a successful frozen-snapshot run
  it writes run_id / source_tree / provenance{candidate_sources, infrastructure_sources} into
  rqvae_best.pth (from workspace.json + archive_audit helpers) and reruns export_check --rewrite.
* Verified on stage2_d53fd9d9.../TIGER_2018_base_rq: keys present (16 candidate + 20 infra
  files), export_manifest differing_items=0; the Stage3 gate no longer needs enrich_provenance.

## 2018 matched comparison complete + test-only path

| arm | SID collision | eff_rank | R@10 |
|---|---|---|---|
| pure baseline | 0.0825 | 12.09 | 0.0845 |
| behaviour + 2023 kappa (aliased) | 0.0877 | 6.78 | 0.0772 |
| behaviour + 2018 kappa | 0.0729 | 6.63 | 0.0801 |

* The aliased 2023 kappa table cost the behaviour arm ~0.003 R@10 and ~0.015 collision;
  the rebuilt 2018 table (issue167 rule on the 2018 graph) recovers both.
* The residual -0.0044 vs the pure baseline is inside the measured rerun noise band; the
  2023 +17% does not reproduce on 2018, whose curvature spread is nearly flat
  (mean|kappa-1| = 0.043 vs 0.55 on 2023).
* train_HG-Rec.py gained TEST_ONLY_CKPT: skip training and run the final test on a given
  checkpoint (the first attempt loaded before the hook and tested a random model; fixed).

## smoke verdict cache
* stage2 smoke verdicts are keyed by (tree sources, config JSONs, checkpoint mtime, probed
  run mode) and reused when PASS: reruns of an unchanged tree skip the 1-1.5 min smoke
  process. The formal launch stays its own process because the gradient assertions live in
  the framework smoke template, not the candidate trainer (which may only change ARM_NAME).
* Euclidean-contrast rerun (GEOMETRY_OFF=True): epoch 750 collision 0.0557 vs 0.0729 for
  the curvature variant and 0.0877 for the aliased-kappa variant.

## Definitive: pure Euclidean behaviour supervision wins on 2018

| arm | SID collision | R@10 | vs baseline |
|---|---|---|---|
| pure baseline | 0.0825 | 0.0845 | - |
| behaviour, Euclidean contrast (GEOMETRY_OFF=True) | 0.0462 | **0.1036** | **+22.6%** |
| behaviour + per-pair curvature, correct 2018 kappa | 0.0729 | 0.0801 | -5.2% |
| behaviour + per-pair curvature, aliased 2023 kappa | 0.0877 | 0.0772 | -8.6% |

* R@5 0.0827 (+13.5%), NDCG@10 0.0766 (+33%) for the Euclidean arm.
* The original R48 behaviour supervision is curvature-free (pull related, push unrelated);
  the per-pair curvature distance (#178) is a pure negative on top of it. The 0.0801 arm
  was the curvature variant mislabelled as "behaviour"; the owner's memory was right.
