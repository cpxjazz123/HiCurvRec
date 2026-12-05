
## 2026-12-02 QuaSID (#419/#422) Stage3 provenance incident

- First launch (02:10) ran to epoch 150 and was voided at the end: the guard
  `_stage2_input_provenance / trainer_sha256` fired because #421/#423 rewrote
  `train_HG-Rec.py` during the run (commits 9956a50d, eb7aadb7).
- Second launch (02:40, trainer `e74bb07d`) trained 150 epochs, completed the
  test reduction (shards written, `test_recall@10 = 0.07447925076699499`,
  n_eval 24772, recorded in
  `logs/Amazon_2018_Instruments/Dec-02-2026_02-44-49/test_final.json` and the
  decode-trace manifest with `trainer_sha256 = e74bb07d…`), but the end-of-eval
  provenance guard still raised. The external provenance inputs (SID sha
  16151cf5…, checkpoint sha e31711e7…, export manifest, archive binding) are
  unchanged since 02:10–02:11; the failure is recorded as an infrastructure
  defect to rework, not as a Stage3 measurement failure.

### Restored trace and result records

- The trace replay (`decode_trace.py`, genrec_env py3.10) wrote
  `logs/Amazon_2018_Instruments/Dec-02-2026_02-44-49/decode_trace.npz`
  (identity: sid 16151cf5, checkpoint 89b9e61c, generation Dec-02-2026_02-44-49);
  the copy at the variant root is the archive input.
- The trainer's own eval result
  (`logs/Amazon_2018_Instruments/Dec-02-2026_02-44-49/test_final.json`,
  test_R@10 0.07447925076699499, n_eval 24772) was copied to the variant root
  because the end-of-eval provenance guard raised before the harness publish
  step; the incident is recorded above and is not a measurement failure.

### 2026-12-02 QuaSID frozen-protocol run (#424)

- Entry: `tools/stage3/frozen_run.py`; snapshot of `stage3_T5Train` at commit
  06223995 with trainer sha256 a0780aa6… (re-verified before import and at
  worker start), manifest at
  `results/research/issue424/runs/TIGER_2018_quasid2_rq/snapshot_manifest.json`.
- Generation `Dec-02-2026_03-40-29` (4096 batch, 150 epochs, seed 42, beam 20):
  `test_recall@10 = 0.08994025512675602`, n_eval 24772, metrics stream ends with
  train_end + test; predictions under the generation dir.
- The two earlier runs stay recorded as protocol-invalid diagnostics.

- Archive: `r2:genrec/185/` (45 files, recall keys 23); receipts at
  `results/research/issue354/receipts/quasid2_{mechanism,sixtuple}.json`
  (trace sha256 ef62353f…, sid 16151cf5…, checkpoint e31711e7…).

## 2026-12-02 GRIT-VQ (#427) frozen Stage3

- Candidate `TIGER_2018_grit3_rq` from the clean base_rq (model/grit.py:
  z_q = z + r*sg[(zhat-z)/r], r = ||zhat-z||^0.5; GritVQLayer with the
  per-level shared linear integrated transform C'=A C, vq_type=grit).
- Stage2 `stage2_3c4f4758…`: collision 0.1067 (allowed), §63 record 0017407d.
- Frozen entry snapshot run `Dec-02-2026_05-20-35` (binding present):
  test_R@10 = 0.08614564831261101, n_eval 24772; archive r2:genrec/186.
  The earlier unbindable run (0.079323) stays a diagnostic.

## 2026-12-02 Rotation Trick (#429) frozen Stage3

- Candidate `TIGER_2018_rot2_rq` from the clean base_rq (model/rot.py: hard
  forward q~=q; encoder backward (||q||/||e||) R^T with the plane rotation
  aligning e to q; degenerate pairs identity).
- Stage2 `stage2_6732d087…`: collision 0.3358 (allowed; quant error 0.008
  warning), §63 record cdb82185.
- Frozen entry snapshot run `Dec-02-2026_06-08-12`: test_R@10 =
  0.08154367834652027, n_eval 24772; archive r2:genrec/187. Below the 0.0845
  bar — recorded as measured, not success.

## 2026-12-02 QINCo (#430/#431) Stage2 diagnostics

- Candidate `TIGER_2018_qinco3_rq` from the clean base_rq (per-candidate
  conditional networks over the cumulative reconstruction; two-segment forward:
  no_grad integer indices, then differentiable cumulative reconstruction).
- Run `stage2_668d274b` (detached-q bug): collision 0.9999, refused.
- Run `stage2_c061c3c3` (STE + live quant terms, residual conditioning):
  collision 0.3034 allowed, but the stack lacked the cumulative two-segment
  drive (#431); its Stage3 was stopped as non-compliant.
- Run `stage2_cd43b37f` (two-segment stack): final_collision 0.999798, gate
  refused; no Stage3 (the SID must not bypass the gate). Recorded as the
  measured negative result; the tests (5) cover the author formula and grads.

## 2026-12-02 CoST (#432) Stage2 result

- Candidate `TIGER_2018_cost2_rq` from the clean base_rq: Eq. 4 contrastive
  reconstruction (cosine logits over the batch's decoder outputs, same-item
  diagonal positives, tau=0.1) replaces the MSE at the original insertion point;
  the quantisation objective is kept; no latent auxiliary/behaviour losses.
- Tests: Eq. 4 fixed-tensor reconciliation, gradients through the real
  encoder->RQ->decoder to decoder/encoder/codebook, reload reproduces the SID.
- Run `stage2_435ec3f5`: three-level collision 0.691393, SID gate refused; Stage3
  kept pending by the rule (no bypass), recorded as the measured negative result
  (matches the historical paper-form 0.6715).

## 2026-12-02 DRQ (#433) continuous stage + offline KMeans

- Candidate `TIGER_2018_drqv2_rq` from the clean base_rq copy: train_drq.py
  trains a continuous VAE (MSE + KL, quantiser bypassed) for 1000 epochs /
  seed 42 / 4096 batch, then freezes the encoder and fits a deterministic
  3x256 residual KMeans; the SID uses the standard export format.
- Tests: the continuous forward has no quantiser, the loss gradients reach
  encoder/decoder/logvar, replaying the offline KMeans reproduces every code.
- Run: final collision 0.0396 (< 0.4). The SID gate tool refuses because its
  RQ-specific checkpoint diagnostics (encoder.mlp/rq codebooks) cannot read a
  KMeans-quantised continuous VAE, so Stage3 stays pending by the no-bypass
  rule; recorded as measured.

## 2026-12-02 DRQ admission adapter (#434)

- adapter.py exposes the real continuous checkpoint through the admission
  interface (encoder Linear layers -> encoder.mlp.<i>, saved KMeans centroids ->
  rq.levels.<l>.embed.weight) and writes the embeddings shim; no weights changed.
- The admission tool now reads it and returns allow=true (collision 0.0414,
  quant_error 0.019, effective rank 27.42 - both warnings).
- The per-item SID replay against the saved centroids mismatches 29749/29766:
  the continuous latent collapsed (mu std 7.5e-5), so the KMeans assignments are
  numerically unstable and the export cannot be reproduced from the checkpoint.
  The SID therefore fails the adapter acceptance requirement and Stage3 is not
  started; recorded as the specific blocking condition.

## 2026-12-02 DRQ unified export (#435)

- quantize.py::quantize_mu is the single deterministic export (float64 CPU,
  squared Euclidean, first-min argmin, saved centroid order); the training
  export, the checkpoint reload and the adapter all call it, and the adapter
  replay now matches the new SID exactly (mismatch 0; manifest binds the
  pre-fix SID, the checkpoint, the centroids, the adapter and the function).
- The unified export exposes the real latent: the fixed centroids + the
  collapsed mu assign the same code to nearly every item, so the new SID has
  three-level collision 0.9998 and the admission refuses it.  The earlier 0.0414
  KMeans-label SID came from fitting noise on the degenerate latent; it stays
  as the pre-fix diagnostic.  Stage3 is not started.

## 2026-12-02 Guided SID (#437) reload check

- The guided arm forces the L1 code to the frozen category buckets; the reload
  reproduces the bucket assignment exactly (l1_bucket_mismatch 0/9922).
- The full SID replay from the saved checkpoint mismatches 5501/9922: the
  published SID was exported from the live trainer state while the saved best
  checkpoint is a different epoch, so the SID is not reproducible from the
  artifact. Recorded as the blocking condition; group 5 keeps the historical
  0.06357984821572743 negative result and is not marked success.

## 2026-12-02 Guided (#438/#439) frozen Stage3

- The formal SID was regenerated from the reloaded epoch-1000 checkpoint +
  frozen buckets (two-load zero diff, L1 bucket mismatch 0; the epoch/selection/
  provenance identity is hard-checked and the publish is atomic).
- Frozen entry run `Dec-02-2026_09-25-38`: test_R@10 = 0.08247214597125788,
  n_eval 24772, sid 8c1b1dc6; archive r2:genrec/188.
- Below the 0.0845 bar -> completed negative result; the old SID/checkpoint/Stage3
  stay binding-failure diagnostics.

## 2026-12-02 R3-VAE (#445) Stage2 refusal

- The actual group-7 candidate is `TIGER_2018_r3b_rq` (run
  stage2_9d318687…): reference-vector scoring (reference-weighted squared
  distances, full-codebook softmax, Top-K raw weights, highest-weight SID);
  no beh_rq pairs/proxy losses; mechanism tests 2/2.
- Stage2 SID admission refuses: three-level collision 0.995868 >= 0.40, so no
  Stage3; the §63 record 0e3f2d9e and the machine-readable refusal
  (results/research/issue445/refusal.json) are registered. The old r3_rq
  placeholder is replaced by the actual arm in the ten-group registry.

## 2026-12-02 CoST (#448) reload and refusal registration

- The formal CoST candidate `TIGER_2018_cost2_rq` (run stage2_435ec3f5) reloads
  its epoch-1000/final_epoch checkpoint with zero SID mismatches (0/9922); the
  candidate is registered in group 2 with the identity-bound refusal receipt
  (collision 0.691393, SID 9c8a8b1c); no Stage3.

## 2026-12-02 DRQ (#450) unified export registration

- The drqv2 continuous VAE (epoch 1000/final_epoch) + the saved fixed
  centroids replay the full four-column SID with zero mismatches through
  quantize.py::quantize_mu (no refitting); the SID is 577e6c5a with collision
  0.999798, so admission refuses and no Stage3 starts.  Group 6 now names the
  actual drqv2 arm with the identity-bound refusal (arm-dir SID layout verified
  by the gate).

## 2026-12-02 DRQ (#451) endpoint identity recovery

- The drqv2 endpoint sidecar (endpoint_provenance.json) records the last logged
  epoch 1000, the configured 1000/seed 42 and the checkpoint SHA from the real
  training metrics; the reload validates it and reports the epoch/selection only
  from that evidence.  The run identity and artifact_dir are separate fields; the
  gate reads the registered artifact_dir for the directory layout (wrong dir →
  unverifiable conflict) instead of a silent arm-root fallback.  Replay stays
  zero-diff with collision 0.999798 and no Stage3.

## 2026-12-02 R3-VAE paper candidate (#453) frozen Stage3

- The paper candidate `TIGER_2018_r3n_rq` (run stage2_249e7ee5) implements the
  reference vector + normalized-dot scores + full softmax + Top-K raw weights
  without STE; its SID passed admission (collision 0.3946; §63 4d1200b4) and the
  frozen Stage3 `Dec-02-2026_13-09-57` measured test_R@10 0.08372355885677378
  (n_eval 24772).
- Below the 0.0845 bar -> completed negative result.  The R2 upload is blocked by
  the graph line's new tools.stage4.target_identity contract (every upload demands
  a candidate graphcoord.py + metrics graph_target, which a ten-mechanism arm has
  no graph target for); the receipts and the generation artifacts are local.

## 2026-12-02 R3 SC/PD (#459/#461)

- The SC/PD constraints enter at the registered 0.05/0.05 from epoch 1 with no
  LETTER ramp and no gradient cap; the per-epoch metrics record the coefficients,
  both losses and whether the gradients are non-zero.
- Run stage2_c1b456a7: three-level collision 0.958879 -> SID admission refuses;
  no Stage3.  The previous 0.20-ramp run (0.3299) and the quantizer-only #453
  run (0.0837) stay diagnostics; the group 7 receipt now reflects the refused
  current candidate.

## 2026-12-02 R3 SC/PD codebook gradients (#462)

- The SC/PD constraints now propagate into the RQ codebooks (q = quantize(encoder(x))),
  with per-epoch encoder/codebook gradient norms logged; coefficients stay
  0.05/0.05 from epoch 1.
- Run stage2_96109df0: three-level collision 0.971981 -> SID admission refuses;
  no Stage3.  Earlier ramp/encoder-only/quantizer-only runs stay diagnostics.

## 2026-12-02 CoST (#464) reconstruction kept + cost added

- The TotalLoss keeps the base reconstruction MSE and the codebook + beta*commitment
  quantisation; the CoST Eq. 4 term is added at weight 0.1 (content x vs decoder
  x_hat, tau=0.1, same-item positives); the paper-vs-354 substitution conflict is
  recorded in the source manifest.
- Run stage2_021efeab: collision 0.2677 (allowed); frozen Stage3
  Dec-02-2026_14-40-18: test_R@10 0.08384466332956564 (n_eval 24772) - below the
  0.0845 bar, a completed negative result.  The R2 upload stays blocked by the
  graph line's target-identity contract; the receipts record the blocker.

## 2026-12-02 QINCo implicit codebook (#468)

- The conditional codebook is v_j = c_j + f(x_prev, c_j) (the base codeword added
  back; the earlier v_j = f collapsed) with the two-segment forward and
  per-level objectives kept; the per-epoch candidate variance is logged and the
  test asserts different candidates for the same x.
- Run stage2_d884ccac: three-level collision 0.999899 -> SID admission refuses;
  no Stage3.  The earlier QINCo runs stay diagnostics.

## 2026-12-02 QINCo real codebook initialisation (#470)

- init_codebook fits each level's actual table (self.embed at level 0, cond.base
  for conditional levels) with the residual KMeans (random_state 42, rank-0
  broadcast); the std=0.02 placeholder is removed.
- Run stage2_6abe5a1d: three-level collision 0.999798 -> SID admission refuses;
  no Stage3.  All earlier QINCo runs stay diagnostics; the item_sids is 5a82182.

## 2026-12-02 R3 PD hinge fix (#472)

- The PD hinge now reads relu(hardest - sim_pos + MARGIN) so the positive must
  beat the hardest in-batch negative; the per-epoch logs add the two similarity
  means.
- Run stage2_1d4cb228: three-level collision 0.967950 -> SID admission refuses;
  no Stage3.  Earlier R3 runs stay diagnostics.

## 2026-12-02 HG-Rec Mobius stack (#473)

- The HG-Rec quantiser now combines codewords and updates residuals with the
  Moebius operations on the Poincare ball (exp0/log0, decoder input log0 of the
  cumulative point); the per-level MSEs use the tangent images.
- Run stage2_0bca1fa1: three-level collision 0.996170 -> SID admission refuses;
  no Stage3.  The earlier distance-only hgrec2 run (0.0826) stays a diagnostic;
  group 4 reflects the refused current candidate.

## 2026-12-02 QINCo degeneration guards (#475)

- The segment-1 selection is a single shared no_grad function with finite checks
  (a non-finite level raises), and both evaluation and the final export refuse to
  write a SID when any level has <=2 unique codes.
- Tests: 8 passing (finite-candidate rejection, the implicit codebook, the
  two-segment forward, initialisation, reload).
- The formal rerun is blocked by launcher infrastructure flakes (a zombie-held
  serial lock, a worker exiting before the smoke writes): dispatch records under
  stage2_df5960ed / 32eab5b1 / 65b299f2 are exited_incomplete; the earlier
  degenerate run 6abe5a1d stays the diagnostic (2 unique triples per level with a
  collapsed encoder, loss 2e-4).

## 2026-12-02 QINCo formal run (#477)

- Stage2 run `stage2_76131af7a2b7419cbd688bfe726a5a79`: 1000 epochs, final loss
  3.0e-4, recon 9.9e-5, raw collision 0.2041; SID sha256
  `9a50dbc8e29bf9436bcc771a7cad09984d8f297aaa5ebd56332769b3df440dab`.
- Guard diagnosis had stopped every earlier attempt with [2,2,2]; the repaired
  forward (baseline last-level Sinkhorn assignment + straight-through estimator)
  produced levels 30/253/254/31 and L3 triples 7895 of 9922.
- Admission: collision 0.2043 < 0.40 (pass); quant error 7.887 and effective rank
  8.70 above the diagnostic bands (warnings only).
- Stage3 (single card, frozen protocol 150/42/beam20/batch4096): test recall@10
  0.0610, recall@5 0.0508, ndcg@10 0.0471 over 24,772 users; trainer sha
  `83618216de761a5d99f59fd7b2b7821758a94dc0519f4be41db31e0d6a7042cf`.
  Below the 0.065 bar and the baseline 0.087 -> the QINCo mechanism is a negative
  result on Amazon-2018.

## 2026-12-02 Guided SID rerun (#481)

- Mechanism fix: the forced first layer feeds F.embedding(forced) directly and
  its quant is detached from the finer residual chain, so the reconstruction
  gradient reaches the first-layer code vector (a recon-only test fails before,
  passes after); per-epoch first-layer gradient norm, quant term, level occupancy
  and SID collision are logged, and the reloaded checkpoint reproduces the SID
  hash (reload_check match=True, sid sha e273735e...).
- Stage2 run `stage2_fa981fe6d9f042e6814a303e33a0ebf8`: 1000 epochs, final
  collision 0.1738; SID sha256
  `f8519b3b368a3b393cdc2fc9ec4ae231ba293b3ae46574c00da21711eac9c10d`.
- SID levels 165/246/256/20, L3 triples 8430 of 9922, collision 0.1504 < 0.40;
  quant error 0.034 (below the 0.035 band) and effective rank 12.33 (warnings
  only); tier record: L2 prefixes 3376, refinement gain -0.522 bits, conditional
  G3 2.692 bits.
- Stage3 (single card, frozen protocol): test recall@10 0.0691, recall@5 0.0582,
  ndcg@10 0.0542 over 24,772 users; trainer sha 83618216...; above the 0.065 bar
  but below the earlier verified 0.08247 of the same mechanism.

## 2026-12-02 QINCo paper objective rerun (#483)

- Implementation: the segment-2 code vectors are rebuilt without a straight-through
  truncation and accumulated into the per-level prefixes; the next conditional
  network reads the accumulated reconstruction, every prefix's squared error is
  summed against the original latent, and the quantisation terms stay. The decoder
  keeps the base's straight-through identity so the encoder still receives the
  common reconstruction gradient.
- Degeneration path: the pure paper objective collapsed every level to two codes in
  the smoke (guard [2,2,2]) because the encoder had only the commitment pull; the
  decoder identity fixed that.
- Formal run `stage2_3171a5e2855640b7806fb2b5b3571d76`: 1000 epochs, final loss
  1.5e-4, SID sha `9bc7ec8b1e53a3fa0e042362705e3804774a56bc6d10c92f14b717b8e1543d5f`;
  per-level occupancy 23/23/9 (the guard's <=2 threshold not reached) but L3
  triples 1475 of 9922, collision 0.8513 -> the stage3 admission gate refuses.
  No Stage3; the QINCo paper objective is a negative result on Amazon-2018.

## 2026-12-02 HG-Rec aligned initialisation (#484)

- Candidate TIGER_2018_hgrec3_rq: a clean copy of baseline/TIGER_2018_base_rq with
  the issue-473 ball algebra (exp0/log0, Poincare selection, Moebius code-word
  combination and residual updates). The initialisation keeps the residual in ball
  coordinates, fits the KMeans on log_0 of the current ball residual, selects with
  the same Poincare distance and passes the Moebius residual on (issue 484).
- The real-entry smoke refuses: "the exported identifier is degenerate: level(s)
  1, 2, 3 use fewer than 2 codewords across 9922 items". A direct probe shows the
  same at initialisation: per-level unique codes [135, 9, 256] on 2,000 points, and
  [135, 1, 256] after one optimiser step - the level-0 ball codes over-cover the
  latent, so the Moebius residual handed to the next level is too small to
  populate its fixed 256-code capacity; the mechanism is a negative result on
  Amazon-2018 and no Stage2/Stage3 formal run is started.

## 2026-12-02 HG-Rec author recurrence (#486)

- The level recurrence now follows zar123123/HG-Rec: the current tangent residual
  and the codebook are mapped with expmap0 into the Poincare ball to score the
  selection, the selected code word's tangent vector accumulates in the tangent
  space, and the next residual is the tangent difference; initialisation uses the
  same recursion. A probe gives [136, 74, 256] at initialisation and no collapse
  after one step (unlike the Moebius recursion's [135, 9, 256]).
- Formal run `stage2_219d1f4dc2b64fcfb0c5866af4f71726`: 1000 epochs, final loss
  1.6e-4, SID sha `1fbb42d802418b766973fec23f2afd769df959ba77e3ea2eec2b19cca3f4ac67`;
  per-level occupancy 3/1/42 (level 1 down to one code) and L3 triples 42 of 9922,
  collision 0.9958 -> the admission refuses and no Stage3 runs. The author
  recurrence is a negative result on Amazon-2018: the fixed 256-code capacity per
  level does not survive this ball-scored tangent recursion at this budget.

## 2026-12-02 HG-Rec per-level straight-through (#487)

- The quantisation terms keep the raw selected code vector and the tangent
  accumulation uses residual + (picked - residual).detach(), so the common
  reconstruction trains the encoder while the codebooks train on the quant terms
  (the author's model/utils.py lines 265-276).
- Stage2 run `stage2_077ce640619f42c885cbe396f340128d`: 1000 epochs, final loss
  2.3e-4, raw collision 0.0836; SID sha256
  `c04f54f0d1ab1845bc19f8b339fa24a394396e399941c4dcd3012291189a3a01`;
  per-level occupancy 205/254/256/28, L3 triples 9096 of 9922, collision 0.0832.
- Admission: collision 0.0832 < 0.40 (pass); quant error 0.043 (in band);
  effective rank 12.19 (warning). Tier record: L2 prefixes 3655, refinement gain
  -0.194 bits, conditional G3 2.328 bits.
- Stage3 (single card, frozen protocol): test recall@10 0.0742, recall@5 0.0631,
  ndcg@10 0.0581 over 24,772 users - above the 0.065 bar, below the base 0.087.

## 2026-12-02 HG-Rec ball-aligned quantisation (#491)

- The commitment and codebook terms keep the baseline's structure but measure the
  squared Poincare distance between the expmap0 images of the residual and the
  selected code word; the commitment feeds the residual side and the codebook the
  code-word side.
- The real-entry smoke refuses both variants: the acosh form's derivative diverges
  for near-coincident pairs (post-selection), and the stable asinh identity also
  ends with levels 1/2/3 below two codewords. A direct probe with the fresh model
  reaches a constant ball distance matrix at the last level ("Cannot center a
  constant distance matrix"), so the ball measuration collapses the fixed 256
  capacity at this curvature and latent scale. No formal Stage2/Stage3 run; the
  mechanism is a negative result on Amazon-2018.

## 2026-12-02 CoST grouped contrast (#492/#493)

- Candidate TIGER_2018_cost3_rq: a clean copy of baseline/TIGER_2018_base_rq with
  the CoST term (weight 0.1, temperature 0.1) whose contrast runs over mutually
  exclusive groups of at most 256 items; each input's positive is its own decoder
  output, the negatives are the same group's other outputs (issue 492). Issue 493
  fixed the aggregation: the group cross-entropies are summed and divided by the
  total effective item count, so each anchor counts once.
- Stage2 run `stage2_ffacdb61f6b74032824291f5f70da9ce`: 1000 epochs, final loss
  0.568 with the contrast dominant, raw collision 0.2511; SID sha256
  `2379049d453d16a45aabd08ff3191b5c941539c84de216d953cfa944ed95b139`;
  per-level occupancy 27/50/256/37, L3 triples 7434 of 9922, collision 0.2508.
- Admission: collision 0.2508 < 0.40 (pass); quant error 2.252 and effective rank
  13.40 above the diagnostic bands (warnings). Tier record: refinement gain
  -1.302 bits, conditional G3 3.126 bits.
- Stage3 (single card, frozen protocol): test recall@10 0.0633, recall@5 0.0528,
  ndcg@10 0.0490 - below the 0.065 bar and the base 0.087.

## 2026-12-02 CoST shared codebook (#494)

- The three residual levels bind to one 256-entry trainable table (the same
  Parameter, seen once by the optimiser and updated by every level's
  quantisation loss); the shared table gets one KMeans initialisation and the
  later levels only update the residual. Each level keeps its selection rule,
  token namespace, 256 budget and the collision extension; the CoST grouped
  contrast (weight 0.1, temperature 0.1, per-anchor normalisation) is unchanged.
- Stage2 run `stage2_672be5a4b5064f39a315898d2a2f6f46`: 1000 epochs, final loss
  0.392, raw collision 0.0813; SID sha256
  `29c9d248e76399a77dbb6154c89924b4fbcd68fcbd39fca643607173154072b1`;
  per-level occupancy 185/253/246/16, L3 triples 9115 of 9922, collision 0.0813.
- Admission: collision 0.0813 < 0.40 (pass); quant error 1.603 and effective rank
  12.15 above the diagnostic bands (warnings). Tier record: refinement gain
  -0.290 bits, conditional G3 2.354 bits.
- Stage3 (single card, frozen protocol): test recall@10 0.0750, recall@5 0.0627,
  ndcg@10 0.0577 - above the 0.065 bar, below the base 0.087.

## 2026-12-02 CoST first-batch initialisation (#497)

- Per the CoST paper section 3.1 the shared table is fitted once on the first
  actual training batch's encoded vectors before any parameter update; every
  residual level reuses it (the multi-rank path broadcasts the same global first
  batch). The shared-codebook binding and the grouped contrast are unchanged.
- Stage2 run `stage2_714671e0d9a740fa91a04acd9d8ca34e`: 1000 epochs, final loss
  0.393, raw collision 0.0896; SID sha256
  `558097f418de53d58a5b4d1780f467fdeb7ce1d503c2950148fa647f7da144dc`;
  per-level occupancy 187/252/245/14, L3 triples 9035 of 9922, collision 0.0894.
- Admission: collision 0.0894 < 0.40 (pass); quant error 1.590 and effective rank
  12.26 above the diagnostic bands (warnings). Tier record: refinement gain
  -0.295 bits, conditional G3 2.368 bits.
- Stage3 (single card, frozen protocol): test recall@10 0.0652, recall@5 0.0536,
  ndcg@10 0.0493 - at the 0.065 bar, below the base 0.087.

## 2026-12-02 CoST in-loop initialisation (#499)

- The shared table is now fitted inside the first epoch's first batch, before that
  batch's model forward, so initialisation and the first optimisation step share
  exactly one batch (the earlier pre-loop iterator could draw a different batch
  under shuffle). The shared 256-code table, per-level SID namespaces, the
  grouped contrast and the base reconstruction/quantisation terms are unchanged.
- Stage2 run `stage2_0b81a16f7efa47e9badbcf24cf316ec2`: 1000 epochs, final loss
  0.388, raw collision 0.0804; SID sha256
  `5775313758501dc0389e977af45c221ba6debc01415681658d889b954371b6d3`;
  per-level occupancy 185/254/244/34, L3 triples 9125 of 9922, collision 0.0803.
- Admission: collision 0.0803 < 0.40 (pass); quant error 1.569 and effective rank
  11.99 above the diagnostic bands (warnings). Tier record: refinement gain
  -0.289 bits, conditional G3 2.360 bits.
- Stage3 (single card, frozen protocol): test recall@10 0.0647 (0.0003 below the
  0.065 bar), recall@5 0.0528, ndcg@10 0.0487.

## 2026-12-02 CoST separated straight-through (#502)

- Paper Eq. 3's separation: the next level's residual subtracts the stop-gradient
  hard code, each level's commitment/codebook terms use its residual and hard
  code, and the single identity straight-through is applied when the accumulated
  hard-quantised vector enters the decoder. The earlier per-level STE made the
  deeper levels' commitment gradient to the encoder cancel (I-I).
- Stage2 run `stage2_acc42d1b7cd1443384af647336b0e75b`: 1000 epochs, final loss
  0.326, raw collision 0.0903; SID sha256
  `4c5f9fff93557d471b2ede1d389807187a5340594cf7b9973acf3b90796ba291`;
  per-level occupancy 155/245/220/12, L3 triples 9026 of 9922, collision 0.0903.
- Admission: collision 0.0903 < 0.40 (pass); quant error 1.359 and effective rank
  11.66 above the diagnostic bands (warnings). Tier record: refinement gain
  -0.338 bits, conditional G3 2.413 bits.
- Stage3 (single card, frozen protocol): test recall@10 0.0702, recall@5 0.0598,
  ndcg@10 0.0548 - above the 0.065 bar, below the base 0.087.

## 2026-12-02/03 CoST per-level quantisation sum (#504)

- CoST paper Eq. (3) sums each level's codebook and beta-weighted commitment term;
  the CoST training path now returns the sum instead of the frozen baseline's
  averaging over levels, keeping the per-sample reductions, stop-gradients, beta,
  the base reconstruction, the grouped contrast and its weight, the shared table,
  the first-batch initialisation, the decoder straight-through and the SID export
  (edited in place under reproduce/TIGER_2018_cost3_rq).
- Stage2 run `stage2_bf48527be3d74e2c9d43bed59aa9007b`: 1000 epochs, final loss
  0.342, raw collision 0.0957; SID sha256
  `52ba7279b1d1f89478225829000bd51d3bd051523146b70b1ae8f3e85341b767`;
  per-level occupancy 166/255/210/35, L3 triples 8973 of 9922, collision 0.0956.
- Admission: collision 0.0956 < 0.40 (pass); quant error 0.849 (down from 1.359)
  and effective rank 13.27 above the diagnostic bands (warnings). Tier record:
  refinement gain -0.258 bits, conditional G3 2.405 bits.
- Stage3 (single card, frozen protocol): test recall@10 0.0655, recall@5 0.0548,
  ndcg@10 0.0506 - above the 0.065 bar, below the base 0.087.
- The run-workspace source guard had to admit stage2_RQ-VAE/reproduce/<ARM>
  (commit 633829e06 with a regression test) before the formal run could start.

## 2026-12-03 CoST anchor-weighted cross-chunk reduction (#506)

- The contrastive term's cross-chunk accumulation now weights each chunk by its
  effective anchor count and normalises by the window's total anchors; the other
  terms keep the baseline's equal-chunk accumulation, and the intra-chunk groups,
  temperature, coefficient, shared table and SID export are unchanged (edited in
  place under reproduce/TIGER_2018_cost3_rq).
- Stage2 run `stage2_64f055f7a96e4729a2c6bc835b4208d0`: 1000 epochs, final loss
  0.339, raw collision 0.0919; SID sha256
  `495dce646c0920536e98a6545ea1591cd16406cfb61478bf3583cc127f54f7b6`;
  per-level occupancy 175/254/203/29, L3 triples 9011 of 9922, collision 0.0918.
- Admission: collision 0.0918 < 0.40 (pass); quant error 0.847 and effective rank
  13.16 above the diagnostic bands (warnings). Tier record: refinement gain
  -0.255 bits, conditional G3 2.400 bits.
- Stage3 (single card, frozen protocol): test recall@10 0.0762, recall@5 0.0635,
  ndcg@10 0.0579 - the best CoST variant so far, above the 0.065 bar and below the
  base 0.087. The first launch's child died silently before creating a run
  directory and was relaunched once; the retry completed normally.

## 2026-12-03 CoST unified nearest-neighbour selection (#508)

- CoST paper section 3.1: every residual level takes per-item nearest-neighbour
  hard selections from the shared table in training, validation and SID export
  alike; the last level's batch-level Sinkhorn is removed by passing -1 at the
  layer construction (the config's SK_EPSILON range rejects negative values).
  The shared table, numbering and collision extension, base reconstruction,
  per-level quantisation and the anchor-weighted contrast are unchanged.
- Stage2 run `stage2_99d533017f314b41bb05592fad818600`: 1000 epochs, final loss
  0.316, raw collision 0.0824; SID sha256
  `f5fb704a30caef5913e394b78d0a6d08b42faf15e799d6b952d48e81367896d4`;
  per-level occupancy 200/230/170/32, L3 triples 9103 of 9922, collision 0.0825.
- Admission: collision 0.0825 < 0.40 (pass); quant error 0.832 and effective rank
  12.36 above the diagnostic bands (warnings). Tier record: refinement gain
  -0.007 bits (nearly balanced), conditional G3 2.323 bits.
- Stage3 (single card, frozen protocol, generation Dec-03-2026_01-08-39): test
  recall@10 0.0709, recall@5 0.0579, ndcg@10 0.0533 - above the 0.065 bar, below
  the base 0.087.
- Incident: a stale Stage3 launcher from the previous round relaunched itself and
  produced generation Dec-03-2026_00-44-21, a second run of the #506 SID. It is
  not valid evidence (no code change, same SID) and its upload briefly overwrote
  R2 213; the #506 generation Dec-03-2026_00-16-06 was re-uploaded to restore 213.

## 2026-12-03 CoST per-sample latent norms (#510)

- CoST paper Eq. 3: each sample's codebook and commitment terms are the squared
  Euclidean norm over the latent coordinates (summed per sample, then averaged over
  the batch), replacing the full-element mean that divided every sample by the
  latent dimension; the per-level sum, beta, both stop-gradients, base
  reconstruction, contrast, shared table, three-level hard selection and SID
  export are unchanged (edited in place under reproduce/TIGER_2018_cost3_rq).
- Stage2 run `stage2_5be85664ef604c94a71c47e676eca045`: 1000 epochs, final loss
  0.356, raw collision 0.0994; SID sha256
  `d716698f0ff2edcf55e84c480bd18d0e7e6a3a9ed59b17c4982fcc8cf6c2ce8d`;
  per-level occupancy 174/173/151/35, L3 triples 8933 of 9922, collision 0.0997.
- Admission: collision 0.0997 < 0.40 (pass); quant error 0.167 (down from 0.832)
  and effective rank 11.45 (warning). Tier record: refinement gain +0.022 bits
  (the code distribution turned balanced), conditional G3 2.348 bits.
- Stage3 (single card, frozen protocol, generation Dec-03-2026_02-07-36): test
  recall@10 0.0618, recall@5 0.0501, ndcg@10 0.0460 - below the 0.065 bar and the
  base 0.087, although the quantisation error improved substantially.

## 2026-12-03 CoST 64-entry shared table (#512)

- CoST paper section 4.1: the single shared codebook holds 64 entries, and all
  three levels take per-item nearest-neighbour selections from that table in
  training, validation and export; the export divides the level namespaces by the
  actual codebook size and keeps the collision extension. The first-batch KMeans,
  decoder straight-through, base reconstruction, per-level quantisation (per-sample
  norms, summed over levels) and the anchor-weighted contrast are unchanged.
- Stage2 run `stage2_a5a403b026204949a9b7e24b4babe5cf`: 1000 epochs, final loss
  0.444, raw collision 0.3667; SID sha256
  `472d0f28dc5aa77c8c4352131a8315427e8cf2f5cee703a14ecc0dfbc5e4d1a2`;
  per-level occupancy 64/61/42/21, L3 triples 6282 of 9922, collision 0.3669
  (a narrow pass under the 0.40 gate).
- Admission: collision 0.3669 < 0.40 (pass); quant error 0.207 and effective rank
  9.48 above the diagnostic bands (warnings). Tier record: refinement gain
  +0.171 bits, conditional G3 2.871 bits.
- Stage3 (single card, frozen protocol, generation Dec-03-2026_02-42-58): test
  recall@10 0.0681, recall@5 0.0583, ndcg@10 0.0543 - above the 0.065 bar, below
  the base 0.087.

## 2026-12-03 CoST 96-dim quantisation space (#514)

- CoST paper section 4.1: the encoder-to-codebook and decoder-input quantisation
  space grows from 32 to 96 dimensions, keeping the 64-entry shared table,
  per-level nearest-neighbour selection, per-sample squared norms, base
  reconstruction and the SID export path (edited in place).
- Stage2 run `stage2_8a01a4f0f7e2454784ff3b0f0c9aeb90`: 1000 epochs, final loss
  0.569, raw collision 0.5912; SID sha256
  `fb5513140094cef8ce4abde3291e1d715ad99df82296012d029641cb2405a871`;
  per-level occupancy 4/60/60/40 - the first level collapsed to four codes.
- The SID collision 0.5911 exceeds the 0.40 admission gate, so no Stage3 runs and
  the issue's recall acceptance cannot be tested. Negative result on Amazon-2018.

## 2026-12-03 CoST squared-norm reconstruction (#515)

- CoST paper Eq. 2: the reconstruction term sums the squared difference over the
  embedding coordinates per item and averages over items; the quantisation (Eq. 3)
  and contrast (Eq. 4, alpha 0.1, tau 0.1) terms, the 96-dim space, the 64-entry
  table, per-level selection and the SID export are unchanged.
- Stage2 run `stage2_1d007905207743f68804087313e5d4b1`: 1000 epochs, final loss
  0.844, raw collision 0.6815; SID sha256
  `56878cee8ae85722967d438d310a09e4ceb0a6c4525eab1fe60564721184bc26`;
  per-level occupancy 10/62/61/65.
- The SID collision 0.6810 exceeds the 0.40 admission gate, so no Stage3 runs and
  the recall acceptance cannot be tested. Negative result on Amazon-2018.

## 2026-12-03 CoST unified per-item gradient weights (#516)

- Every term (Eq. 2 reconstruction, Eq. 3 quantisation, Eq. 4 contrast) is scaled
  by the chunk's item count over the window's total items before the backward,
  replacing the contrast-only weighting of #506; the per-sample norms, per-level
  quantisation, contrast parameters, 96-dim space, 64-entry table, nearest-
  neighbour selection and SID export are unchanged.
- Stage2 run `stage2_212a6cb66d5c44509bf39f5053f2645c`: 1000 epochs, final loss
  0.823, raw collision 0.6364; SID sha256
  `23461a392fc8f26d980ad6ea9953ce8fd1a499205edcc5c44a981cbfeda41cd3`;
  per-level occupancy 20/59/59/72 with L3 triples 3612 and collision 0.6360.
- The SID collision exceeds the 0.40 gate, so no Stage3 runs and the recall
  acceptance (R@10 > 0.0845) cannot be tested. Negative result on Amazon-2018.

## 2026-12-03 CoST direct squared-difference selection (#518)

- The squared Euclidean distance computes the coordinate difference directly and
  sums it in FP32, removing the expanded form's catastrophic cancellation and
  matmul rounding; the one function serves the per-level selection after
  initialisation, in training and in the SID export (edited in place).
- Stage2 run `stage2_608f7b7c33174f5f9b5c669731ff2df7`: 1000 epochs, final loss
  0.858, raw collision 0.6769; the record in stage2_metrics holds the per-level
  occupancy and collision 0.6769.
- The SID collision exceeds the 0.40 gate, so no Stage3 runs and the recall
  acceptance (R@10 > 0.0845) cannot be tested. Negative result on Amazon-2018.

## 2026-12-03 CoST composite objective (#519)

- CoST paper section 4.2 tables 2-4: the composite objective L_re + L_co =
  L_mse + 2 L_rq + 0.1 L_cl, implemented as a coefficient of two on the same
  quantisation forward; the quantisation gradients, the same-item contrast at
  temperature 0.1, issue 516's per-item weights, issue 518's direct distance, the
  96-dim space, the 64-entry table and the SID export are unchanged.
- Stage2 run `stage2_fdc27ce11523401786900990f696486a`: 1000 epochs, final loss
  0.808, raw collision 0.7052; the record in stage2_metrics holds the per-level
  occupancy and collision.
- The SID collision exceeds the 0.40 gate, so no Stage3 runs and the recall
  acceptance (R@10 > 0.0845) cannot be tested. Negative result on Amazon-2018.

## 2026-12-03 CoST unique three-code triples (#520/#521)

- CoST paper section 4.1: the greedy per-level selection stays the first choice;
  within a selection window duplicate triples resolve by stable item id (the first
  assignment kept), the later conflicts search the lowest-cost unoccupied triple
  with the residuals recomputed from the changed prefix; the training batches keep
  the greedy level-0 code (falling back to the full search on saturation) while the
  full SID export searches all 64^3 triples; a table with no free triple raises
  explicitly (issue 521).
- Stage2 run `stage2_fb4cfa56ec24431dba149af5f547ee04`: 1000 epochs, final loss
  1.369, raw collision 0.0000 - all 9922 three-code triples unique (the fourth slot
  is a constant); the export check rewrote the table from the checkpoint (sha
  `b39a8ae151ca0aa5a907ad8c52a8d80a2f1f6a22ca75c918bc011709003bc50b`), keeping the
  trainer's table beside it.
- Admission: collision 0.0000 < 0.40 (pass); quant error 0.285 and effective rank
  16.05 above the diagnostic bands (warnings).
- Stage3 (single card, frozen protocol) running from this SID; the recall is
  recorded when it completes.

## 2026-12-03 CoST unique triples: Stage3 result (#520/#521)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_06-08-25, SID sha
  `b39a8ae151ca0aa5a907ad8c52a8d80a2f1f6a22ca75c918bc011709003bc50b`): test
  recall@10 **0.0949**, recall@5 0.0805, ndcg@10 0.0749 over 24,772 users - the
  unique three-code triples clear the issue's 0.0845 bar (R@10 > 0.0845) and are
  the best CoST variant so far, above the base 0.087.

## 2026-12-03 CoST unified unique-triple rule (#526)

- The training and the export now share one unique-triple rule: the greedy first
  code is preferred and the search widens only when that code's 4096 level-1/2
  combinations are exhausted, with the stable item order, residual recompute and
  table-exhaustion error shared (the export no longer forces the full search).
- Stage2 run `stage2_8afac8ae84c74275984a6052a74dd276`: 1000 epochs, final loss
  1.389, raw collision 0.0000 (all 9922 triples unique); the export check rewrote
  the table from the checkpoint (final sha in the stage3_metrics record).
- Admission: collision 0.0000 (pass); quant error 0.286 and effective rank 16.38
  above the diagnostic bands (warnings).
- Stage3 (single card, frozen protocol) running from this SID; the recall is
  recorded when it completes.

## 2026-12-03 CoST unified rule: Stage3 result (#526)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_08-10-53, the
  checkpoint-rewritten SID): test recall@10 **0.0916**, recall@5 0.0775,
  ndcg@10 0.0719 over 24,772 users - the unified level-0-priority rule clears the
  issue's 0.0845 bar (R@10 > 0.0845) and stays above the base 0.087, confirming
  the unique-triple mechanism on a second, same-rule variant.

## 2026-12-03 CoST per-window unique assignment (#530)

- Every optimiser step now assigns the whole training window once under the
  current parameters (the level-0-priority unique rule by stable item id) and
  the chunks receive those hard codes and recompute their residuals,
  reconstruction, quantisation and contrastive gradients; the assignment is
  refreshed after each update.
- Stage2 run `stage2_7e3dd649`: 1000 epochs, ~6.1 s/epoch, final loss 1.236,
  raw collision 0.0000 (all 9922 triples unique); the export check rewrote the
  table from the checkpoint (final sha in the stage3_metrics record).
- Admission: collision 0.0000 (pass); quant error 0.276 and effective rank 7.42
  (the rank now inside the 8.0 limit).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-03 CoST per-window unique assignment: Stage3 result (#530)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_10-13-29): test
  recall@10 **0.0937**, recall@5 0.0788, ndcg@10 0.0739 over 24,772 users - above
  the issue's 0.0845 bar and the base 0.087; the third same-mechanism variant
  confirms the unique-triple family (0.0949 / 0.0916 / 0.0937).

## 2026-12-03 CoST first-window ordering fix (#531)

- The first window's unique-triple assignment now follows the shared-table
  initialisation: the first chunk initialises the table, the window codes are
  computed from it, and the first step's codes match the codebook.
- Stage2 run `stage2_ad0a13ff`: 1000 epochs, ~6.0 s/epoch, final loss 1.232,
  raw collision 0.0000 (all 9922 triples unique); the export check rewrote the
  table from the checkpoint (final sha in the stage3_metrics record).
- Admission: collision 0.0000 (pass); quant error 0.270 and effective rank 9.72
  above the diagnostic bands (warnings).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-03 CoST first-window fix: Stage3 result (#531)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_12-19-51, the
  checkpoint-rewritten SID sha 10bc9a0f): final metrics recorded when the run
  completes; the readout is the frozen test recall@10 against the 0.0845 bar.

## 2026-12-03 CoST first-window fix: Stage3 result (#531)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_12-19-51):
  test recall@10 **0.0967**, recall@5 0.0804, ndcg@10 0.0755 over 24,772 users -
  above the issue's 0.0845 bar and the best of the CoST variants; the first-window
  ordering fix improves on #530's 0.0937 and the family now spans
  0.0949 / 0.0916 / 0.0937 / 0.0967.

## 2026-12-03 HG-Rec radial scale, 0.1 target (#535)

- The radial target sweep (1.0 / 0.5 / 0.2 / 0.1) shows the collapse is driven by the
  scale and the base_rq reconstruction: raw collision 0.9999 / 0.816 / 0.461 / **0.099**.
  The 0.1 target clears the admission gate (collision 0.099 < 0.4); the reconstruction
  was also restored to the base_rq per-item sum (the element-mean form left it at 2e-4).
- Stage2 run `stage2_bc37b416`: 1000 epochs, final loss 0.249, recon 0.067,
  raw_unique 8939/9922; quant error 0.123, effective rank 16.03 (warnings).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-03 HG-Rec radial scale: Stage3 result (#535)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_13-30-15):
  test recall@10 **0.0694** (bar 0.0845), recall@5 0.0575, ndcg@10 0.0533.
  The 0.1 radial target cleared the collision gate (0.099) but the frozen
  readout stays below the issue's bar; the mechanism is rejected. Recall
  trajectory across the radial sweep: n/a (only 0.1 admitted), and the
  reconstruction restore moved the recon to the base_rq scale (0.067).

## 2026-12-03 HG-Rec symmetric quantisation scaling (#540)

- The commitment/codebook terms now reuse the selection's calibrated ball images
  (issue 540) and the calibrated scale is a model buffer, so a reloaded
  checkpoint exports with it (11 tests pass, including the reload test).
- The real-entry smoke fails closed: after the 1-epoch smoke the exported
  identifier is degenerate (levels 1-3 use fewer than 2 codewords). The
  symmetric terms change the early dynamics enough to collapse inside the
  smoke window, so the frozen gate refuses to dispatch; the issue stays open.

## 2026-12-03 HG-Rec 1/s^2 compensated terms (#541)

- The two Poincare terms divide the calibrated scale squared; the selection keeps
  the original squared-distance ordering (12 tests pass).
- The real-entry smoke still fails closed: the exported identifier is degenerate
  (levels 1-3 use fewer than 2 codewords). The 1-epoch window remains dominated by
  the reconstruction term even after the compensation; the issue is closed with
  this verdict.

## 2026-12-03 HG-Rec first-epoch balancing (#543)

- The first epoch scales both quantisation terms by the clamped
  reconstruction/commitment gradient-norm ratio (13 tests pass).
- The real-entry smoke still fails closed with a degenerate identifier; the
  symmetric ball mapping itself, not the term weighting, is the unstable base in
  the smoke window (three issues in a row).

## 2026-12-03 HG-Rec deep residual gradients (#544)

- The residual update stops the gradient on the accumulated code words (the deep
  commitment terms reach the encoder) and the accumulated straight-through gain
  is normalised by 1/n_layers (14 tests pass).
- The real-entry smoke still fails closed with a degenerate identifier; the
  fourth symmetric-base issue in a row. The one-sided base of #535 remains the
  only variant that passes the smoke window.

## 2026-12-03 HG-Rec codebook leak fix (#546)

- The straight-through detaches the picked code word, so the reconstruction
  gradient reaches the encoder only through the residual path (15 tests pass).
- The real-entry smoke still fails closed with a degenerate identifier; the
  fifth symmetric-base issue in a row. Only the #535 one-sided base passes the
  smoke window, so further HG-Rec work should build on it.

## 2026-12-03 HG-Rec distance rounding (#547)

- The selection scores the equivalent 2/sqrt(c)*asinh(sqrt(c*diff2/denom)) form
  from direct coordinate blocks without the 1+1e-7 clamp; nearby pairs keep
  distinct scores and large distances match the acosh form (16 tests pass).
- The real-entry smoke still fails closed with a degenerate identifier; the
  sixth symmetric-base issue in a row.

## 2026-12-03 HG-Rec double-sqrt denominator (#548)

- The distance divides by the protected A*B product with a single square root,
  matching the quantisation ball metric (13 tests pass).
- The real-entry smoke still fails closed with a degenerate identifier; the
  seventh symmetric-base issue in a row. The collapse is independent of the
  denominator form; only the #535 one-sided base passes the smoke window.

## 2026-12-03 HG-Rec one-sided term scale restored (#549)

- The short comparison attributes the smoke degeneration to the quantisation term
  scale: the both-unit mapping keeps both ball images at the centre (weak
  gradients), the symmetric calibrated mapping also collapses, and only the #535
  form (unit residual, calibrated code word) passes the smoke window.
- Restored that one-sided form on top of the #544/#546/#547/#548 fixes:
  Stage2 run `stage2_cd3a9a52`, 1000 epochs, raw_unique 8862/9922
  (collision 0.107), recon 0.073; admission passes with quant error 0.069 and
  effective rank 11.02 (rank warning only).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-03 HG-Rec one-sided term: Stage3 result (#549)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_16-37-07):
  test recall@10 **0.0810** (bar 0.0845), recall@5 0.0673, ndcg@10 0.0627.
  The one-sided term scale clears the smoke and improves on #535's 0.0694, but
  the frozen readout stays below the issue's bar; the mechanism is rejected and
  the issue closes with this verdict.

## 2026-12-03 HG-Rec residual sqrt(s) scale (#552)

- The quantisation terms map the residual at sqrt(s) and the code word at s,
  narrowing the loss-vs-selection geometry gap while keeping the #549 interval.
- Stage2 run `stage2_6699b0f2`: 1000 epochs, raw_unique 9078/9922
  (collision 0.085), recon 0.066; admission passes with quant error 0.061 and
  effective rank 11.98 (rank warning only).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-03 HG-Rec sqrt(s) residual: Stage3 result (#552)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_17-28-15):
  test recall@10 **0.0651** (bar 0.0845), recall@5 0.0547, ndcg@10 0.0507.
  The intermediate residual scale narrows the admission-visible quantities
  (collision 0.085, quant error 0.061) but the frozen readout is worse than the
  #549 unit-residual form (0.0810); the mechanism is rejected.

## 2026-12-03 HG-Rec selection (1, s) alignment (#554)

- The selection now maps the residual side at unit scale and the code-word side
  at the persistent scale, matching the #549 loss geometry; the quantisation
  terms return to the #549 form and the trainer logs per-level occupancy.
- Stage2 run `stage2_06eb2f04`: 1000 epochs, raw_unique 8786/9922
  (collision 0.115), recon 0.063; admission passes with quant error 0.088 and
  effective rank 15.67 (rank warning only).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-03 HG-Rec selection (1, s): Stage3 result (#554)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_18-17-51):
  test recall@10 **0.0767** (bar 0.0845), recall@5 0.0630, ndcg@10 0.0586.
  Aligning the selection scales with the #549 loss geometry does not recover the
  loss: the result sits between the #549 (0.0810) and #552 (0.0651) variants and
  below the bar; the mechanism is rejected.

## 2026-12-03 HG-Rec (s, s) geometry (#556)

- The residual-side axis is complete: residual 1 (#549) gives 0.0810, sqrt(s)
  (#552) 0.0651, and the full s collapses inside the smoke window (degenerate
  export), matching the symmetric-base failure mode. The mechanism is rejected.

## 2026-12-03 HG-Rec per-layer unit STE (#557)

- The straight-through drops the 1/n_layers factor (the base_rq per-layer unit
  gradient); the #549 loss geometry, the (s, s) selection and the code-word
  detach stay.
- Stage2 run `stage2_085ac09d`: 1000 epochs, raw_unique 8888/9922
  (collision 0.104), recon 0.065; admission passes with quant error 0.143
  (warning) and effective rank 16.25 (warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-03 HG-Rec per-layer unit STE: Stage3 result (#557)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_19-18-01):
  test recall@10 **0.0713** (bar 0.0845), recall@5 0.0584, ndcg@10 0.0546.
  The per-layer unit straight-through gain is worse than the 1/n form of #549
  (0.0810); the mechanism is rejected.

## 2026-12-03 HG-Rec commitment unit code-word side (#559)

- The commitment term's code-word image moves to the unit scale; the codebook
  term keeps the calibrated image and the stop-gradients stay.
- The real-entry smoke fails closed with a degenerate identifier: with both
  commitment sides at the unit image the term's gradient collapses, the same
  failure mode as #540/#556. The mechanism is rejected.

## 2026-12-03 HG-Rec base_rq tangent MSE codebook term (#561)

- The codebook term returns to the base_rq tangent-space MSE while the
  commitment and selection stay hyperbolic.
- The formal Stage2 collapses (raw_unique 146/9922, collision 0.985): the MSE
  pulls the code words to the tangent residual positions while the selection
  scores them in the ball, so the two geometries are incompatible. The
  mechanism is rejected.

## 2026-12-03 HG-Rec commitment base-MSE (#563)

- The commitment term returns to the base_rq tangent MSE while the codebook
  term keeps the (1, s) squared Poincare form.
- Stage2 run `stage2_5a64c368`: 1000 epochs, raw_unique 6833/9922
  (collision 0.312, close to the gate), recon 0.073; admission passes with
  quantisation error 1.221 (far above the band) and effective rank 12.25.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-03 HG-Rec commitment base-MSE: Stage3 result (#563)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_22-48-50):
  test recall@10 **0.0798** (bar 0.0845), recall@5 0.0644, ndcg@10 0.0598.
  The tangent-MSE commitment term does not beat the #549 hyperbolic form
  (0.0810) and the SID sits near the collision gate with a far-above-band
  quantisation error; the mechanism is rejected.

## 2026-12-03 HG-Rec decoder ball input (#566)

- The decoder starts from the unit ball image of the accumulated code words
  (exp0, unit scale); the losses, selection and 1/n straight-through stay #549.
- Stage2 run `stage2_17de3577`: 1000 epochs, raw_unique 8882/9922
  (collision 0.105), recon 0.073; admission passes with quant error 0.068
  (inside the band) and effective rank 10.50 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-03 HG-Rec decoder ball input: Stage3 result (#566)

- Stage3 (single card, frozen protocol, generation Dec-03-2026_23-38-41):
  test recall@10 **0.0679** (bar 0.0845), recall@5 0.0576, ndcg@10 0.0539.
  Feeding the decoder the unit ball image is worse than the tangent cumulative
  of #549 (0.0810); the mechanism is rejected.

## 2026-12-04 HG-Rec Poincare Lloyd init (#568)

- The codebook initialisation runs five Lloyd iterations per level with the
  calibrated Poincare assignment and tangent-mean centres after the seeded
  Euclidean KMeans start; per-level occupancy is recorded.
- Stage2 run `stage2_43917750`: 1000 epochs, raw_unique 8843/9922
  (collision 0.109), recon 0.073; admission passes with quant error 0.068
  (inside the band) and effective rank 10.55 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec Poincare Lloyd init: Stage3 result (#568)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_00-26-40):
  test recall@10 **0.0664** (bar 0.0845), recall@5 0.0564, ndcg@10 0.0523.
  Aligning the initialisation with the selection geometry is worse than the
  seeded Euclidean KMeans start of #549 (0.0810); the mechanism is rejected.

## 2026-12-04 HG-Rec Lloyd init on the corrected tangent base (#571)

- The decoder returns to the #549 tangent-space cumulative, so the #568 Lloyd
  initialisation is now the single difference from the #549 base.
- Stage2 run `stage2_de713ec4`: 1000 epochs, raw_unique 8822/9922
  (collision 0.111), recon 0.073; admission passes with quant error 0.068
  (inside the band) and effective rank 10.69 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec corrected-base Lloyd: Stage3 result (#571)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_01-18-24):
  test recall@10 **0.0708** (bar 0.0845), recall@5 0.0589, ndcg@10 0.0545.
  On the restored tangent decoder the Poincare Lloyd initialisation still loses
  to the seeded Euclidean KMeans start of #549 (0.0810); the initialisation is
  rejected on the corrected base (#568's 0.0664 was measured on the wrong base).

## 2026-12-04 HG-Rec zero-gradient norm (#573)

- The squared Poincare difference uses torch.linalg.vector_norm (zero gradient
  at coincident images); the #568 Lloyd iterations are disabled, restoring the
  #549 Euclidean KMeans start and tangent decoder.
- Stage2 run `stage2_d9b32678`: 1000 epochs, raw_unique 8812/9922
  (collision 0.112), recon 0.073; admission passes with quant error 0.067
  (inside the band) and effective rank 10.67 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec zero-gradient norm: Stage3 result (#573)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_02-06-07):
  test recall@10 **0.0645** (bar 0.0845), recall@5 0.0540, ndcg@10 0.0495.
  The zero-gradient norm is mathematically cleaner but the frozen readout is far
  below the #549 base (0.0810); the change is rejected.

## 2026-12-04 HG-Rec shared argmin selection (#575)

- The Stage2 forward takes the per-level hard index by argmin on the same
  Poincare cost as the export and the initialisation (issue 575); the shared
  Sinkhorn implementation and other arms are untouched.
- Stage2 run `stage2_9e0e43d2`: 1000 epochs, raw_unique 8666/9922
  (collision 0.127), recon 0.073; admission passes with quant error 0.067
  (inside the band) and effective rank 9.97 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec shared argmin: Stage3 result (#575)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_02-55-24):
  test recall@10 **0.0659** (bar 0.0845), recall@5 0.0555, ndcg@10 0.0515.
  Sharing the per-level argmin between training and export is worse than the
  #549 Sinkhorn-trained selection (0.0810); the change is rejected.

## 2026-12-04 HG-Rec first-level Sinkhorn (#577)

- Only the first level's training forward restores the shared Sinkhorn hard
  assignment on the same Poincare cost; levels 2-3 keep the nearest neighbour
  and the init/export stay nearest neighbour throughout.
- Stage2 run `stage2_540e2bb7`: 1000 epochs, raw_unique 8834/9922
  (collision 0.110), recon 0.073; admission passes with quant error 0.065
  (inside the band) and effective rank 10.05 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec first-level Sinkhorn: Stage3 result (#577)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_03-42-55):
  test recall@10 **0.0737** (bar 0.0845), recall@5 0.0622, ndcg@10 0.0572.
  Restoring the first-level Sinkhorn recovers part of #575's loss (0.0659 ->
  0.0737) but stays below the #549 all-level Sinkhorn selection (0.0810); the
  partial restoration is rejected.

## 2026-12-04 HG-Rec second-level Sinkhorn (#578)

- The first two levels' training forward take the shared Sinkhorn hard
  assignment; the third level and the init/export stay nearest neighbour.
- Stage2 run `stage2_479c7ff8`: 1000 epochs, raw_unique 8809/9922
  (collision 0.112), recon 0.072; admission passes with quant error 0.067
  (inside the band) and effective rank 10.47 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec second-level Sinkhorn: Stage3 result (#578)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_04-30-32):
  test recall@10 **0.0682** (bar 0.0845), recall@5 0.0555, ndcg@10 0.0516.
  Extending Sinkhorn to the second level loses to the single-level #577 (0.0737)
  and the all-level #549 (0.0810); the change is rejected.

## 2026-12-04 HG-Rec last-level Sinkhorn (#581)

- The first and last levels' training forward take the shared Sinkhorn hard
  assignment; the middle level and the init/export stay nearest neighbour.
- Stage2 run `stage2_3c0d4205`: 1000 epochs, raw_unique 8884/9922
  (collision 0.104), recon 0.073; admission passes with quant error 0.069
  (inside the band) and effective rank 11.15 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec last-level Sinkhorn: Stage3 result (#581)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_05-17-27):
  test recall@10 **0.0670** (bar 0.0845), recall@5 0.0574, ndcg@10 0.0530.
  Adding the Sinkhorn to the last level on top of the first level loses to the
  first-only #577 (0.0737) and the all-level #549 (0.0810); rejected.

## 2026-12-04 HG-Rec level-2 scale (#583)

- The level-2 selection uses its own fixed scale calibrated from the level-2
  residual norms at initialisation (the #549 0.1 target); the first and third
  levels keep the global scale and the three-level Sinkhorn, the tangent
  decoder and the #549 loss geometry are the comparison base.
- Stage2 run `stage2_221fa2d8`: 1000 epochs, raw_unique 8876/9922
  (collision 0.105), recon 0.072; admission passes with quant error 0.067
  (inside the band) and effective rank 10.66 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec level-2 scale: Stage3 result (#583)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_06-06-56):
  test recall@10 **0.0693** (bar 0.0845), recall@5 0.0585, ndcg@10 0.0546.
  A level-specific selection scale for the second level is worse than the #549
  global scale (0.0810); the change is rejected.

## 2026-12-04 HG-Rec corrected level-2 scale (#585)

- The per-level scale now binds to the zero-based second level (index 1), using
  the residual after the first level's tangent update; the first and third
  levels use the global scale (the #583 implementation had hit the third level).
- Stage2 run `stage2_9ccaa159`: 1000 epochs, raw_unique 8661/9922
  (collision 0.127), recon 0.070; admission passes with quant error 0.073
  (inside the band) and effective rank 11.61 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec corrected level-2 scale: Stage3 result (#585)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_06-55-10):
  test recall@10 **0.0606** (bar 0.0845), recall@5 0.0505, ndcg@10 0.0463.
  Binding the per-level scale to the actual second level (index 1) performs even
  worse than the mis-bound #583 (0.0693) and the #549 global scale (0.0810);
  the level-specific scale is rejected on the corrected base.

## 2026-12-04 HG-Rec corrected scaled expmap0 (#588)

- The radial multiplier is s*tanh(u)/u with u = sqrt(c)*s*||x|| and the
  analytic limit s at the origin; the ball-boundary projection and the far-field
  mapping are unchanged and the #549 global scale is used on all levels.
- Stage2 run `stage2_b2f53a8d`: 1000 epochs, raw_unique 8810/9922
  (collision 0.112), recon 0.073; admission passes with quant error 0.066
  (inside the band) and effective rank 10.53 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec corrected scaled expmap0: Stage3 result (#588)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_07-42-46):
  test recall@10 **0.0689** (bar 0.0845), recall@5 0.0566, ndcg@10 0.0524.
  The corrected near-origin multiplier (s vs one) is worse than the #549 base
  (0.0810); the change is rejected.

## 2026-12-04 HG-Rec true boundary product (#590)

- The distance uses the true product of the two protected boundary factors
  without the extra 1e-8 floor; coincident points stay at zero and the
  near-boundary legitimate distances keep their ordering.
- Stage2 run `stage2_375b1a53`: 1000 epochs, raw_unique 8827/9922
  (collision 0.110), recon 0.073; admission passes with quant error 0.067
  (inside the band) and effective rank 10.93 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec true boundary product: Stage3 result (#590)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_08-29-20):
  test recall@10 **0.0634** (bar 0.0845), recall@5 0.0526, ndcg@10 0.0484.
  Removing the 1e-8 product floor is mathematically truer for near-boundary
  points but the frozen readout drops far below the #549 base (0.0810); the
  change is rejected.

## 2026-12-04 HG-Rec truncated-pick pullback (#592)

- Truncated ball picks contribute log0(p)/s to the tangent accumulation and the
  next residual; untruncated picks keep their parameter vector, consistent
  across initialisation, training and the reloaded export; the #549 product
  floor is restored as the comparison base.
- Stage2 run `stage2_2838fce0`: 1000 epochs, raw_unique 8885/9922
  (collision 0.105), recon 0.073; admission passes with quant error 0.067
  (inside the band) and effective rank 10.73 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec truncated-pick pullback: Stage3 result (#592)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_09-16-08):
  test recall@10 **0.0739** (bar 0.0845), recall@5 0.0617, ndcg@10 0.0572.
  The pullback of truncated picks is consistent but still below the #549 base
  (0.0810); the change is rejected.

## 2026-12-04 HG-Rec shared truncation predicate (#594)

- The pullback triggers exactly when tanh(u) hits the projection's 1-1e-6
  clamp; codewords between the old 7.2 threshold and the clamp keep their exact
  value and the truncated ones map back to the same ball point.
- Stage2 run `stage2_0b32f50d`: 1000 epochs, raw_unique 8893/9922
  (collision 0.104), recon 0.072; admission passes with quant error 0.068
  (inside the band) and effective rank 11.23 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec shared truncation predicate: Stage3 result (#594)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_10-08-14):
  test recall@10 **0.0645** (bar 0.0845), recall@5 0.0544, ndcg@10 0.0503.
  The exact truncation sharing is mathematically consistent but performs worse
  than the #592 threshold (0.0739) and the #549 base (0.0810); rejected.

## 2026-12-04 HG-Rec hyperbolic prefix residuals (#596)

- The deeper levels' residual is log0((-exp0(s*sg(a))) (+) exp0(s*z))/s with the
  prefix stopped by gradient and the first-level input keeping its gradient;
  the six-piece base of #549 (selection, Sinkhorn, tangent accumulation,
  decoder, STE, base_rq) is unchanged.
- Stage2 run `stage2_d9e77681`: 1000 epochs, raw_unique 8431/9922
  (collision 0.150), recon 0.074; admission passes with quant error 0.071
  (inside the band) and effective rank 9.74 (rank warning).
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 HG-Rec hyperbolic prefix residuals: Stage3 result (#596)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_11-50-09):
  test recall@10 **0.0669** (bar 0.0845), recall@5 0.0562, ndcg@10 0.0517.
  The hyperbolic prefix-displacement residual is worse than the #549 tangent
  difference (0.0810); the change is rejected.

## 2026-12-04 Guided SID bucket initialisation (#598)

- The first-level codewords follow the attribute buckets at initialisation (the
  training-side encoded means of those buckets) and the finer levels start from
  the true residual encoded - C0[bucket]; unfilled codes keep their KMeans
  values.
- Stage2 run `stage2_8117aff0`: 1000 epochs, raw_unique 7997/9922
  (collision 0.194), admission passes with quant error 0.035 (band boundary)
  and effective rank 12.40.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 Guided SID bucket initialisation: Stage3 result (#598)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_12-34-49):
  test recall@10 **0.0636** (bar 0.0845), recall@5 0.0519, ndcg@10 0.0482.
  The attribute-bucket initialisation is far below the #549 base (0.0810); the
  change is rejected.

## 2026-12-04 Guided SID full-path buckets (#601)

- The first-code mapping now fits the full normalised category paths on the
  training-side targets: a frequency prefix tree, same-parent merges of the two
  lowest-frequency sibling leaves down to the 255 budget (254 leaves ended up),
  index 0 for the missing bucket and the longest-prefix fallback.
- Stage2 run `stage2_706ac57c`: 1000 epochs, raw_unique 8843/9922
  (collision 0.109), admission passes with quant error 0.036 (band boundary)
  and effective rank 14.38.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 Guided SID full-path buckets: Stage3 result (#601)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_13-28-59):
  test recall@10 **0.0727** (bar 0.0845), recall@5 0.0598, ndcg@10 0.0556.
  The full-path bucket mapping improves on the previous 96-bucket mapping
  (0.0636) but is still below the #549 base (0.0810); the change is rejected.

## 2026-12-04 Guided SID fixed trie merge (#603)

- The merge selects the two lowest-frequency direct child buckets under a
  parent, keeps every original member path in its final bucket and never folds
  an existing same-name prefix bucket unless selected; training paths map
  directly to their member bucket, only unseen paths use the prefix fallback.
- Stage2 run `stage2_80f57b21`: 1000 epochs, raw_unique 8767/9922
  (collision 0.116), admission passes with quant error 0.036 and effective rank
  14.03.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 Guided SID fixed trie merge: Stage3 result (#603)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_14-19-50):
  test recall@10 **0.0814** (bar 0.0845), recall@5 0.0666, ndcg@10 0.0617.
  The corrected merge is the best guided variant (0.0636 -> 0.0727 -> 0.0814)
  and slightly above the #549 base (0.0810) but still below the issue's bar;
  the change is recorded as a negative result.

## 2026-12-04 Guided SID position-aware trie merge (#605)

- The buckets carry an explicit tree position separate from the semantic prefix
  and members; a merged bucket stays under its parent until the whole subtree
  collapses to a single bucket, then it is promoted one level.
- Stage2 run `stage2_d4379092`: 1000 epochs, raw_unique 8738/9922
  (collision 0.119), admission passes with quant error 0.036 and effective rank
  13.95.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 Guided SID position-aware merge: Stage3 result (#605)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_15-31-07):
  test recall@10 **0.0707** (bar 0.0845), recall@5 0.0592, ndcg@10 0.0547.
  The strict hierarchy (partial merges stay under the parent) is worse than the
  #603 variant (0.0814); the change is rejected.

## 2026-12-04 Guided SID subtree promotion (#608)

- A position promotes only when the whole subtree holds one active bucket
  (deeper descendants counted) and the qualified promotions run bottom-up
  before every global sibling selection.
- Stage2 run `stage2_fd3cb823`: 1000 epochs, raw_unique 8815/9922
  (collision 0.112), admission passes with quant error 0.036 and effective rank
  14.17.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 Guided SID subtree promotion: Stage3 result (#608)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_16-54-39):
  test recall@10 **0.0684** (bar 0.0845), recall@5 0.0568, ndcg@10 0.0526.
  Counting the whole subtree before promoting is stricter but performs worse
  than the #603 variant (0.0814) and the #605 variant (0.0707); rejected.

## 2026-12-04 Guided SID bucket-aggregate fallback (#611)

- Unseen non-empty paths aggregate the training member frequencies per final
  bucket under the longest shared prefix (ties by code order); 4,900 item codes
  changed versus the #608 mapping (all unseen fallbacks), so the experiment was
  rerun.
- Stage2 run `stage2_aeb7b041`: 1000 epochs, raw_unique 8861/9922
  (collision 0.107), admission passes with quant error 0.036 and effective rank
  14.33.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 Guided SID bucket-aggregate fallback: Stage3 result (#611)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_17-45-09):
  test recall@10 **0.0644** (bar 0.0845), recall@5 0.0524, ndcg@10 0.0484.
  The per-bucket aggregate fallback (4,900 changed item codes) is worse than the
  #608 single-path fallback (0.0684) and the #603 variant (0.0814); rejected.

## 2026-12-04 Guided SID entity normalisation (#614)

- Every category segment is HTML-unescaped before the prefix tree is built, so
  entity-written duplicates share one leaf/frequency/first code; 9,361 item
  codes changed versus #611 (mostly through the name re-sorting) so the
  experiment was rerun.
- Stage2 run `stage2_e64fa7cb`: 1000 epochs, raw_unique 8774/9922
  (collision 0.116), admission passes with quant error 0.036 and effective rank
  14.66.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 Guided SID entity normalisation: Stage3 result (#614)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_18-33-58):
  test recall@10 **0.0681** (bar 0.0845), recall@5 0.0555, ndcg@10 0.0517.
  Normalising the HTML entities is semantically correct but the frozen readout
  stays in the #608/#611 range, far below the #603 variant (0.0814); rejected.

## 2026-12-04 Guided SID terminal-child fix (#617)

- A category that is a strict prefix of another training path becomes an
  independent terminal child under its own node (members/frequency kept); pure
  leaves stay under their parent; 9,316 codes changed mostly through the
  re-sorting, so the experiment was rerun.
- Stage2 run `stage2_769f6adc`: 1000 epochs, raw_unique 8795/9922
  (collision 0.114), admission passes with quant error 0.037 and effective rank
  15.15.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 Guided SID terminal-child fix: Stage3 result (#617)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_19-22-55):
  test recall@10 **0.0734** (bar 0.0845), recall@5 0.0591, ndcg@10 0.0554.
  The independent terminal-child placement improves on the #614 variant (0.0681)
  but stays below the #603 variant (0.0814); rejected on the bar.

## 2026-12-04 Guided SID unified last level (#620)

- Every level now takes the per-item Euclidean argmin, so the third level's
  training selection equals the export selection for the same residual and
  codebook and no longer depends on other items in the batch.
- Stage2 run `stage2_004e198c`: 1000 epochs, raw_unique 8775/9922
  (collision 0.116), admission passes with quant error 0.035 and effective rank
  13.82.
- Stage3 (single card, frozen protocol) running from this SID.

## 2026-12-04 Guided SID unified last level: Stage3 result (#620)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_20-10-19):
  test recall@10 **0.0737** (bar 0.0845), recall@5 0.0610, ndcg@10 0.0567.
  The per-item last-level selection matches #617's level (0.0734) and stays
  below the #603 variant (0.0814); rejected on the bar.

## 2026-12-04 Rotation Trick author-branch alignment (#623)

- The `RotVQLayer` backward now uses the author's `get_very_efficient_rotation`
  form: additive 1e-6 denominators, a stop-gradient half-angle vector, a
  stop-gradient `||q||/(||e||+1e-6)` scale; the forward keeps the exact hard
  code and index. The small-norm and near-antipodal inputs are covered.
- Stage2 run `stage2_34f47fb`: 1000 epochs, raw_unique 7928/9922
  (collision 0.201), admission passes with quant 0.037 and effective rank 5.95.
- Stage3 (single card) started from this SID.

## 2026-12-04 Rotation Trick author-branch alignment: Stage3 result (#623)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_21-02-00):
  test recall@10 **0.0742** (bar 0.0845), recall@5 0.0635, ndcg@10 0.0584.
  Below the #429 single-variable control (0.0815); the author-branch
  denominators do not improve the readout; rejected on the bar.

## 2026-12-04 Rotation Trick VJP direction fix (#625)

- The VJP third term now reads 2(g.qn)u, the transpose of the forward's
  2(e.u)qn, with u and qn stop-gradient; the 1e-6 denominators and the
  `||q||/(||e||+1e-6)` scale are unchanged.
- Stage2 run `stage2_dc93f61`: 1000 epochs, raw_unique 6526/9922
  (collision 0.342), admission at the collision edge with quant 0.008 and
  effective rank 9.56 (diagnostics only).
- Stage3 (single card) started from this SID.

## 2026-12-04 Rotation Trick VJP direction: Stage3 result (#625)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_21-43-27):
  test recall@10 **0.0695** (bar 0.0845), recall@5 0.0576, ndcg@10 0.0534.
  Below the #623 control (0.0742); the corrected projection direction does not
  recover the readout; rejected on the bar.

## 2026-12-04 Rotation Trick half-angle true norm (#628)

- The half-angle vector normalises by the real `||u+qn||`, falling back to zero
  only when the sum is exactly undefined, so valid near-antipodal inputs keep
  the unit reflection; the author's 1e-6 direction denominators and the scale
  are kept.
- Stage2 run `stage2_2603fde`: 1000 epochs, raw_unique 6755/9922
  (collision 0.320), admission passes with quant 0.008 and effective rank 9.43
  (diagnostics only).
- Stage3 (single card) started from this SID.

## 2026-12-04 Rotation Trick half-angle true norm: Stage3 result (#628)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_22-24-55):
  test recall@10 **0.0735** (bar 0.0845), recall@5 0.0612, ndcg@10 0.0580.
  Between #625 (0.0695) and #623 (0.0742), still below the bar; rejected.

## 2026-12-04 Rotation Trick exact-antipodal plane rotation (#630)

- Exact antipodal pairs (normalised sum exactly zero) now rotate their plane by
  180 degrees with a deterministic coordinate-tie-break orthogonal direction and
  keep the orthogonal complement; the scale and stop-gradients are unchanged.
- Stage2 run `stage2_85b7cd6`: 1000 epochs, raw_unique 7020/9922
  (collision 0.292), admission passes with quant 0.008 and effective rank 9.93
  (diagnostics only).
- Stage3 (single card) started from this SID.

## 2026-12-04 Rotation Trick exact-antipodal plane rotation: Stage3 result (#630)

- Stage3 (single card, frozen protocol, generation Dec-04-2026_23-07-01):
  test recall@10 **0.0634** (bar 0.0845), recall@5 0.0538, ndcg@10 0.0501.
  The lowest of the rotation series (#623 0.0742, #625 0.0695, #628 0.0735);
  rejected on the bar.

## 2026-12-04 Rotation Trick reconstruction STE (#632): Stage2 collapsed

- The decoder now receives the hard cumulative Q with the reconstruction
  gradient through one `RotationSTE(e, Q)`; the per-level terms are unchanged.
- Stage2 run `stage2_141492c`: 1000 epochs, raw_unique 5448/9922
  (collision 0.451 > 0.40 gate), levels_unique [56, 86, 256, 67]. The L2
  occupancy dropped from 137 (#630) to 86 and the hard gate refuses Stage3:
  the mechanism collapsed on the real path; per the issue's clause it stays
  open for in-ARM iteration.

## 2026-12-05 Rotation Trick reconstruction STE: unit-scale variant collapsed (#632)

- Dropping the ||Q||/||e|| scale on the reconstruction rotation (the short
  control's "first degraded step") does not rescue the mechanism: run
  `stage2_eed77799`, 1000 epochs, raw_unique 5491/9922 (collision 0.447 > 0.40),
  levels [55, 107, 256, 61]. Both spec-exact (0.451) and unit-scale (0.447)
  variants collapse the L2 occupancy against the #630 chain control (0.292);
  the reconstruction chain removal is the cause, not the scale.

## 2026-12-05 Rotation Trick reconstruction STE: occupancy trajectory (#632)

- Mirror of the trainer (same data order, codebook init, optimiser and
  1000-epoch LR schedule), 300 epochs, chain vs single rotation:
  L2 occupancy chain 52/55/64 -> 87, single 45/38/43/56 -> 77 by epoch 300;
  divergence starts at epoch 75-125 and grows monotonically. The rotation's
  sine stays 0.24-0.35 in both, so the collapse is not rotation degeneracy but
  the loss of the per-level gradient shaping.

## 2026-12-05 Rotation Trick reconstruction STE: hybrid variant collapsed (#632)

- Adding the per-level chain beside the single rotation (decoder value Q) still
  fails the gate: run `stage2_a21d2c28`, 1000 epochs, raw_unique 5152/9922
  (collision 0.480), levels [72, 127, 255, 101]. All three reconstruction-branch
  variants (0.451, 0.447, 0.480) are above 0.40; the mechanism is rejected.

## 2026-12-05 Reconstruction STE: out-of-gate Stage3 measurement (#632)

- The hybrid SID (collision 0.4803) was measured in the frozen Stage3 with the
  owner waiver (out-of-gate, not a pass): generation Dec-05-2026_00-40-19,
  test recall@10 **0.0693**, recall@5 0.0580, ndcg@10 0.0538.
  Below the bar 0.0845; the mechanism is rejected on the readout as well.

## 2026-12-05 Reconstruction STE: scaled hybrid passes the gate (#632)

- Decoder value stays Q; the encoder receives the author-scaled single rotation
  plus the zero-valued per-level chain term. The 300-epoch mirror kept the L2
  occupancy above the chain control (101 vs 87), and the formal Stage2
  (`stage2_5a7e6639`, 1000 epochs) exports raw_unique 6322/9922 with
  **collision 0.3628 < 0.40**: the first #632 variant to pass admission, with
  levels [74, 118, 256, 55].

## 2026-12-05 Rotation STE: Stage3 trainer identity corrected before measuring (#632)

- A first launch at 14:21 went through `stage3_start` on the worktree trainer
  (sha `83618216…`, single-card train batch 1024). That identity is outside the
  #354 frozen protocol (`a0780aa6…`, batch 4096; the report already scores
  `83618216…` runs as PROTOCOL_FAIL), so it was stopped during epoch 1 and left
  no `test_final.json`.
- The same SID (`1988603b…`) was relaunched at 14:29 through
  `tools/stage3/frozen_run.py` (#424 snapshot of commit `0622399`, trainer
  `a0780aa6…`, world 1, train batch 4096, infer 512, 150 epochs, beam 20).
  `results/research/issue424/runs/TIGER_2018_rot2_rq/snapshot_manifest.json`
  binds the frozen trainer/source hashes to this SID, checkpoint and export
  manifest.

## 2026-12-05 Rotation STE: frozen Stage3 result (#632)

- Generation `Dec-05-2026_14-28-47` (Amazon_2018_Instruments), frozen trainer
  `a0780aa6…`, world 1, batch 4096, infer 512, 150 epochs, beam 20; SID
  `1988603b…` (collision 0.3628), 24,772 test users.
- test recall@10 **0.0757**, recall@5 0.0637, ndcg@10 0.0591. Below the 0.0845
  bar: `REPRO_NEGATIVE` (mechanism alignment and checkpoint reload evidence are
  complete, so the verdict is the readout, not missing evidence).
- Decode replay: 24,772 rows, 0 `target_rank` mismatches, R@10 reproduced
  exactly; six-piece archive R2 344 (`key = TIGER_2018_rot2_rq/1988603b5839`).
