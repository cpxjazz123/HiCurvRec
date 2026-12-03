## Issue #537 closed — GyroEncRQ: signed constant curvature at the encoder tail

Frozen protocol, one valid formal run after the export-path defect, 24,772 test rows.

**Mechanism**: only the final encoder projection `128→32` is a 4×32 signed GyroLinear;
`RQLayer` (incl. L3 Sinkhorn), the Euclidean decoder, the rigid linear head and the
full-code Huber are the #488 path. `tau` is calibrated once at the end of epoch 500 and
frozen; the curvature bank is trained at `5·LR`; training, evaluation, audit and SID
export share the same curvature path.

**First-run defect**: the checkpoint did not carry the curvature state, so the frozen
`export_check` re-exported 61 rotated items and `sid_quality` could not read
`encoder.mlp`. Fixed by binding `saved_curvatures` into the encoder module and
`curvature_bank` into the checkpoint; the invalidated run is recorded in `RUN_LOG.md`.

**Stage2** `stage2_13f43a2211474d9faaa2ee1f87dbd60a`: curvatures
-0.2470/-0.2018/-0.2281/-0.2484, tau 0.2521/0.2544/0.2792/0.2348, collision 0.082342,
audit_loss 0.045028, `l1_hard_er` 14.0782; export manifest `differing_items=0`.

**Stage3** `Dec-03-2026_12-33-46`: R@10 **0.09591474245115453** (2,376 hits), R@5
0.07742613. Paired: graphm3 -92, gyrocurv2 -4, r2_163 -174, r2_123 -190.

**Decomposition**: L1/L2/L3/4th = 12,487 / 7,963 / 974 / 972; L2|L1 0.3518,
L3|L2 0.7746 (best of any arm). Curvature in the encoder generator improves the fine
levels but costs 740 L1 first failures and 204 fourth-code failures; net -92.

**Conclusion**: the encoder is the right site for curvature, but the frozen three-code
channel still cannot convert it into a win over graphm3. H1/H2 refuted, H3/H4 supported.

**Stage4** PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T014400Z.json`).
**R2** `r2:genrec/236/` (49 files; 235 was taken concurrently by another upload; ledger
251). Evidence under `results/research/issue537/`.
