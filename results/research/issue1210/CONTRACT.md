# Issue #1210 candidate contract — round 01

- Candidate: `TIGER_2018_base_cbkrevive_rq` (independent copy of frozen `baseline/TIGER_2018_base_rq`; baseline untouched).
- Parent: `TIGER_2018_base_rq` immutable run `stage2_44f3b441e874431c920aaeef9c9e64be`.
- Targeted root cause: first-level dead-code lock-in (L1 117/256, L2 205/256; initialization proxy 256/256 each).
- Unique primary mechanism change: periodic **dead-code revival** during training. Every 10 epochs, after the optimizer step and on rank 0, compute current encoder residual assignments over the training item embeddings (9892 train targets), find codebook entries with zero assignments at each level, and replace ONLY those dead vectors with current residual latent vectors of distinct high-frequency training items; broadcast synchronized codebook weights to all DDP ranks. No change to loss, assignment rule, architecture, codebook sizes, data, optimizer, LR schedule, epochs=1000, seed=42, or export.
- Causal pathway: a dead VQ entry has no assignment and thus no straight-through gradient; replacing it with an actual training residual puts it back in the current encoder support, so it can be selected and updated normally (not random ID/hash assignment, not SID remapping).
- Fixed hyperparameters/constants (not tuned): `CODEBOOK_REVIVAL_INTERVAL = 10`, source = train target embeddings, deterministic selection ordered by descending assigned-bucket frequency then item id.
- Immutable conditions: Amazon 2018 Instruments, 3×256 codebooks, dim 32, hidden [512,256,128], beta 0.25, VQ, SK epsilon 0.003/iters 50 (unchanged last-level behavior), seed 42, 1000 epochs, 4-card DDP, frozen config JSON hash unchanged, no behavior graph / motifs / hyperbolic / T5.
- Diagnostics added (do not alter optimization): per-layer init occupancy; per-layer used/dead/entropy/max-bucket logged at existing `EVAL_INTERVAL=50` and at end; final checkpoint/SID hashes and public `issue1209.v1` gate receipt.
- Falsifiable prediction: after training, all three layers use >=128/256 codes (gate PASS), overall collapse <0.4, recon/quantization remain finite and close to baseline; if L1 falls below 128 or revived codes die under genuine training, H1210-1 is refuted.
- Decision rule: first candidate satisfying #1209 gate with intact artifacts/implementation is accepted and the task stops; failed candidate results are retained.
