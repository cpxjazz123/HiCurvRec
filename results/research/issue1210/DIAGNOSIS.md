# Issue #1210 diagnosis — TIGER codebook utilization collapse

## Scope / infra mode

- Issue: #1210, **INFRA_MODE = FROZEN** (research candidate tree + prompt update explicitly required by issue; no public runtime/asset/receipt changes).
- Scope: unsuper­vised original TIGER (`TIGER_2018_base_rq`) on Amazon 2018 Instruments only; no behavior graph/motif/hyperbolic supervision; no Stage4 T5 training.

## Frozen baseline facts (reproduced from immutable artifacts)

- Immutable run: `stage2_44f3b441e874431c920aaeef9c9e64be` / `TIGER_2018_base_rq`.
- Config hash: `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`.
  `EPOCHS=1000`, 3×256 codebooks, codebook dim 32, VQ, beta 0.25, seed 42, 4-rank DDP batch 4096/rank.
- SID hash: `779dc3014aaa6422f51802f75305a390095edb5c19d8bb7a61e41e307adf1092`.
- Checkpoint hash: `fa8336f8c648208272939b907e3b26f2ac6b610db2bbee963787d849cf242091`.
- Official overall collapse: `0.1045152187 < 0.4` (passes overall threshold).
- Final per-layer usage from frozen checkpoint (see `BASELINE_DIAGNOSIS.json`):
  - L1: `117/256 = 45.70%` (dead 139, max bucket 348, entropy 6.4608 bits) — **fails >=128**.
  - L2: `205/256 = 80.08%` (dead 51, max bucket 273, entropy 6.9962 bits).
  - L3: `256/256 = 100%` (dead 0, max bucket 91, entropy 7.9583 bits).
- Deterministic CPU seed-42 KMeans initialization proxy (same code/config): L1/L2/L3 all `256/256` used (max buckets 166/170/296). Thus the collapse happens during training, not at initialization. The historical trainer logged only overall collision every 50 epochs, not per-layer epoch occupancy; the new candidate will log per-layer epoch diagnostics explicitly.
- Final quantization diagnostics: recon MSE `0.00010676`; code norms L1 mean 0.1343 / range 0.0502–0.4178, residual norm mean 0.1416 / max 0.5503, selected-code distance mean 0.00296; L1 nearest code distance mean equals selected distance (argmin), and 139 entries have zero assignments.

## Observed phenomenon vs root-cause hypotheses

**Phenomenon**: first-level codebook occupancy falls from 256/256 at initialization to 117/256 after 1000 epochs while reconstruction loss decreases and overall collision stays below 0.4.

**H1 (primary): dead-code lock-in under residual distribution drift**
Once a codebook entry receives no assignments, straight-through VQ / codebook MSE provides no gradient to move it back into the encoder output support. As encoder residuals drift during the learning-rate schedule, more entries become permanently inactive; periodic data-driven revival of dead entries (copying current residual latents from distinct high-frequency training items, with all ranks synchronized) should reactivate them and keep L1/L2 occupancy above 128/256 without changing the objective or assignment rule.

**H0 (null/trivial): intrinsic content geometry requires fewer than 128 L1 codes**
If the learned item content clusters genuinely occupy <128 L1 regions, revived codes will immediately die again under subsequent training or require reconstruction/quantization degradation; then revival cannot satisfy the gate with genuine VQ.

**H2 (competing mechanism): loss/codebook gradient imbalance**
If collapse is driven mainly by beta/commitment/codebook gradients rather than dead-code entrapment, a fixed codebook utilization/commitment change would be needed; we first test H1 because it leaves the frozen objective and assignment semantics untouched and directly addresses the observed dead-code state.

## Low-cost validation before training

- Baseline checkpoint analysis above is offline (no retraining): confirms 139 dead L1 entries and 51 dead L2 entries; initialization proxy has zero dead entries.
- Candidate mechanism unit test will construct a collapsed synthetic RQVAE, apply dead-code revival, and verify dead codes are replaced by actual residual vectors (not random IDs) and become assigned, while already-used codes are untouched.

## Six pre-training answers

1. **Problem**: final L1 occupancy is 117/256 (<128 required by #1209), with L2 also 205/256.
2. **Evidence**: frozen checkpoint layer occupancy + baseline training curve + initialization proxy in `BASELINE_DIAGNOSIS.json`; baseline overall collapse 0.1045 shows only layer occupancy fails.
3. **Why mechanism targets cause**: dead codes receive no assignment gradient; reinitializing them from current residual latents of distinct training items places them back in the encoder support and allows normal VQ updates to continue.
4. **Difference from previous failed attempts**: no prior TIGER candidate in issue1210; this modifies only codebook dead-entry maintenance, keeping 3×256, data, embedding, loss, optimizer, epoch budget and deterministic protocol fixed.
5. **Success criteria**: `issue1209.v1` gate PASS (overall collapse <0.4; all layers >=128/256), real training/export, checkpoint/SID hashes and receipt recorded; reconstruction/quantization remain finite and comparable to baseline (no degradation).
6. **Knowledge if it fails**: distinguishes dead-code lock-in from intrinsic cluster-count limitation / loss-gradient imbalance; if revived codes die again, next round would target coding gradient/usage regularization rather than repeating revival without evidence.
