# Issue #1210 final report — TIGER codebook quality gate pass

## Outcome

First real candidate `TIGER_2018_base_cbkrevive_rq` passed the #1209 public hard gate:

| Metric | Frozen TIGER baseline | Candidate |
|---|---:|---:|
| Overall SID collapse | 0.104515 | **0.069240** |
| L1 used / 256 | 117 (45.70%) | **256 (100%)** |
| L2 used / 256 | 205 (80.08%) | **256 (100%)** |
| L3 used / 256 | 256 (100%) | **256 (100%)** |
| Gate (`issue1209.v1`) | FAIL (L1 <128) | **PASS** |
| Final recon MSE | 0.00010668 | 0.00010084 |
| Quantization error (diagnostic) | 0.028009 warning | 0.030933 warning |
| Effective rank (diagnostic) | 8.574 warning | 9.983 warning |
| SID SHA256 | `779dc301...` | `1c5934c7...` |
| Checkpoint SHA256 | `fa8336f8...` | `2b1bcf6b...` |

- Candidate run: `stage2_743726368eee4d12ae8b91ad04f1c965` (4-card DDP, 1000 epochs, seed 42, 3×256 codebooks, dim 32, batch 4096/rank, config JSON identical to frozen baseline).
- Formal SID: `results/research/issue1210/final_item_sids.json`; original immutable artifact in `results/stage2_RQ-VAE/_runs/stage2_743726368eee4d12ae8b91ad04f1c965/TIGER_2018_base_cbkrevive_rq/result/`.
- Official gate receipt: `results/research/issue1210/gate_receipt.json` (original `results/stage2_RQ-VAE/TIGER_2018_base_cbkrevive_rq/sid_quality_gate/...json`), `allow=true`, `final_status=PASS`.

## Root cause and mechanism

Baseline final checkpoint had L1 117/256 and L2 205/256 while deterministic seed-42 KMeans initialization used 256/256 at all layers; 139 L1 and 51 L2 entries were dead after training. H1210-1 (dead-code lock-in) was supported: entries with zero assignments receive no straight-through gradient and cannot re-enter encoder support.

Candidate mechanism: every 10 epochs, rank 0 computes current training residual assignments for the 9892 train-target embeddings, identifies zero-assignment codebook entries per level, and replaces only those entries with current residual latents of distinct high-frequency training items with nonzero residual; synchronized codebooks are broadcast to all 4 DDP ranks. No assignment rule, loss, architecture, config, LR schedule, data, optimizer or export change. The candidate tree contains no behavior graph/motif/hyperbolic supervision.

Occupancy dynamics (`CANDIDATE_DIAGNOSIS.json`):
- Epoch 0 initialization: [256, 256, 256].
- First revival epoch 10: before [69, 231, 238] → after [223, 256, 256].
- Epoch 50: before [109, 97, 253] → after [256, 236, 256]; eval used [256,236,256], collision 0.3305.
- Epoch 100: [256,256,256], collision 0.0382.
- Epoch 200: [256,256,256], collision 0.0302; epoch 210+ no dead codes at any scheduled revival.
- Epoch 1000 final: [256,256,256], overall collision 0.069240, recon 0.00010084, loss finite.
- Final entropy/max bucket: L1 7.7338 bits / 142; L2 7.2943 / 278; L3 7.9504 / 110 (baseline L1 6.4608 / 348, L2 6.9962 / 273, L3 7.9583 / 91).

Diagnostic warnings: quant_error below old band 0.035 and effective_rank above old 8 are **not hard gates**; baseline already had both warnings and the candidate recon improved. No implementation degradation observed.

## Prompt update (must-deliver)

- Real dynamic prompt: `.omp/motifgraphsid-iteration-prompt.md` (read on every `buildPrompt` by `.omp/extensions/motifgraphsid-iteration.ts`; no scheduler code changed).
- Before sha256 `56823d51...` archived at `prompt_before.md`; after sha256 `4f3df5de...`; record in `PROMPT_UPDATE.json`.
- Test `tools/research/tests/test_issue1210_prompt.py` passed 3/3. The new prompt was actually used to execute this round's closed-loop research.
- Loop state is stopped after this accepted candidate (issue contract: stop after first pass; Stage4 T5 is not part of this issue).

## Reproducibility / verification

- Unit tests: `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_base_cbkrevive_rq/tests/test_codebook_revival.py -q` → 3 passed.
- Pre-push local gates: 34 gate tests + 3 candidate no-host tests passed.
- Public infra fingerprint: `INFRA_BEFORE.sha256` == `INFRA_AFTER.sha256`.
- Gate comparison JSON: `GATE_COMPARISON.json` (baseline FAIL vs candidate PASS).
- No Stage4 T5 was launched; no other experiment group was trained; frozen baseline untouched.
