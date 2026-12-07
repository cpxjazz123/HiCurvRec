# Issue #801 — MME-SID Stage2 + Stage3

## Fixed identity

- ARM: `stage2_RQ-VAE/reproduce/TIGER_2018_mmesid_rq`
- Candidate commit: `4adcb6f7bd1ed8bfd143d0aaf7674aff6714435c` (source implementation `66b270ec5025dc7bc178368212bd72cceb333c9f`)
- Config: `config/train_config.json` SHA-256 `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- Alignment: `results/research/issue354/mechanism_evidence/TIGER_2018_mmesid_rq/alignment/66b270ec5025dc7bc178368212bd72cceb333c9f__00ed04f4b50e__issue798.json` (`ALIGNED`, 7/7 behaviours)

## Stage2

- Run ID: `stage2_d15cd883bdde4422a3af9a2e88b2d5f9`
- Result: `results/stage2_RQ-VAE/_runs/stage2_d15cd883bdde4422a3af9a2e88b2d5f9/TIGER_2018_mmesid_rq/result`
- 1000 epochs, single-card global batch 4096, seed 42, final-epoch checkpoint.
- Raw three-code unique: `7,822 / 9,922`; collision `0.2116508768393469` (below the 0.40 gate).
- Extended SID: 9,922 unique rows.
- `item_sids.json` SHA-256: `b66112878ebde22ff64c5ca7e30c184a9dd200e020dfb04df15eb8beba43ba4d`
- `sids_for_hgrec.npy` SHA-256: `70511a4677e279951a7470b173f93463eeb4b999050e030c6e15adb48da0a063`
- checkpoint SHA-256: `d4d4e69d4972a4fc57f8aa6b66a8983ebe850ddc1985842b7959ceffbafcc1ac`
- checkpoint reload: `differing_items=0`.
- Layer occupancy: L1 25/256 (max share 0.08285, entropy 4.3594); L2 180/256 (0.04183, 6.7050); L3 242/256 (0.02106, 7.3547).

Stage2 metrics record:
`results/stage2_RQ-VAE/TIGER_2018_mmesid_rq/stage2_metrics/b66112878ebde22ff64c5ca7e30c184a9dd200e020dfb04df15eb8beba43ba4d.json`

## Stage3

- Current `stage3_T5Train/train_HG-Rec.py` (`stage3_trainer_sha256=83618216…`), in-test decode trace (`RECORD_DECODE_TRACE=True`); no replay.
- Generation: `Dec-07-2026_15-10-14`.
- Mode: single visible A100-40GB, world_size=1; current single-card branch uses `BATCH_SIZE=1024` (the issue's old-trainer text says 4096; the deviation is recorded because the repository now requires the current Stage3 trainer and only one 40GB card is visible).
- Result: `test_R@5 = 0.06612304214435653`, `test_R@10 = 0.07815275310834814`,
  `test_NDCG@5 = 0.05852472785700858`, `test_NDCG@10 = 0.06237501706144372`, `n_eval = 24772`.
- Checkpoint SHA-256: `f1b52c29f2d1edce5ce2cf2293ede08add56190a6fcf579a7e33c17bc2e62450`.
- In-test trace: `decode_trace.npz` SHA-256 `8249bd74cb15394f36b2a183c89e11ba787cab528808655c112c1de417a4498c`,
  `rank_mismatches=0`, 24,772 rows.
- `test_R@10 = 0.07815 > 0.065`, passes the experiment acceptance line.

## Stage4 / archive

- R2: `r2:genrec/415/`, six pieces uploaded; ledger `results/research/issue139/r2_ledger.json` entry `415`.
  `decode_trace.npz` has 24,772 rows and `rank_mismatches=0`; no replay.
- Stage4 audit: `FAIL` only on `stage3_config_batch_size` (`batch_size=1024 != 4096` for
  `world_size=1`), report `results/research/stage4/audits/audit_20261207T043610Z.json`.
- Reason: the host exposes one 40GB A100. The current protected Stage3 trainer's single-card branch
  deliberately uses 1024 per process; 4096 was the old-trainer/80GB single-card protocol. The issue's
  old-trainer SHA (`a0780aa6…`) and 4096 batch cannot be used under the current no-replay/current-trainer
  rule, so the batch deviation is recorded rather than hidden. The six pieces are archived, but the
  Stage4 `archive_ready` flag remains false.
- Stage3 artifacts remain at `results/stage3_T5Train/TIGER_2018_mmesid_rq/logs/Amazon_2018_Instruments/Dec-07-2026_15-10-14/`.

## Verdict

Stage2 and Stage3 completed and recorded. The only unresolved archive condition is the single-card
batch mismatch (1024 vs 4096), caused by the current trainer + 40GB host; no code or metric was changed
to mask it. This is the recorded blocker for Stage4/R2 readiness.

