# Issue #776 — DIGER (AutoSigmaGumbel) formal Stage2 + Stage3

## Verdict

Completed one formal Stage2 and one frozen Stage3. Stage2 **collapsed** at L1
(10 codewords) with collision `0.595041`; per #776 this is recorded, not retried,
and Stage3 was run with the existing collision waiver.

## Locked identity

| item | value |
|---|---|
| tree | `stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq` |
| source commit | `3867097baee9` |
| evidence commit | `9831bd7c83` |
| config sha256 | `0279bc86ba53…` |
| VQ_TYPE | `diger` |
| reference | DIGER `vq.py@26348733`; alignment evidence from #775 (27/27, ALIGNED) |

## Stage2

| item | value |
|---|---|
| run_id | `stage2_f26fe808ac8b42ee85cf02e2450f4fb2` |
| mode | single-GPU transcription, one visible A100; global batch 4096 |
| epochs | 1000 |
| final loss / recon | `0.00787108` / `0.000208397` |
| sigma final | `0.20194006` (initial 1.0) |
| collision | **0.5950413** (L1/L2/L3 occupancy `10 / 205 / 175`) |
| distinct trigrams / full | `4018 / 9922` |
| SID sha256 | `c98b74b29055c537f4958bb225435fca938216bfa14ccdbffd0ef5e9001c3a71` |
| checkpoint sha256 | `b8ba67bdae3d599052ae7c6dbf820d962d2291d23d884e2841e26c7d1d84ace1` |
| reload | `differing_items = 0` |

The L1 occupancy of 10 is a genuine collapse of this mechanism at this budget;
it is preserved as the experiment result. The Stage2 metrics record is
`results/stage2_RQ-VAE/TIGER_2018_diger_rq/stage2_metrics/c98b74b2…json`.

## Stage3 (frozen protocol)

| item | value |
|---|---|
| generation | `Dec-07-2026_00-42-46` |
| trainer sha256 | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` |
| frozen commit | `06223995cf812874905126f63330a48afaa2933d` |
| world / batch / infer | `1 / 4096 / 512` |
| epochs / seed / beam | `150 / 42 / 20` |
| n_eval | 24,772 |
| **Recall@10** | **0.0722993703** |
| Recall@5 | 0.0642257387 |
| NDCG@10 | 0.0606619049 |
| NDCG@5 | 0.0580821826 |
| Stage3 checkpoint sha256 | `e31719b1e4b7b03771e5bcf80cae637854ce5f61178b8fe4e26e40fc750d702d` |
| collision waiver | Stage2 collision `0.595041` > 0.4, waived by #776 |

The frozen protocol was materialized by `tools/stage3/frozen_run.py` into
`results/research/issue424/runs/TIGER_2018_diger_rq/` with the manifest
`frozen_trainer_sha256 = a0780aa6…` and the protocol constants above. The final
test writes 24,772 per-user predictions and `test_final.json`.

## Postprocessing and audit

The frozen trainer a0780aa6 adds `archive_binding` only when the Stage2 result
already has one; this run started via `frozen_run.py`, not the MCP export gate.
The official `stage3_archive_binding` helper created
`…/result/archive_binding.json` (sha `1272f1a2…`), and the run record received
`archive_binding`, `archive_binding_sha256`, and `stage3_checkpoint_sha256`.
The standalone replay produced `decode_trace.npz` (24,772 rows,
`rank_mismatches = 0`, r10 reproduced); its per-sample arrays were packaged as
the rank0 shard/manifest required by the Stage4 audit. Training and test numbers
were not changed.

Stage4 audit: **PASS**, `archive_ready = true`
(`results/research/stage4/audits/audit_20261206T140851Z.json`).

## Archive

`results/research/issue139/upload_stage3.py` uploaded 51 files to **`r2:genrec/403/`**
(SID, Stage2 source, checkpoint, recall record, decode trace and table). The
upload note records the collision waiver and R@10.

## Commands

```bash
# Stage2
stage2_start source_dir=stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq
# Stage3 (frozen)
tools/stage3/frozen_run.py --variant TIGER_2018_diger_rq \
  --stage2-run stage2_f26fe808ac8b42ee85cf02e2450f4fb2 \
  --sid results/stage2_RQ-VAE/_runs/stage2_f26fe…/TIGER_2018_diger_rq/result/item_sids.json
# trace / audit / archive
results/research/issue139/decode_trace.py TIGER_2018_diger_rq --generation …
results/research/issue776/postprocess_stage3_binding.py
stage4_audit arm=TIGER_2018_diger_rq generation=Dec-07-2026_00-42-46
results/research/issue139/upload_stage3.py TIGER_2018_diger_rq --generation …
```

## Interpretation

This is a single formal measurement, not a threshold claim beyond the issue:
`test_R@10 = 0.0723` is above the repository's current `>0.065` adoption line
but below the original TIGER baseline (`0.1036`). The mechanism alignment is
already `ALIGNED` from #775; the Stage2 collapse is the experiment outcome and
is not retried.
