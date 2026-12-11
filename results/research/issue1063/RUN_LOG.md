# Issue #1063 run log — v26 recip pilot

## Mode

`INFRA_MODE = FROZEN`; the issue authorizes one single-card v26 recip pilot only.
No model, frozen target, public runtime, other motif, Stage4/R2, replay or second seed.

## Acceptance checklist

| id | requirement | check |
|---|---|---|
| C1 | v26 tree only; locked 96639aa5a; model 4/4 | tree manifest / git diff |
| C2 | Stage2 single card, 1024×4=4096, 1000 epochs, seed 42 | run config/logs |
| C3 | SID SHA, 3-level collision, occupancy, P/N/C, L1 bias stats, local/long counts | `STAGE2_EVIDENCE.json` |
| C4 | Stage3 single card, 1024, 150 epochs, seed 42, beam 20, same-run trace | `STAGE3_EVIDENCE.json` |
| C5 | test_final L1/L2/L3/full, conditional hits, collision/occupancy | evidence + trace |
| C6 | compare Phase 1 2,136 / L1 11,604; positive only if full > 2,136 and L1 recovers | `VERDICT.md` |
| C7 | negative stops; no other motifs/Stage4/R2/replay/second seed | logs + verdict |

## Start

- HEAD/implementation: `96639aa5a`; candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_v26_l1assign_rq`.
- No pre-run smoke or determinism gate (issue instruction).

## Candidate dispatch failures (fixed before the formal completed Stage2)

1. `stage2_2d384c3d...` failed in `init_codebook` because the L1 wrapper was installed before KMeans and had no batch ids. Fix: install the wrapper only after codebook initialization.
2. `stage2_92971b34...` failed at the periodic epoch-50 export because that `get_indices` call lacked batch ids. Fix: set ids for the periodic evaluation, audit and final export paths.
3. The first Stage3 dispatch was refused because the checkpoint carries L1 wrapper buffers (`context`, `context_valid`) that the frozen export check's base model does not have. Fixed in the tree by a model-side load hook that strips those inference buffers, rebuilds the deterministic context from the canonical graph + frozen Phase1 target, and reproduces the trainer SID exactly. Export check: `same_l1=1.0`, `same_l3=1.0`, `differing_items=0`.
4. Because the completed Stage2 source snapshot predates the export hook, the formal result was rebound (no retraining, no weight change) to `stage2_rebind_62574305873c` with the current source and the same SID (`6257430587...`). This is the existing rebind recovery path; checkpoint and SID bytes (weights/table) are unchanged, provenance was recreated.

## Stage2 (formal, completed)

- Run id: `stage2_7a169845aa734ff5b53e7fd3714c32dc`; rebound run id `stage2_rebind_62574305873c`.
- Config: single card, `batch_size_per_rank=1024`, acceleration 4, global 4096, 1000 epochs, seed 42.
- Target digest `49c1d01c...` (Phase 1 frozen); SID sha256 `6257430587...`.
- Collision 0.04585768998185846; occupancy L1 242/229, L2 254/309, L3 256/97; P/N/C 851/754/8317.
- L1 signal identity: local 138,154; long-range 92,574; context rows 2,052 (Phase 1 target valid rows only); weight range [0.8468979, 1.1956165].

## Stage3

- Started `2026-12-12T...`; variant `TIGER_2018_graphrecip_v26_l1assign_rq`; single GPU, 150 epochs, seed 42, beam 20.
- SID quality: collision 0.0459; quant_error 0.0639; effective rank 5.28 (no warnings).

## Stage2 evidence

- `STAGE2_EVIDENCE.json`: SID `6257430587...`, collision 0.04585768998185846, levels/occupancy, P/N/C 851/754/8317, L1 signal identity, target digest `49c1d01c...`.
- Rebound generation `stage2_rebind_62574305873c`; checkpoint/SID weights and table unchanged.

## Stage3 final

- Finished: `test_final` R@10 `0.0836428225415792`, R@5 `0.07044243500726627`, NDCG@10 `0.06579376241146379`.
- Layer hits: L1 12,290; L2 4,235; L3 2,729; full 2,072.
- Conditional: L2|L1 0.34459; L3|L2 0.64439.
- Trace: 24,772 rows; `rank_mismatches=0`; same-run beam.
- Compared with Phase 1 2,136 / 11,604: full -64 but L1 +686. The positive
  criterion fails at full hits; negative branch executed.
- No other motif, Stage4, R2, replay, second seed, or repeated run.
- Manual SID layer record verified by `record_sid_layers`: PASS.
