# Issue #1145 - retrieval-time curvature rerank contract

**Status: `AWAITING_AUTHORIZATION`. Documentation only; no Stage2/Stage3
training, no SID change, no target change, no replay, no candidate export run.**

## Frozen inputs

| item | value |
|---|---|
| graph | `assets/behavior_graph_2018/forward.npz`, SHA `775f99b7...` |
| Phase 1 Stage3 checkpoint | `.../Dec-10-2026_05-53-27/HG_Rec_best.pth`, SHA `e9d01a7f...` |
| Phase 1 SID | `_runs/stage2_e470.../result/item_sids.json`, SHA `221404d6...` |
| Phase 1 test | `.../Dec-10-2026_05-53-27/test_final.json`, n=24,772, full=2,136 |
| beam | 20 |

The machine-readable form is `CONTRACT.json`; `validate_contract.py` checks 28
static invariants and currently reports **PASS** (`CONTRACT_CHECK.json`).

## Ceiling precheck (authorization required)

- One inference-only candidate export with the frozen checkpoint, SID, 24,772
  queries and beam 20.
- The dump is not produced by `GENREC_COUNT_ONLY=1`: COUNT_ONLY intentionally
  suppresses per-query candidates. Use the same beam/generation steps with a
  candidate-dump flag, no optimizer, no epoch, no trace.
- Required pins: `sid_sha256`, `stage3_checkpoint_sha256`,
  `candidate_dump_sha256`.
- Report:
  - `headroom = |{q: target in top-20 and not in top-10}|`;
  - `hits@20`, `recall@20 = hits@20/24,772`.
- Hard gate:
  - `headroom >= 300`;
  - `hits@20 > 2,136`.
- If either fails: close the curvature line and move to the last transition
  (graph-construction input or new representation). If both pass: authorize the
  rerank comparison.

`ceiling_precheck.py` is implemented but refuses to consume a dump while
`AUTHORIZATION.json` is `PENDING`; `--validate-only` currently prints
`AWAITING_AUTHORIZATION` and does not run inference.

## Rerank comparison (only after a ceiling PASS)

- Prior: Borda rank of **signed `F_orth`** over graph neighbours; no `|F|`
  degree proxy, no signed exponential, no scan scalar.
- Combine: `rank(retrieval_score) + rank(prior)` (no scalar fit).
- Controls: no-rerank Phase 1 baseline (2,136) and a degree-matched permutation
  prior with 3 fixed seeds x 200 permutations.
- Pass: `full > 2,136` **and** `full - max_control >= 8` hits **and**
  pooled `p < 0.05` over 600 controls.
- If no significant advantage: close the retrieval-side curvature line.

## Boundaries

- No Stage2/SID/Stage3/Stage4/R2, no target or SID change, no replay, no
  threshold scan, no new training directory.
- The prior is rank/monotone only; the frozen graph and Phase 1 artifacts are
  pinned by SHA.
