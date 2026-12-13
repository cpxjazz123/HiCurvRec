# Issue #1145 report - retrieval-time rerank authorization

**Documentation-only; transition state `AWAITING_AUTHORIZATION`.**

## Deliverables

| item | file |
|---|---|
| machine-readable contract | `CONTRACT.json` |
| static contract validator | `validate_contract.py` / `CONTRACT_CHECK.json` |
| ceiling precheck plan | `CEILING_PRECHECK_PLAN.md` |
| guarded ceiling script | `ceiling_precheck.py` |
| authorization request | `AUTHORIZATION_REQUEST.md` |
| metadata correction note | `METADATA_CORRECTION.md` |

## Pinned baseline

- Phase 1 Stage3 checkpoint `e9d01a7f...`;
- Phase 1 SID `221404d6...`;
- graph `775f99b7...`;
- 24,772 queries; beam 20; full `2,136`; recall@10 `0.0862263846`.

## Ceiling gate (not run)

- `headroom = |{q: target in top-20 and not in top-10}| >= 300`;
- `hits@20 > 2,136`.
- A failure closes the curvature line; a pass opens the rank-based rerank
  comparison.

## Rerank contract (not run)

- Prior: Borda rank of signed `F_orth`; no `|F|`, no signed exponential, no scan.
- Controls: Phase 1 no-rerank and degree-matched permutation (3 seeds x 200).
- Pass: `full > 2,136`, margin >= 8, pooled `p < 0.05`.

## Verification

- `validate_contract.py`: **28 checks, 0 failed**.
- `ceiling_precheck.py --validate-only`: `AWAITING_AUTHORIZATION`, no inference.
- `tests/test_ceiling.py`: **2 passed** (synthetic count logic).
- No Stage2/SID/Stage3/Stage4/R2/replay/training; no target/SID change.
