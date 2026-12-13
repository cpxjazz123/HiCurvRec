# Issue #1181 checks

| requirement | evidence |
|---|---|
| `_extend_collisions` deterministic and L4 only per `(L1,L2,L3)` group | `tests/test_v63_collision.py` |
| cell lock keeps L1/L2 and four-code uniqueness, G1=0 | synthetic 5,191/9,922 and host Phase-1 tests |
| single-card receipt fields | `tools/stage2_runtime/tests/test_completion_receipt.py`; `service._completion_protocol` |
| exact git SHA in receipt | `service._git_head` |
| target_digest equals target identity, not `T_kappa` | `test_target_digest_matches_identity` |
| historical #1180 receipt conflict documented | `results/research/issue1180/RECEIPT_CORRECTION.md` |
| full suite | `97 passed in 18.34s` |
| training/eval forbidden | not run |
