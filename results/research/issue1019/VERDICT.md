# Issue #1019 verdict

Five same-target Phase 3 runs completed, one per motif, COUNT_ONLY Stage3.

| motif | hits@10 | Phase 1 | S_single | verdict |
|---|---:|---:|---:|---|
| m3 | 1,822 | 1,778 | 1,808 | POSITIVE |
| ffl | 1,796 | 1,769 | 1,799 | PARTIAL |
| wedge | 1,937 | 1,981 | 2,011 | NEGATIVE |
| m4 | 1,861 | 2,021 | 2,051 | NEGATIVE |
| recip | 1,802 | 2,136 | 2,166 | NEGATIVE |

The kernel is motif-dependent: m3 clears S_single, ffl is between Phase 1 and
S_single, and the other three are below Phase 1. No training repeat, no multi-seed,
no Stage4/R2/replay.
