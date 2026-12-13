# Issue #1157 report - v60g valid negative and channel close

## Reclassification

`#1156` is reclassified in the review ledger from
`INVALID_PREFIX_COUNT_FREEZE` to **`NEGATIVE_VALID`**, without editing the
original #1156 evidence.

Why: the final SID token table preserved Phase-1 L1 on **9,922/9,922** items,
with `stage2_changed=0` and `rewritten_from_checkpoint=false`. The `L1=10,410`
statistic is Stage3 **behavioral** first-hop survival, not evidence that the SID
table changed. The gate conflated token identity with generator behavior.

The valid run's full hits are `1,857 <= 2,136`, so the result is a valid negative;
it is not a mechanism positive and it is not an export-invalid run.

## Core falsification: token freeze is not hit freeze

`L2/L3` prefix changes (`L2 prefixes=5,629`, collision `0.075186`) alter the T5
joint sequence and beam-20 ranking even though the L1 token column is frozen:

- behavioral L1: `10,410` (`-1,194`)
- L2|L1: `0.286455` (`-0.035158`)
- L3|L2: `0.796445` (`+0.049393`)
- full: `1,857` (`-279`)

This directly falsifies "frozen L1 codebook/table implies frozen first-hop hits".

## Variant ledger

| variant | full | status |
|---|---:|---|
| v51b | 1,776 | NEGATIVE_VALID |
| v52 | 1,957 | NEGATIVE_VALID |
| v53 | 1,725 | NEGATIVE_VALID |
| v54 | 2,013 | NEGATIVE_VALID |
| v56 | 1,879 | NEGATIVE_VALID |
| v58 | 1,708 | NEGATIVE_VALID |
| v60e | 1,982 | INVALID_EXPORT_REWRITE |
| v60g | 1,857 | NEGATIVE_VALID |
| v57/v59/v59b/v59c | - | STOPPED_FIRST_SEGMENT |

The repeated signature is `L3|L2` up (`+0.029..+0.058`), `L1` down, and full
loss roughly `0.15 x L1` loss (v60g actual ratio `0.234`).

## Closure

The v60 family and current Stage-2 graph-curvature prefix/residual fine-tuning
route are frozen. Reopening requires a new Stage-2 mechanism and, before any
attribution claim, a per-query prediction dump channel; COUNT_ONLY alone is
`ATTRIBUTION_UNDERPOWERED`.

No Stage2/SID/Stage3/Stage4/R2 run was performed in this issue.
