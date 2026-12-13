# Issue #1158 G1–G4 offline admission gates

All four gates are evaluated **before** a v61 Stage-2 launch; no Stage2/SID/Stage3
training is allowed by this tracker.

## G1 - double-prefix freeze (machine-checkable)

For a candidate SID table `candidate` and the authoritative Phase-1 SID
`221404d6...`:

- `candidate[i][0] == phase1[i][0]` for all 9,922 items;
- `candidate[i][1] == phase1[i][1]` for all 9,922 items;
- only column 3 (and its collision extension) may change.

`g1_check.py` is the offline check. A candidate that changes column 2 is rejected
before training. v60g is a control showing the check: its column 2 changed
(5,629 L2 prefixes vs Phase 1), so it would not pass G1.

## G2 - exposure quantification

Report Jaccard similarity of the L1/L2/L3 token distributions between the
candidate and Phase 1. If G1 passes, L1 and L2 Jaccard are exactly `1.0`; the L3
value quantifies the changed exposure. No Stage3 is run for this gate.

## G3 - attribution channel pre-authorization

Any attribution run must authorize a per-query prediction dump before Stage 3.
`GENREC_COUNT_ONLY=1` has no predictions and is therefore permanently
`ATTRIBUTION_UNDERPOWERED` for pure-query half-split; only the merged gate may be
used. This is a pre-launch checkbox, not an after-the-fact explanation.

## G4 - structural trade-off mechanism

The candidate must explain, before training, why the archived 8/8 full runs show
`L3|L2` up and `L1` down. The exact ledger is `results/research/issue1157/LEDGER.json`;
the observed range is `ΔL3|L2=+0.0405..+0.1094` and `Δfull/ΔL1=0.113..0.234`.
An explanation that merely restates the correlation, or is untestable at the
token/assignment level, does not satisfy G4.

## Closure rule

Issue #1158 stays open until a complete G1–G4 hypothesis is submitted. No gate
here authorizes a training run.
