# Issue #1107 report — terminate and archive 5/5 campaign

Final audit confirms:

- valid positives: **0/5**;
- m4 latest 1,957 (−64 vs Phase 1);
- recip latest 1,888 (−248 vs Phase 1);
- m3/ffl/wedge not run to a new valid result (Phase 1 values retained);
- v36 2,142 (+6) is a codebook-bias reference and not a valid positive;
- edge-weight, capacity, and pure graph construction are invalidated.

Decision: terminate the campaign.  Any future restart needs a genuinely
different high-level hypothesis, new preregistration, first-stage
implementation, and white-box review.  Documentation only; no training or code
change.
