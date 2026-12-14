# Issue #1192 diagnosis

The prior gates were split across hand-written receipts, a cloud workflow and
tests that only asserted hook text. This allowed four failure modes:

1. a receipt could list a path that was never tracked (phantom path);
2. a `.txt` log and STATUS/REPORT/RUN_LOG could disagree;
3. a candidate test could require a host asset without `skipif`;
4. an export adapter could be added without the shared anti-bypass contract.

The local closure is: one generator owns numeric receipt fields, hooks run the
verifier and a no-host candidate copy, and Stage2 startup checks the export
module. Historical paths are explicit metadata rather than silent omissions.
