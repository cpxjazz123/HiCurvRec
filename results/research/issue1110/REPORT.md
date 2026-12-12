# Issue #1110 report - stop/review gate

Documentation-only.  The v43 implementation was repaired (Step 0 calibration,
L3-only selection, Step 0 target wiring) and verified by 76 tests and a 4-rank
gloo smoke.  The four-block alignment diagnostic failed: residual blocks do not
map diagonally to calibration blocks, all four correlate most with target block
3, block 2 diagonal correlation is negative, and corresponding subspaces differ
by 42-46 degrees.

Decision: stop the direct mixed-curvature selection direction; v43 is historical
only.  No Stage2/SID/Stage3/Stage4/R2, no replay, no second seed.  Any restart
must propose a specific high-level alignment mechanism and re-enter the first
stage + white-box review.
