# Issue #599 diagnosis — relational loss collapse

The direct relational KL term is finite and its unit tests pass, but the actual Stage2 trajectory
drives `latent_block_rms` down and all three codebooks to one code. The first failure appears after
the graph-weight ramp; the collapsed SID cannot pass the mandatory Stage3 gate. This is an
implementation/mechanism instability, not a valid negative result. Next step is to isolate the
gradient path through the scale normalization and the relational KL on a real batch before another
formal run; no SID/Stage3 evidence exists for this issue.
