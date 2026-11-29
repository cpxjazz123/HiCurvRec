## #299 — acceptance frozen; stage-1 gate (paired per-anchor precision) defined; no training yet

Acceptance/gates in `results/research/issue299/RUN_LOG.md`; body sha `935b76050dfa1701…`.

Stage 1: for each early anchor, both selection groups (co-occurrence top-K vs triangle-preferred
within the matched co-occurrence/degree/CN stratum) use the same legal candidate pool and K; the
paired per-anchor precision (the late-window reappearance of the selected pairs) must have a 95 % CI
lower bound > 0 and coverage >= 30 % for the training admission. Stage 2 (only if admitted): the
independent additional branch with the two selection rules; the native path untouched.
