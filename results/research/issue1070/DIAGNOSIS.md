# Diagnosis - why training-time L3 usage, not another token remap

v28 and v29 both post-processed hard SID tokens; both lost L1/L2 beam survival
even when collision was held at v26. v30 never changes exported tokens after
training. It changes only the **L3 codebook** through a usage-entropy objective
whose input is detached, so the L1/L2 paths cannot receive its gradient.

The v26 L3 usage is already close to uniform (entropy 5.5236 / 5.5452,
normalized 0.9961; max bucket 97), so this issue's job is to implement the
mechanism and prove isolation, not to claim an expected gain.
