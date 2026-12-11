# Diagnosis - the Phase-1 trigram prior is nearly absent on v26

The prior has 9,478 distinct trigrams, but only **7 of 9,922** v26 trigrams
receive a non-zero count (`prior_nonzero=7`, mean 0.000706, max 1). The prior
therefore rejects only **1** of the 264 v28 proposals; the collision budget
rejects 208 and accepts 55.

The resulting table is **bitwise identical to v29** (`differing_tokens=0`),
whose Stage3 result was already known: full 1,808, R@10 0.0729856, below v26
2,072 and Phase 1 2,136. v31 is not a distinguishable mechanism on this data;
running it would repeat v29, so no run is authorized.
