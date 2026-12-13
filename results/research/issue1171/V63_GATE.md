# v63 hypothesis gate (tracker; no training)

A future `v63` proposal must remain **Stage-2 only** and must not use Stage3
rerank, inference postprocessing, replay, multi-seed, or threshold tuning. It
must satisfy:

1. **Causal account of the v62 residual leak**: explain at token level why
   moving only `155/9,922` low-exposure tail L3 target rows still lowered L1 by
   `1,240` under a bitwise-frozen L1/L2 table and the shared T5 vocabulary.
   The explanation must distinguish exposure frequency, shared embeddings,
   decoder coupling, and target-token geometry; a `COUNT_ONLY` attribution claim
   is not sufficient unless a per-query dump was pre-authorized before launch.
2. **Stage-2 structural mechanism**: give explicit equations for the new
   curvature/structure operator, its input, its target/assignment position, and
   a closed normalization with no tuned threshold. It must be neither a
   selection-distance addend nor a Stage3-time operation.
3. **Bitwise OFF path**: zero flow (`eta=0`, all kappa=0/c) must reproduce the
   Phase-1 target and the complete four-code SID by `array_equal`.
4. **Falsifier**: pre-register the Phase-1 single-card gates
   (`L1 >= 11,604`, `full > 2,136`); a lower L1 is `V63_PREFIX_LEAK` regardless
   of L2/L3 gains.
5. **Protocol**: one formal run only; frozen 1000-epoch Stage2, single-card
   `1024×4=4096`, seed 42, no tuning, no Stage4/R2.

The tracker stays open until a written hypothesis passes this gate. No run is
authorized by this document.
