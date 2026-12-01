## Implementation, target, and pre-dispatch evidence

Target (frozen 2018 graph, digest-bound):
- `results/research/issue378/graph_coords.npz`, sha256 `a386926afbe315bf0e41703652218f11011409134f87e124dd69b4e5db9971ef`, content digest `3b77e7b0f69713ef3e20e1c765e85bd29029f043b8b3ed70aa447e03afae219c`.
- 9,922 nodes; 9 isolated; 9,913 valid; coverage 0.999093. Builder `results/research/issue378/build_graph_coords.py`; two builds produced the same target hash. The loader recomputes `coords = (raw - mu)/sd` per valid row (max float32 gap 3.8e-6, tolerance 1e-5) and rejects tampering.
- The first variant of the new arm was copied from `baseline/TIGER_2018_beh_rq`; obsolete behaviour/r48k source and tests were removed so no test targets a deleted function.

Mechanism evidence:
- `tests/`: 29 passed (`python3.9 -m pytest tests -q`), including known-answer G entries, one-step/two-hop, deterministic sign-fixed SVD, target row recomputation, hard-quantized identity, head+encoder nonzero finite gradients, isolated-only zero gradients, aux-off zero loss, target-swap response, and 7 mutation catches (`MUTATIONS.md`).
- `results/research/issue378/MODULE_CHECKS.json`: real model + real batch; head grad 0.01775, encoder grad 0.7656, codebook readout grad 0, isolated head/encoder grads 0, hard-vs-continuous gap 2.58e-3, KMeans(random_state=42) deterministic, occupancy 256/256/256 at random init.
- `check_run_all`: entry PASS (1 epoch, collision 0.036686), behavior_graph NOT_APPLICABLE — the training tree reads a frozen coordinate-vector target, it does not build or read an adjacency; the one-time graph construction lives outside the tree and reads the frozen 2018 graph asset.

Stage2 is being dispatched in the issue-frozen single-card layout (`CUDA_VISIBLE_DEVICES=0`, global batch 4096, seed 42, 1000 epochs).
