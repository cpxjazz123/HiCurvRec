## #314 — frozen; single stop-gradient arm with the #312 curvature control

One arm from #312's curvature protocol with the auxiliary input detached (head trains; encoder,
main branch, curvature weights, labels, activation timing, coefficient, init, seed, data order,
codebook updates, export and Sinkhorn cost unchanged). Control = #312 auxC `stage2_35729a25…`;
no retraining. Pre-registered prediction: no SID collapse (C near the native reference) with the
aux head's held-out L2 Top-1 ≈0.2310; the ablation judges whether the encoder coupling is
necessary, not that stop-gradient improves the SID or real decoding. Checkpoints at epochs
400/500/520/550 + final. Pre-training checks: head gradient nonzero, aux→encoder/codebook gradient
zero, native gradient normal. Post: P/N/C, L1 occupancy, max bucket share, hashes, held-out aux
Top-1 with paired uncertainty; #311 beam effect marked untested.
