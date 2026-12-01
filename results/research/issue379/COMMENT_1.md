Completed. The graph-coordinate readout is now persisted as a Stage2-only sidecar and verified from the final checkpoint.

- `graphcoord_head.pth` (sha256 `88d61a48b468081252ef514d8d0bb4c84285ccd380181ae132eaba00d619bf22`) and `graphcoord_head.json` are written after the final RQ-VAE checkpoint; Stage3/SID inference is unchanged.
- Binding: run `stage2_397339a04d674235a5abc8bdffe3caaa`, target digest `3b77e7b0…`, RQ-VAE state-dict sha `e478f8cbb6a8685ce580fc945b408802e671b3414c67383f41fad44afa6a8bc4`; the file-provenance hash is also recorded. Shape/config: 32→32 linear, epoch 1000.
- `results/research/issue378/verify_head.py` freshly loads both files and recomputes the audit on 9,892 training rows: loss 0.13431449 (max diff 1.73e-6) and swap delta 4.576e-05 (diff 0); `HEAD_VERIFY.json` status PASS.
- Evidence: `results/research/issue379/RUN_LOG.md`, `results/research/issue378/HEAD_VERIFY.json`.
