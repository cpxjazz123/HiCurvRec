# Issue #379 — persist the Stage2 graph-coordinate readout

## Acceptance

- Save the trained linear readout as a Stage2-only sidecar without changing the Stage3/SID inference path.
- Bind its SHA-256 to the final RQ-VAE checkpoint, the target digest/sha, and the run id.
- Retain shape/config metadata sufficient to rebuild the head.
- Freshly load the final checkpoint and head and recompute the coordinate loss and target-swap delta.

## Implementation

- `stage2_RQ-VAE/TIGER_2018_graphcoord_rq/train_rqvae.py` writes `graphcoord_head.pth` and
  `graphcoord_head.json` after the final checkpoint: input/output dimensions, epoch, run id, target
  path/sha/digest, RQ-VAE checkpoint path/sha, and the checkpoint **state-dict** sha (the launcher adds
  provenance after the trainer exits, so the state-dict digest is the stable weight binding).
- The sidecar is not read by `get_indices`, the SID export or Stage3.
- `results/research/issue378/verify_head.py` reloads both files and recomputes the audit Huber loss and the
  target-swap delta on the same 9,892 training rows.

## Evidence

- formal run `stage2_397339a04d674235a5abc8bdffe3caaa` (global batch 4096): head sha
  `88d61a48…`, state-dict sha `e478f8cb…`, audit loss 0.13431449, swap delta 4.576e-05.
- `results/research/issue378/HEAD_VERIFY.json`: PASS, max loss diff 1.73e-6, swap delta diff 0.
- SID sha `6b1509f4…` and Stage3 inference unchanged.
