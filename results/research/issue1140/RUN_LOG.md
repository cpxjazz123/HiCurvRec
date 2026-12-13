# Issue #1140 run log

| step | result |
|---|---|
| Step 0 input/target/model verification | PASS; target gate PASS; model git blobs match lock |
| Stage2 start | `stage2_6090b8f8cc6c47e39ba20f3d31df51e7`; single GPU |
| Stage2 completion | 1000 epochs, 188.829 s train wall; collision 0.0460593 |
| Stage2 evidence | `STAGE2_EVIDENCE.json`, `STAGE2_MANIFEST.sha256` |
| Stage3 start | started, single-gpu, collision gate 0.0461, layer record PASS |
| Stage3 | finished 150/150; full 1,708; count-only |
| Stage2 after Stage3 | manifest all OK; `stage2_changed=0` |
| Decision | NEGATIVE; m3 gate B not opened |
