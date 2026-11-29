## #303 — freeze + binding verified; the frozen 2018 Stage3 protocol launched on the M2 SID

* SID sha256 **367b0a1e2022e956123e37ce1a4810ccc191ba541b49b2589835ed47f718da0b** — matches the
  issue's requirement; `export_manifest.json` binds it to the checkpoint (sha 6d5c9b35…; same_l1 1.0,
  same_l3 1.0, differing_items 0, rewritten_from_checkpoint true).
* The gate reports collision 0.054626 (< 0.4), quant error 0.0376 (band), effective rank 6.16.
* Protocol verified by `stage3_start`: 150 epochs, seed 42, beam 20, NO_EVAL True, SKIP_TEST False —
  the frozen 2018 Stage3 protocol; launched at the standard single-GPU mode.
* Attribution note: **M1 has no Stage3 run**, so the curvature increment cannot be attributed from
  the M2-vs-native comparison alone (the issue's rule); the native baseline R@10 is the historical
  0.1036.
