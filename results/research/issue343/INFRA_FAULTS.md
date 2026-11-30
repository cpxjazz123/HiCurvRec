# Issue #343 — INFRA_FAULTS (FROZEN)

## F1: the baseline-inherited `tests/test_r48k_geometry.py` fails

- The candidate tree (`TIGER_2018_midpt75_rq`, copied from the frozen baseline) carries the
  baseline's geometry tests. Three of them fail:
  - `test_kappa_one_agrees_with_the_frozen_contract`: `FileNotFoundError` on
    `stage2_RQ-VAE/TIGER_mixed_rq/model/poincare_contract.py` — the test hard-codes a sibling tree
    that CLAUDE §90 / skill §1.0a archived under `_archive/`; the same test fails in the frozen
    baseline tree itself (verified: `baseline/TIGER_2018_beh_rq/tests/test_r48k_geometry.py`
    2 failed / 5 passed with the same errors).
  - `test_the_table_loads_through_the_markers_and_lookup_works`: `1.3177 < 0.15` assertion — also
    pre-existing in the frozen baseline.
- Impact: none on the #343 mechanism. The acceptance-relevant tests are the midpoint suite (12),
  the mutation suite (6) and the new behavior-weight tests (2), all passing; the machine admission
  is `check_entry` (the real one-epoch entry) and `check_graph` (N/A).
- Tried: re-running the baseline's own copy (read-only) reproduces the failures, proving they
  predate #343. No public framework file was modified (FROZEN).

## F2 (observation, not a fault): the torch.compile cache is only partly reused across runs

- The trainer sets `TORCHINDUCTOR_CACHE_DIR=<repo>/results/research/torch_compile_cache/inductor`
  and `TRITON_CACHE_DIR=<repo>/results/research/torch_compile_cache/triton`
  (`stage3_T5Train/train_HG-Rec.py:97-104`).
- Persisted: the triton kernel cache (771 MB, `triton/` mtimes 2026-11-30 16:20, written by the
  #342 run; the #343 launch reuses it).
- Missing: the `inductor/` FX-graph cache directory never appears on disk, so the graph-level
  compilation (tracing/lowering + guards, torch 2.13.0+cu130) repeats once per launch; the
  measured pre-epoch time is ~1.5 min (launch 16:48:30 → first epoch ~16:50), not a cold 5 min.
- Impact on #343: none beyond the fixed ~1.5 min launch overhead; the per-epoch cost is unchanged.
  Recorded only (FROZEN: the Stage3 entry is public infra and is not modified).

## F2 fix (owner instruction 2026-11-30): the compile caches are now pinned before the inductor import

Root cause: `torch._inductor.codecache.cache_dir()` pins `TORCHINDUCTOR_CACHE_DIR` at its first
import; the project imports inside `train_HG-Rec.py` pull `torch._inductor` in **before** the file's
old env block (line ~97), so every `os.environ.setdefault` there was a no-op and the runs silently
used `$TMPDIR/torchinductor_<user>` (3.3 GB under `/home/wlia0047/ar57_scratch/wenyu/tmp`), not the
intended `results/research/torch_compile_cache`.

Fix (the owner's direct request; FROZEN otherwise): the three env pins (inductor/triton/FX graph
cache) moved to the top of `stage3_T5Train/train_HG-Rec.py`, before numpy/torch and the project
imports. Verification:
- after the trainer's module import, `os.environ["TORCHINDUCTOR_CACHE_DIR"]` =
  `<repo>/results/research/torch_compile_cache/inductor` and the dir is created;
- `results/research/issue343/cachetest/trainer_compile_probe.py` (run twice): the `fxgraph/` entries
  persist (228 K) and the second process reuses them (first-call 4.6 s → 3.7 s on a tiny graph; the
  Stage3 graph benefits more);
- no training constants, protocol, data, or model code changed (the diff is env-only).
