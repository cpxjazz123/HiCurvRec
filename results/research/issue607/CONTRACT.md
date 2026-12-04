# Issue #607 contract - SepRicciKernelRQ

- Gate A `graphwedge`; gate B `graphm3` only after A.
- Single variable fix: separate `d_-` (negative blocks) for `K_hyp` and `d_+`
  (positive blocks) for `K_sph`; independent Q25/Q50 widths.
- Stage2: 4 ranks, global 4096, 1000 epochs, seed 42.
- Stage3: 150 epochs, seed 42, beam 20, same-run trace.
- Stage4 PASS / `archive_ready=true`; R2 archive.
- A >= 2,481; B >= 2,468.
