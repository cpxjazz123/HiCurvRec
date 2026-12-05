# Issue #681 run log — GeodesicLossCurvRQ

## C1. Baseline and mechanism

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphm3_geodesicloss_rq`.
- `model/layers.py` sha256 **`54b474eed8f2898fed82683b64012298746a7863cb5620642002849cd2564b4c`**, identical to baseline.
- New loss module `model/geodesic.py`; `c=0.5·tanh(theta)`, `theta=0 => c=0`.
- Graph curvature is absent from the c path.

## C2. Stage2

- Run `stage2_e7af85ccc15b4029a08baa0bcb3a820d`; 4 ranks, 1000 epochs, seed 42.
- `c_init=0`, final `c=0.0712234303`, `R=3.7470420`, `theta=0.1434222`,
  `c_grad_last=0.0077444`; positive/sphere branch called.
- `model/layers.py` frozen; no codebook change.
- SID: collision `0.0447490425`, occupancy `247/255/256`, quant error
  `0.0799`, effective rank `4.665`; `l1_hard_er=16.4665`.
- Layer record:
  `results/stage2_RQ-VAE/TIGER_2018_graphm3_geodesicloss_rq/stage2_metrics/c4d5fd09e146206d935c92b1b80b6c4d115de1b174ab00872de4c8c60aaba11c.json`.

## C3. Stage3

- Generation `Dec-06-2026_02-29-33`; 4 ranks, 150 epochs, seed 42, beam 20.
- **2,178 / 24,772**, `R@10=0.0879218472`.
- Deltas: baseline_ref 2,367 (-189, -0.7630 pp); S(m3) 2,397 (-219);
  #488 2,468 (-290); base_rq 2,093 (+85); R2 163 2,550 (-372); R2 123 2,566 (-388).
- Row swaps: 327 gained, 516 lost, 843/24,772 disagree.
- Decode trace, four shards and `decode_trace_table.csv` present; Stage4
  reproduced the archived recall/ranks.

## C4. Tests / Stage4 / R2

- `50 passed` in `stage2_RQ-VAE/TIGER_2018_graphm3_geodesicloss_rq/tests`.
- `results/research/issue681/mutations.py`: **5/5 mutations detected**.
- `c=0` loss equals the frozen baseline bitwise (test).
- Stage4 `audit_20261205T153836Z`: PASS, archive_ready=true, issues=[].
- R2: **`r2:genrec/365/`**.
