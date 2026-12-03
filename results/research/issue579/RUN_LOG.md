# Issue #579 run log

## Mode

`FROZEN`; candidates are copies of the graphcoord baselines with only the
zero-diagonal mechanism, target wiring, arm name and dedicated tests changed.

## Diagnosis

`diagnosis.json`: synthetic K3 diagonal max `0.0`, top `1.25`; real graphm3
diagonal max `0.25` with 7,841 non-zero entries, explicit-zero top-5
`1.482250, 1.256015, 1.25, 1.25, 1.25`; #488 top-5
`1.486512, 1.256488, 1.25, 1.25, 1.25` (max diff `0.00426`).  See
`DIAGNOSIS.md`.

## Targets

| target | sha256 | diagonal max | top-5 |
|---|---|---:|---|
| `graphwedge_riccisigned_v3_coords.npz` | `c41e1cd7…` | 0.0 | `1.471474, 0.788347, …` |
| `graphm3_riccisigned_v3_coords.npz` | `c0b24979…` | 0.0 | `1.484361, 1.256813, …` |

## Tests

- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphm3_riccisigned_v3_rq/tests -q`
  -> **52 passed**.
- `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphwedge_riccisigned_v3_rq/tests -q`
  -> **45 passed, 1 skipped** (wedge tree has no `graphm3`; the real-graphm3
  test is skipped there and runs in the m3 tree).
- Four-rank gloo smoke: both candidates `DDP_OK world=4 loss=1.63077152
  coord=0.00829349`.

## Stage2 — graphwedge

- Run id `stage2_8926de762d48411b8328da35fb27f91a`; four ranks, 1000 epochs.
- collision `0.03658536585365857`; SID sha
  `7877e9123e13802f67ae58e81651499a4587b166402ffe137072b107ff0db098`.
- Stage2 metrics `allow=true`, quant_error `0.1364909508`, effective_rank
  `11.9415649341`.

## Stage3 — graphwedge

- Started `2026-12-04T04:47:57` (UTC+11), pid `1828907`, four-rank T5, 150
  epochs, seed 42, beam 20.

## Stage3 result — graphwedge

- Run `Dec-04-2026_04-31-37`; **2,610 hits**, Recall@10
  `0.10536089132891975`, Recall@5 `0.08416760859034393`.
- Gate A **PASS** (+129 vs 2,481; +37 vs #572, +79 vs #576, +60 vs R2 163).
- Stage4 `PASS` (`audit_20261203T174035Z`); R2 `r2:genrec/270/`.
- Analysis: `stage3_analysis.json`.

## Stage2 — graphm3

- Run id `stage2_ab49e0c310c44dd18ba417295c6de440`; collision
  `0.07800846603507361`; SID sha
  `87b70ba6cbe9e81613e7fb058644d1935ea8a9ce23d750abd61f8cf5404513c6`.
- Stage2 metrics `allow=true`, quant_error `0.0605892619`, effective_rank
  `4.2788161170`.

## Stage3 result — graphm3

- Run `Dec-04-2026_04-46-16`; **2,366 hits**, Recall@10
  `0.09551106087518166`, Recall@5 `0.07867753915711287`.
- Gate B **FAIL** (−102 vs 2,468; +79 vs #572, −1 vs #576).
- Stage4 `PASS` (`audit_20261203T175411Z`); R2 `r2:genrec/271/`.
- Analysis: `stage3_analysis_m3.json`.

## Final state

- Gate A PASS 2,610; gate B FAIL 2,366.
- Both Stage4 PASS, `archive_ready=true`, `issues=[]`.
- No retry, seed, ablation, or reference retraining.
