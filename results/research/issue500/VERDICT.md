# Issue #500 verdict — reciprocal dyad motif diffusion (`graphrecip`)

## Final numbers (single frozen run, 24,772 test rows)

| metric | value |
|---|---|
| Stage2 run | `stage2_1bb7ebbd6ffb4b2fb1b55251fbffff0a` (4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42) |
| SID sha256 | `01ec58a1f77eb7f205ee1994add79abf6ccf0fa1dd98c1ae90c124e94469a6cb` |
| collision / occupancy | `0.044245` / `250·255·256` |
| SID gate | `allow=true` (quant `0.0702`, effective rank `5.63`, no warnings) |
| Stage3 generation | `Dec-02-2026_22-11-59`, 150/150 epochs, beam 20, seed 42 |
| Stage4 | `PASS`, `archive_ready=true`, `issues=[]` |
| replay | 13/13 PASS |
| R2 | `r2:genrec/206/` (46 files) |
| `test_R@5` / `test_R@10` | `0.068828` / `0.086065` (2,132 hits) |

## Paired differences on the same rows

| reference | R@10 | hit difference | pp difference | candidate-only / reference-only |
|---|---:|---:|---:|---:|
| `base_rq` | 0.084491 | **+39** | **+0.157** | 745 / 706 |
| `graphm3` (triangle) | 0.099629 | −336 | −1.356 | 342 / 678 |
| `graphffl` | 0.093008 | −172 | −0.694 | 366 / 538 |
| R2 163 (`graphcoord`) | 0.102939 | −418 | −1.687 | 356 / 774 |
| R2 123 (`beh_rq`) | 0.103585 | −434 | −1.752 | 510 / 944 |

First failure `L1/L2/L3/full` = `13,612 / 7,040 / 1,197 / 791`; conditional
`L2|L1 = 0.3692`, `L3|L2 = 0.7095`; `l1_hard_er = 19.157`
(`p_pos = 0.10948`, `p_neg = 0.005715`); zero-hit share by level
`L1 0.5495 / L2 0.8337 / L3 0.8820 / full 0.9139`.

## Mechanism intermediates

- forward graph edges 118,942; reciprocal undirected pairs 3,578 (6.02% of
  directed entries); valid nodes 2,052 / masked 7,870 → **coverage 20.68%**;
  target `motif_recip_coords.npz` sha256 `ece35a2f…`.
- SID catalogue: distinct L2 prefixes 6,384, distinct L3 triples 9,483,
  L3 refinement gain 0.8240 bits; prefix entropy `7.625 / 12.353 / 13.177`.

## Hypothesis outcome

| id | statement | status | evidence |
|---|---|---|---|
| H33 | Reciprocal pairs are a strong enough signal to beat `base_rq` clearly | **REFUTED** | only +39 hits (+0.157 pp), no material gain |
| H34 | 20.7% coverage makes the target too sparse to change the global SID | **SUPPORTED** | coverage 20.68%; SID collision 0.0442 close to baseline; R@10 well below closed motifs |
| H35 | Closed/strong motifs (triangle, FFL) dominate reciprocal pairs | **SUPPORTED** | triangle −336, FFL −172 vs candidate |

## Knowledge increment

The motif ordering is now pinned on the weak edge: **mutual-pair** semantics is
the worst performer of the whole motif series (base_rq +0.157 pp only), below
both the closed triangle and the directed FFL. The strongest graph targets are
those whose support covers most of the catalogue; sparsity — not the direction
or strength of individual edges — is what caps the signal. H33 is closed;
future graph-supervision rounds must either raise coverage or explain why a
sparse target should move the global SID at all.
