## #290 — INFRA_BLOCKED (FROZEN): the formal admission requires the assignment floor, the historical r48k2 quantiser cannot carry it

**Done and verified before the block** (`results/research/issue290/`):
* C1 identity: the R2 upload ≡ git `c268db1f3^` (`train_rqvae.py` d703b0c6…), SID `15011afdc…`,
  ckpt `a05b9223…`, recall@10 0.06476435871098034, #276 entry 115;
* original mechanism: 339,519 pairs, the in-batch contrastive, encoder-only behaviour grad 0.5061
  (codebooks None), one-step encoder delta 0.5509 (w=0.20) vs 0.5024;
* §2 curvature study (pre-registered, temporal isolation): AUC 0.6921, 95 % CI [0.6766, 0.7049],
  both directed patterns HIGHER;
* R01 candidate `TIGER_r48c10_rq` (10 % positive replacement) + contract tests (ratio-0 stream
  bit-identical, legality/determinism/fallback/manifest) + the real-frame manifest (the cell-matched
  replacement covers 42.2 % of the selected pairs; fallback 57.8 %; 9 cells);
* smoke PASS (collision 0.045349, digest `3d7120b3…`).

**The block** (`INFRA_FAULTS.md`, `VERDICT.md`): the formal launch is refused —
`LaunchRefused: immutable source requires an assignment-floor patch; re-admit live source`
(`launcher.py::prepare_floor`, mandatory since **2026-11-19**), and `patch_tree.apply_floor` fails on
the historical quantiser: `UnknownTree: model/layers.py: anchor appears 0 times, expected 1:
from distances import build_distance`. The r48k2 ran **2026-11-11**, before the floor existed. The
issue forbids changing the assignment (C2/C4) and `FROZEN` forbids changing the launcher; both legal
interfaces (frozen/live `prepare_floor`, `apply_floor`) were tried and fail reproducibly.

**Measured floor effect on the frozen reference** (`FLOORED_REFERENCE.json`, same ckpt `a05b9223…`):

| export | P | N | C | moved items |
|---|---|---|---|---|
| plain argmin (historical protocol) | 0.13299326 | 0.00860266 | 0.07133851 | 0 |
| the framework's floor | **0.13245356** | **0.00853370** | **0.07064709** | 239 |

Against the issue's thresholds the floor alone already clears N and C, and P lands **0.00049 below**
the historical P threshold — the acceptance reduces to P with that offset fixed.

**Owner decision required (minimal relaxations)**
* **A** — an Infra Issue extends `patch_tree` to the r48k2-era quantiser; the floored re-export above
  becomes the comparison base; the acceptance targets stay the issue's historical P/N/C.
* **B** — authorize the research tree to carry the framework-equivalent floor guard; same base.
* **C** — re-scope the issue's starting point to the current (already floored) baseline lineage.

Issue stays **OPEN** (`PROGRESS.json`: `INFRA_BLOCKED`).
