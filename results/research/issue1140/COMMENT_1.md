## v58 single-card Stage2/3 - NEGATIVE

| metric | Phase 1 | v58 | delta |
|---|---:|---:|---:|
| full | 2,136 | **1,708** | -428 |
| L1 | 11,604 | **9,074** | -2,530 |
| L2 | 3,732 | **2,658** | -1,074 |
| L3 | 2,788 | **2,141** | -647 |
| L2\|L1 | 0.3216 | **0.292925** | -0.028675 |
| L3\|L2 | 0.7471 | **0.805493** | +0.058393 |
| recall@10 | 0.086226 | **0.068949** | -0.017277 |

- Primary gate `full > 2,136` **not met**; m3 gate B not opened.
- first-loss: L1 `15,698`, L2 `22,114`, L3 `22,631`.
- Stage2 single card 1000 epochs: collision `0.0460593`; occupancy L1 `253/153`,
  L2 `256/279`, L3 `256/108`; `stage2_changed=0`.
- Stage3 150 epochs count-only, beam 20, deterministic; no Stage4/R2/replay/
  multi-seed/tuning.
- H1 rejected. L3|L2 improved but absolute L3 still fell; L1/L2 deficits dominate.
