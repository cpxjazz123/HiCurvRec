# Issue #290 — INFRA_FAULTS (FROZEN)

## F1 — the formal Stage2 admission requires the assignment floor; the historical r48k2 quantiser cannot carry it

**Failure 1 (the formal launch)**: `stage2_start TIGER_r48c10_rq` → smoke **PASS** (the live-tree
1-epoch entry, collision 0.045349), then the frozen launch refused; `stage2_status`:
```
refused: "ValueError: four ranks did not write this run's metrics within 420 s: "
run_log: Traceback ... tools/research/stage2/launcher.py line 148, in launch
          installed = prepare_floor(entry.parent, frozen=frozen)
        ... line 109, in prepare_floor
          raise LaunchRefused("immutable source requires an assignment-floor patch; re-admit live source")
```
**Failure 2 (the repair interface)**: `patch_tree.apply_floor` on a copy of the candidate tree:
```
UnknownTree: model/layers.py: anchor appears 0 times, expected 1: from distances import build_distance
```
The historical r48k2's `model/layers.py` predates the current baseline's quantiser anchors; the
floor's migration cannot be applied, and the frozen check (`_migrate`, `_already_patched`, the
installed `assignment_floor.py`, the floor constant, the unguarded sites) cannot pass.

**Affected step**: the formal 3000-epoch Stage2 runs — no candidate of this issue can be started
through `stage2_start`/`launcher.launch`. The smoke (the direct live-tree run) works.

**Attempted existing interfaces**: `stage2_start` (twice: the missing `SINGLE_GPU_ENV` declaration —
fixed in the research tree; then the floor refusal); `launcher.prepare_floor(frozen=True)` (the
frozen check); `patch_tree.apply_floor` (the live repair). None can admit the historical quantiser.

**Why not fixed here**: under `INFRA_MODE=FROZEN` the launcher/`patch_tree` are public infrastructure;
the issue forbids changing the assignment ("保持原始r48k2架构…原有Loss形式、梯度路径…不变" and
"仅改变选样策略或替换比例"). Porting the floor into the research tree is a mechanism change that the
C2/C4 forbid without the owner's authorization, and the floor's own contract places the guard in the
framework, not in the candidate.

**The floor's materiality on the reference (measured, `FLOORED_REFERENCE.json`)**: the frozen r48k2
checkpoint (`a05b9223…`) re-exported from the *same* weights:

| export | P | N | C | moves (L1/L2/L3) | used codes |
|---|---|---|---|---|---|
| plain argmin (the historical protocol) | 0.13299326241752119 | 0.008602659877180549 | 0.0713385122219059 | 0/0/0 | 124/133/256 |
| the framework's assignment floor | 0.13245355942826303 | 0.008533701499366496 | 0.07064708992557045 | 132/107/0 | 256/256/256 |

The floor's export repair moves 239 items (132 + 107 + 0): **P −0.00054, N −0.000069, C −0.00069**
(relative to the plain argmin of the same checkpoint); against the issue's historical thresholds
(P 0.13294103309598007, N 0.008601498927791409, C 0.0712978403221215) the floor alone already clears
N and C, while P starts 0.00049 *below* the historical threshold — the floor is not inert, and it
moves the acceptance's difficulty entirely onto P.

**Minimal relaxations (owner decision required)**
* **A** — an Infra Issue extends `patch_tree` to the r48k2-era quantiser (`model/layers.py` without the
  `distances` import): the floor installs; the comparison base becomes the floored re-export of the
  frozen checkpoint (measured here).
* **B** — the owner authorizes the research tree to carry the equivalent floor guard (implemented from
  `tools/research/stage2/anticollapse/floor.py`); the mechanism deviation is recorded and the same
  floored reference applies.
* **C** — the owner re-scopes the issue's starting point to the current (floored) baseline lineage,
  where the admission already passes.
