## Issue #545 — owner-directed completion: minimal target-identity extension (BUILD)

The scientific round is finished (Stage3 `2,259` hits, `-209` vs graphm3; `VERDICT.md`). The only
open item is the packaging check: `tools/stage4/target_identity.py` reads the target identity only
from `stage2_RQ-VAE/<arm>/graphcoord.py`, which #545 requires to stay byte-identical to #488, so
the persisted curvdiff identity cannot be represented and both Stage4 and R2 fail closed.

Per the owner's instruction to complete the issue, I am making the minimal backward-compatible
extension: `declared_target` first reads an optional
`stage2_RQ-VAE/<arm>/target_identity.json` sidecar; absent sidecars keep the existing
`graphcoord.py` behavior for every other arm. The #545 sidecar names the already-persisted target
(`sha256 d9d4183b…`, digest `cc57aabf…`, rule `genrec.issue545.motif_tri_curvdiff/1`). No existing
target, metric or source file is rewritten.
