# Issue #457 contract

- Mode: `BUILD` — the issue explicitly authorizes fixing the target-identity
  production and consumer paths.
- Scope: metrics scripts, the shared target resolver, uploader, Stage4 audit.
- Required: persisted metrics are checked against the candidate declaration;
  upload/audit fail closed; R2 189/190/191 shape is FAIL.
- Forbidden: training, replay, rewriting metrics/SIDs or accepting the old target.
