# Issue #454 contract

- Mode: `BUILD` — the issue explicitly authorizes a contract fix in the shared
  merge/audit path.
- Scope: raw/token SID codec shared by Stage3 export, `decode_trace`, merge, audit.
- Required: additive `+1` at the Stage3 export boundary, a shared codec,
  acceptance of existing raw-zero predictions, and explicit receipts.
- Forbidden: rewriting old `predictions/*.jsonl`, changing frozen Stage3
  hyperparameters, or dropping old archives.
