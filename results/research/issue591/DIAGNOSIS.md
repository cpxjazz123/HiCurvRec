# Issue #591 diagnosis

- `#589` root cause 1: `graphm3` zero-diagonal target spectrum is dominated by small disconnected components;
  the `#579` zero-diagonal raw top10 already contains giant-component smooth modes, but sparse fragments inject
  high-frequency Perron spikes into the rank-32 window.
- `#589` root cause 2: the dual-head/triple-consistency branch is a dead branch under the frozen STE. Its removal
  is mandatory, not a mechanism swap; `head_local` remains the only score path.
- Competing explanations for the `?门 B` gap: (a) component hijacking (addressed here), (b) frozen code
  assignment cannot use target spectral geometry, (c) imbalance collapses L2 to few codes.
- Status after this round is recorded in `HYPOTHESES.json` and `VERDICT.md`.
