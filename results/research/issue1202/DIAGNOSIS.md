# Issue #1202 diagnosis

## Observed

`#1201` globally removed every support undirected key from construction.  That
made `filtered ∩ support` empty by construction, so `k=0` and groups 1/2/3
collapsed to identical graphs/targets.

## Root cause

The previous fix confused an **event** (a held-out row transition) with a
**global undirected key**.  An earlier occurrence of the same key is valid
history and must remain available.  Construction already excludes support and
evaluation rows by taking `group.iloc[:-2]`; evaluation pairs that collide with
construction should be removed from the evaluation set, not from construction.

## Evidence

- `build_issue1196.txt` records construction 74,565 edges, support overlap
  2,104, evaluation overlap 1,482, k=7.
- `groups_stats.json` records group1 68,920 / group2 68,927 / group3 68,927 and
  distinct target SHAs.
- `pytest_full.txt` includes `build_payload` entry tests and the host assertions.
