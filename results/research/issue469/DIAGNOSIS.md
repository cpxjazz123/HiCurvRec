# Issue #469 diagnosis

The current 11-column table cannot distinguish same-parent crowding from a
cross-parent beam intrusion: the npz stores `L*_beam`, but not the correct
parent score, target token logprob,录取线 or sibling count. The trace recorder
therefore must add these scalar fields at decode time; they cannot be recovered
from old tables without forbidden replay. The existing seven tables can only
receive derivable beam slots and target codes, plus a meta sidecar.

The normalization hazard is explicit: `new_scores = top_scores / cur_len`
while `parent_score`/`token_lp` are raw. The implementation records both raw
parent/token fields and a normalized `gap`, with the convention in meta; the
test uses a case where using raw cut and raw parent gives the opposite gap sign.
