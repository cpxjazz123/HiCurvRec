# Issue #1209 historical SID gate audit

Offline audit of existing artifacts only. No retraining, no SID remapping, no
historical experiment is re-marked invalid; the table records what the new
hard gate would say about the existing SID rows.

| Arm | Old overall collapse | L1 used/cap (util) | L2 used/cap (util) | L3 used/cap (util) | New gate |
|---|---:|---|---|---|---|
| TIGER | 0.104515 | 117/256 (0.4570) | 205/256 (0.8008) | 256/256 (1.0000) | FAIL |
| Full graph | 0.054928 | 45/256 (0.1758) | 256/256 (1.0000) | 256/256 (1.0000) | FAIL |
| P4 | 0.073070 | 24/256 (0.0938) | 253/256 (0.9883) | 256/256 (1.0000) | FAIL |
| K1,3 | 0.042129 | 28/256 (0.1094) | 255/256 (0.9961) | 256/256 (1.0000) | FAIL |
| C4 | 0.044144 | 34/256 (0.1328) | 256/256 (1.0000) | 256/256 (1.0000) | FAIL |
| Direct uniform fusion | 0.193610 | 3/256 (0.0117) | 249/256 (0.9727) | 256/256 (1.0000) | FAIL |
| Learnable projection uniform fusion | 0.048176 | 52/256 (0.2031) | 256/256 (1.0000) | 256/256 (1.0000) | FAIL |
| Adaptive fusion | 0.022274 | 150/256 (0.5859) | 256/256 (1.0000) | 256/256 (1.0000) | PASS |
| Hyperbolic structure supervision | 0.037795 | 127/256 (0.4961) | 256/256 (1.0000) | 256/256 (1.0000) | FAIL |

Failure reasons:
- **TIGER**: overall collapse 0.104515 (limit < 0.40); layer 1 utilization 117/256=0.4570 is below 0.50 (need at least 128 distinct codes); fix: repair the failing quantisation layers or overall collision without remapping/filtering SID, then re-export and re-run the gate
- **Full graph**: overall collapse 0.054928 (limit < 0.40); layer 1 utilization 45/256=0.1758 is below 0.50 (need at least 128 distinct codes); fix: repair the failing quantisation layers or overall collision without remapping/filtering SID, then re-export and re-run the gate
- **P4**: overall collapse 0.073070 (limit < 0.40); layer 1 utilization 24/256=0.0938 is below 0.50 (need at least 128 distinct codes); fix: repair the failing quantisation layers or overall collision without remapping/filtering SID, then re-export and re-run the gate
- **K1,3**: overall collapse 0.042129 (limit < 0.40); layer 1 utilization 28/256=0.1094 is below 0.50 (need at least 128 distinct codes); fix: repair the failing quantisation layers or overall collision without remapping/filtering SID, then re-export and re-run the gate
- **C4**: overall collapse 0.044144 (limit < 0.40); layer 1 utilization 34/256=0.1328 is below 0.50 (need at least 128 distinct codes); fix: repair the failing quantisation layers or overall collision without remapping/filtering SID, then re-export and re-run the gate
- **Direct uniform fusion**: overall collapse 0.193610 (limit < 0.40); layer 1 utilization 3/256=0.0117 is below 0.50 (need at least 128 distinct codes); fix: repair the failing quantisation layers or overall collision without remapping/filtering SID, then re-export and re-run the gate
- **Learnable projection uniform fusion**: overall collapse 0.048176 (limit < 0.40); layer 1 utilization 52/256=0.2031 is below 0.50 (need at least 128 distinct codes); fix: repair the failing quantisation layers or overall collision without remapping/filtering SID, then re-export and re-run the gate
- **Hyperbolic structure supervision**: overall collapse 0.037795 (limit < 0.40); layer 1 utilization 127/256=0.4961 is below 0.50 (need at least 128 distinct codes); fix: repair the failing quantisation layers or overall collision without remapping/filtering SID, then re-export and re-run the gate
