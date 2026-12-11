# v30 Stage2 comparison

| metric | v26 | v30 | delta |
|---|---:|---:|---:|
| L1 unique | 242 | 249 | +7 |
| L2 unique | 254 | 254 | 0 |
| distinct trigrams | 9,467 | 9492 | +25 |
| L3 collision | 0.0458577 | 0.0433380 | -0.0025197 |
| L3 max bucket | 97 | 64 | -33 |
| L3 entropy (norm) | 0.99610 | 0.99716 | +0.00106 |

The L3 usage term reduced max bucket 97 -> 64 and collision 0.04586 -> 0.04334.
`model/*.py` is unchanged, but v30 is a fresh 1000-epoch run (the term is active),
so its L1/L2 table is not expected to be bitwise v26.
