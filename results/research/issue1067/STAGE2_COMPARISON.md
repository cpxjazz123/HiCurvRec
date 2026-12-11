# Stage2 comparison - v28 vs v26

| metric | v26 | v28 | delta |
|---|---:|---:|---:|
| L1 distinct | 242 | 242 | +0 |
| L1 tokens equal | - | - | 100.0% |
| L2 prefix equal | - | - | 100.0% |
| distinct L2 prefixes | 5945 | 5945 | +0 |
| distinct trigrams | 9467 | 9260 | -207 |
| L3 collision | 0.045858 | 0.066720 | +0.020863 |
| L3 tokens changed | - | 264 | - |

v28 L1 and L2 prefixes are bitwise v26; only 264 L3 tokens changed, as designed.
The collision rise (0.0459 -> 0.0667) is the direct cost of the post-hoc L3 remap; the Stage3 test decides whether it buys recall.
