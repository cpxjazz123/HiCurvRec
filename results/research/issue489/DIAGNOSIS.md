# Issue #489 diagnosis

## Observation

Two consecutive training-time interventions that pushed structural targets into a
*new codebook gradient destination* failed on the same data:

| candidate | intervention | R@10 | L1 occupancy | L2 first failures |
|---|---|---:|---:|---:|
| R2 163 `graphcoord` | plain diffusion on `q1+q2+q3` | `0.10293880187308252` | 247–250/256 | 8,108 |
| #482 `graphfrag` | L1 dual fragmentation readout | `0.0988616180` | 247/256 | 8,364 |
| #485 `graphsq` | L2 dual 4-ring readout | `0.08473276279670595` | 72/256 | 11,341 |

The common factor in the two failures is not "structural supervision is useless":
#485 measured a strong target alignment at L2 (between-code variance 0.289 →
0.946).  The failures coincide with new gradients entering code-identity paths and
with occupancy drift.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | The failure class comes from routing new gradients into codebook identity, not from the structural targets. | #482/#485 both lose recall while #485's target alignment succeeds | SUPPORTED (observational) |
| H2 | Coarse (L1) and fine (L2) depths want different geometry; a single 32-d diffusion target mixes them. | the issue's design premise; no direct measurement yet | UNTESTED |
| H3 | Two 16-d STE-read targets can beat the content baseline without moving occupancy. | not trained yet | UNTESTED |
| H4 | Each half-target has too few valid nodes to train (triangle 79.1% coverage, square 98.3%). | `graphhier_stats.json` | PARTIAL (triangle coverage is 7,852/9,922) |
| H5 | The square motif (398,562 pairs, top-50 per row) reproduces the plain diffusion geometry and adds nothing. | not measured | UNTESTED |

## Root-cause evidence used

- `results/research/issue485/VERDICT.md` §4: the L2 readout reached the hard code
  (0.289 → 0.946 between-code variance) yet lost 3,233 L2 first failures and 1.82 pp.
- `results/research/issue485/stage3_analysis.json`: the L1 book collapsed to 72
  codes with max bucket 5,217; conditional `L3|L2` fell 0.761 → 0.254.
- `results/research/issue482/VERDICT.md`: the L1 dual route lost 0.41 pp while
  improving L1 first failures, i.e. a routing/occupancy effect again.
- `results/research/issue489/graphhier_stats.json`: motif coverage and edge counts.

## Six pre-training answers

1. **Specific problem**: separate the two depths' geometry inside the *existing*
   STE readout instead of adding a new codebook-gradient destination.
2. **Evidence**: #482 and #485 both lose recall; #485 shows the target itself
   worked, so the loss is in routing/allocation.
3. **Mechanism action**: two heads read `q1` and `q1+q2`; the codebooks see only
   the quantization loss; each head has its own 16-d motif geometry, so the coarse
   book is not asked to encode fine parallel-replacement structure and vice versa.
4. **Substantive difference**: no per-code scalar regression, no hard-code dual
   vector, no L1/L2 codebook gradient; the only training-path change is the two
   readouts and their targets.
5. **Resolution metric**: Stage3 `test_R@10` against `base_rq`, R2 163 and R2 123,
   plus the L1/L2/L3 decomposition, conditional survival, occupancy and both
   audit losses.
6. **Knowledge if negative**: distinguishes "mixed geometry is the problem" from
   "any extra structural readout costs recall", and shows whether separating
   depths preserves occupancy.

## What remains uncertain

Whether the triangle target's 79.1% coverage leaves the L1 head under-trained, and
whether the de-chorded square motif is informative enough to move L2 at all.  Both
are measured by the audit losses and by the L1/L2 conditional survival; a null
result must report which of the two halves failed.
