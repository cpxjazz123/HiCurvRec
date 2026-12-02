# Issue #471 diagnosis

## Observation

The Issue reports two archived runs on the same 24,772 test rows:

| run | used L1 codes | largest code rows | zero-hit codes / rows | >20% hit codes / rows |
|---|---:|---:|---|---|
| R2 163 | 248/256 | 1,362 | 184 / 10,911 | 8 / 3,598 |
| R2 123 | 172/256 | 720 | 69 / 4,930 | 6 / 2,262 |

The R2 163 L2 first-drop count is 8,108; 27.4% of those rows come from the ten
largest L1 codes. The Issue explicitly says this is an association, not a
causal claim: target frequency and item composition are not controlled.

The baseline KMeans initialization on the current 9,892 training items was
recomputed from the candidate tree with the frozen model initialization and
`initialize_tiger_weights` (`results/research/issue471/init_evidence.json`):

| quantity | value |
|---|---:|
| training rows | 9,892 |
| threshold T | 155 |
| overloaded codes | 3 (`82`, `122`, `183`) |
| sizes | 166, 156, 162 |
| largest KMeans cluster | 166 |
| final centers | 256 |
| duplicates | 0 |
| min center distance | 0.002628891140318273 |

The three overloaded induced subgraphs are highly fragmented: their ncut
component cuts have zero cross edges, with 106/109/116 connected components.
The split record therefore reports `partition_mode=components` for these
degenerate graphs; connected hand-built graphs exercise the Fiedler path.

## Competing hypotheses

| ID | Hypothesis | Status | Evidence |
|---|---|---|---|
| H1 | The L1 overloading is a coarse partition problem, not only target frequency | SUPPORTED as a code-level observation | three clusters exceed 4x mean in the exact initialization |
| H2 | Zero-hit L1 codes are entirely explained by target frequency/composition | INCONCLUSIVE | the Issue says no causal control was run; no training claim is made |
| H3 | A normalized-cut split is only a degree split | REFUTED for the connected hand graph | K5+K5 bridge splits 5+5 with cross=1; cutting at degree median would split a clique |
| H4 | The initialization changes the loss or gradient path | REFUTED | `loss_invariance.json`: loss, quantization, coordinate term and gradient norms equal |
| H5 | The zero-structure threshold degrades to baseline KMeans | RESOLVED | `test_centers_are_deterministic_and_zero_path_matches_baseline_kmeans` |
| H6 | Three splits can be represented with exactly 256 unique centers | RESOLVED | `init_evidence.json`: 3 splits, 3 merges, 256 centers, 0 duplicates |
| H7 | The graph-cut mechanism improves Recall/ER | UNTESTED | no training is authorized by this Issue |

## Six pre-training questions (answered for code acceptance)

1. **Problem?** The Issue's target L1 distribution is concentrated: a few large
   codes carry most hits while many codes carry none.
2. **Evidence?** The archived distributions above and the exact current
   initialization: three KMeans memberships exceed `T=155`.
3. **Why this mechanism?** It changes only the starting coarse partition while
   preserving the baseline objective, gradients and assignment rules.
4. **Difference from #456/#460/#463/#465/#466/#467?** Those added L1/L2/L3
   role biases or stratified initialization. This one splits an overfull code
   using the induced frozen training subgraph.
5. **Metric?** Code acceptance: known cuts, deterministic/zero path, center
   count/uniqueness, loss/gradient equality, four-rank DDP and exact metadata.
   Future ER/margin/SID distribution are documented but not executed.
6. **If it fails?** A non-baseline zero path, duplicate centers, or loss
   divergence identifies an implementation error; a normal execution with no
   ER gain is an experimental result, not a reason to change the code.

## Known limitation

This Issue explicitly assigns no analysis, training or report task. No Recall,
collision, ER, margin or Stage3 score is claimed. The candidate remains queued
behind the six earlier graph mechanisms.
