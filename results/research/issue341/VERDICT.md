# Issue #341 — VERDICT

Analysis-only issue (no training: the issue text is "分析 #340 的难负样本是否与真实解码竞争前缀重合";
all evidence recomputed from frozen artifacts). INFRA_MODE `FROZEN`.

## C1/C2 — identity and reproduction

| arm | R2 | five-piece sha256 (local = ledger) | R@10 | rows | rank_mismatches |
|---|---|---|---|---|---|
| hardT | 132 | item_sids `b8938dbc…`, rqvae `10d57fc9…`, trace `75448137…`, recall `269a4230…` | 0.095632 | 24,772 | **0** |
| hardC | 133 | item_sids `3325e5e2…`, rqvae `8a11061c…`, trace `a9302ae0…`, recall `8ac0dfd4…` | 0.095874 | 24,772 | **0** |

`IDENTITY_341.json` (script `identity_341.py`). The canonical `recall.json` is the uploader's
re-dump (test_final + `stage3_archive_evidence`); the reconstruction reproduces both hashes.

## C3 — frozen training sample tables and the test-pair matching

`tables_341.py` replays the #340 build (seed 42) read-only and reproduces both stored `hard`
arrays element-for-element (`reconstruction_equal: true`, `TABLES_341.json`), recovering the
selected rows (candidate 1,191 closed-triangle anchors / control 1,191 open anchors), the mining
target per anchor, and the per-row slots.

| statistic | value |
|---|---|
| table rows / selected | 9,885 / 1,191 + 1,191 |
| IDs out of range, duplicate hard slots | 0 / 0 |
| hard slots present (both / none) | 7,899 / 1,986 (cand), 8,391 / 1,494 (ctrl) |
| selected hard items: same L1, different L2 (by construction) | 1,191 / 1,191 |
| test pairs with the anchor in the table | 24,711 / 24,772 |
| **exact** (test target = the row's mining target) | **104 (0.42 %)** |
| **anchor-only** (same anchor, different mining target) | 24,607 (99.3 %) |
| mining-target L1 = test-target L1 (reference SID) | **1,010 (4.1 %)** |
| prefix-level coverage (test target L1 has some hard negative) | 24,772 / 24,772 |

The exact subset is tiny because the #340 build mined one target per anchor (the first sorted
training target with a non-empty pool); the test pairs are different interactions.

## C4 — the real beam competitors (read-only replay)

`competitors_341.py` replays both checkpoints through the fixed-beam path (stable-sort tie-break)
and reproduces the archived ranks exactly (0 mismatches, `COMPETITORS_*.npz`).

| statistic | hardT | hardC |
|---|---|---|
| true L1 in beam at the L2 step | 18,568 | 17,741 |
| rows with same-parent occupying competitors (score > true L2) | 9,749 (39.3 %) | 9,558 (38.6 %) |
| occupying competitor slots in total | 37,779 | 34,217 |
| near-miss competitors (top-40, not in the 20 slots) | 8,434 rows | 8,005 rows |
| exact-score ties under the parent | 4,794 rows | 4,582 rows |
| true-prefix illegality (target SID absent) | 0 | 0 |

The closed-triangle both-L1 correct-L2-pruned rows: hardT 802 (occupying mean 2.32, L2-rank
median 6), hardC 801 (2.13, median 6). The cross-L1-pruned rows are the complement of the
true-L1-in-beam column; they cannot carry same-parent competitors by definition and are reported
separately, not imputed.

## C5 — training negatives vs the actual competitors

The negative prefixes are the trained SID (L1, L2); the reference draw is deterministic from the
same legal pool (same-L1/different-L2, anchor/observed/direct excluded), matched on the frequency
(`CONTRACT_341.md` §11). "prefix" = a trained negative prefix equals an occupying/near competitor
prefix; "ordinary" = the table's real ordinary negatives.

| subset | hardT hard | hardT ref | hardT ord | hardC hard | hardC ref | hardC ord |
|---|---|---|---|---|---|---|
| all matched (24,711) | **1.48 %** | 4.52 % | 2.69 % | **1.38 %** | 5.33 % | 2.26 % |
| exact (104) | 1.92 % | 12.50 % | 8.65 % | 5.77 % | 10.58 % | 7.69 % |
| same training L1 (1,010) | 8.51 % | 14.46 % | 12.48 % | 8.02 % | 14.55 % | 9.80 % |
| closed triangle (2,856) | 1.12 % | 3.78 % | 2.59 % | 1.30 % | 3.50 % | 1.68 % |
| both-L1 (15,714) | 2.28 % | 6.94 % | — | 2.11 % | 8.13 % | — |

Per-user bootstrap (2,000 user resamples): hard − reference **−3.05 pp [−3.31, −2.77]**
(hardT) / **−3.95 pp [−4.22, −3.67]** (hardC); hard − ordinary **−1.21 pp [−1.36, −1.06]** /
**−0.87 pp [−1.00, −0.76]**. Both intervals exclude zero: the trained hard negatives overlap the
actual competitors **less** than an ordinary draw from their own pool.

## C6 — reconciliation categories (disjoint, precedence per CONTRACT §13)

| category | hardT | hardC |
|---|---|---|
| coverage_with_effect (prefix hit, L2 survived) | 132 | 132 |
| coverage_without_effect (prefix hit, L2 pruned) | 233 | 210 |
| prefix_misaligned_same_parent | 1,760 | 1,926 |
| post_training_prefix_change (ref L1 aligned, trained not) | 320 | 292 |
| sampling_mismatch (neither L1 aligned) | **16,080** | **15,136** |
| unidentifiable (unmatched or no true L1 in beam) | 6,247 | 7,076 |

The dominant cause is the **sampling mismatch**: the hard negatives were mined for another
target's L1 parent than the one that competes at prediction time. The trained-SID remapping
(post-training change) explains only ~1–2 %; the same-parent misalignment ~7–11 %.

## Conclusion

* The trained hard negatives **do not coincide** with the actual beam competitors (1.4–1.5 %
  prefix coverage; below the matched reference and even below the ordinary negatives).
* The main identifiable cause is the **mining-target mismatch**, not the pool, the budget or the
  frequency: 95 % of the test pairs sit under a different L1 parent than the negatives' mining
  target; the exact (anchor, target) match is only 104 rows.
* Consequence for design: training the #340 budget against **the competitors of the actual
  decode-time prefix** (per-row same-parent L2s) is a materially different mechanism from what
  #340 trained; this diagnosis gives a sufficient basis to design that experiment, but it cannot
  prove the recall would improve (as the issue states).

## Closing checks (§6.4)

1. Production code implemented: the four analysis scripts (identity/competitors/tables/analysis)
   are real implementations, run end-to-end. **Yes**
2. Tests executed: `tests_341.py` 7/7 passed; the replays reproduce the archived ranks
   (0/24,772 mismatches both arms). **Yes**
3. Training: none required (analysis-only; issue text). **Yes (N/A)**
4. Infra boundary: `FROZEN`; no changes under `tools/`, `stage3_T5Train/`, `baseline/`, `assets/`
   (git status shows only `results/research/issue341/` added). **Yes**
5. Remaining executable tasks: none within the issue scope. **No**
