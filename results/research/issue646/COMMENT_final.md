## #646 closed: Jaccard-damped sphere kernel misses gate A by 21

- Stage3 `2,460 / 24,772` (`R@10=0.0993057`), gate A `2,481` **FAIL** (-21); only `+9` vs Euclidean #501.
- Jaccard damping works (`mean phi=0.0175`, graphwedge tree-like), but the damped single-scale sphere kernel loses `-150` vs #579 and `-51` vs #612.
- L1 `12,128`, L2 `8,000`, L3 `1,359`, full-SID `825`.
- Overlap damping is not the missing lever on graphwedge; #579's two-scale sphere kernel remains better.
- Stage4 PASS; R2 `r2:genrec/346/`. Evidence `results/research/issue646/`.
