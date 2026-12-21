# Round 161 verdict

- Status: H161-1 REFUTED; H161-2 SUPPORTED.
- G13 R@10 `0.096762` vs G9 `0.100315` (`-0.3552 pp`), G_uniform `0.101122` (`-0.4360 pp`), G3 `0.097974` (`-0.1211 pp`); R@5 `0.077507`, NDCG@5 `0.064972`, NDCG@10 `0.071129`.
- Target: effrank `27.4404`, valid Pearson `0.414950`, Stage5 validation top-5 `+0.2062 pp` (p=`8.63e-09`), top-10 `-0.0081 pp` (p=`0.9036`), target overlap@10 vs uniform `0.915168`.
- SID: L1 distinct `49`, L3 collision `0.055634`, L1 hard ER `0.789399`, conditional G3 `1.801228`.
- Decision: reject G13; G9 remains best adaptive. Four consecutive post-G9 variants (G10-G13) failed; pause loop and report bottleneck.
