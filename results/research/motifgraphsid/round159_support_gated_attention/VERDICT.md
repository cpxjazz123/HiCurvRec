# Round 159 verdict

- Status: H159-1 REFUTED; H159-2 SUPPORTED.
- G11 R@10 `0.098014` vs G9 `0.100315` (`-0.2301 pp`), G7 `0.100153` (`-0.2139 pp`), G_uniform `0.101122` (`-0.3108 pp`), G3 `0.097974` (`+0.0040 pp`); R@5 `0.079041`, NDCG@5 `0.066348`, NDCG@10 `0.072467`.
- Target: effrank `27.3964`, valid Pearson `0.415042`, Stage5 validation top-5 `+0.3396 pp` (p=`1.25e-14`), top-10 `+0.1455 pp` (p=`2.02e-03`), target overlap@10 vs uniform `0.928522`.
- SID: L1 distinct `53`, L3 collision `0.052207`, L1 hard ER `0.806233`, conditional G3 `1.740522`.
- Decision: reject G11; G9 remains best adaptive. Next G12 keeps G9 per-item attention on all rows but normalizes the KL anchor over relation-support valid rows only.
