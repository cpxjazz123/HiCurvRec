# Round 158 verdict

- Status: H158-1 REFUTED; H158-2 SUPPORTED.
- G10 R@10 `0.099346` vs G9 `0.100315` (`-0.0969 pp`), G7 `0.100153` (`-0.0807 pp`), G_uniform `0.101122` (`-0.1776 pp`); R@5 `0.079202`, NDCG@5 `0.066560`, NDCG@10 `0.073046`.
- Target: effrank `27.6852`, valid Pearson `0.415123`, Stage5 validation top-10 `+0.1738 pp` (p=`1.50e-04`), target overlap@10 vs uniform `0.848095`.
- SID: L1 distinct `64`, L3 collision `0.045152`, L1 hard ER `0.799814`, conditional G3 `1.632713`.
- Decision: reject G10; G9 remains best adaptive. Next G11 gates adaptive attention to relation-support items only, fixing uniform attention on unsupervised non-support rows.
