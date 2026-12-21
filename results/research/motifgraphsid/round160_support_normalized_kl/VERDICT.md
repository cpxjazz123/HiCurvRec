# Round 160 verdict

- Status: H160-1 REFUTED; H160-2 SUPPORTED.
- G12 R@10 `0.098296` vs G9 `0.100315` (`-0.2019 pp`), G7 `0.100153` (`-0.1857 pp`), G_uniform `0.101122` (`-0.2826 pp`), G3 `0.097974` (`+0.0323 pp`); R@5 `0.079727`, NDCG@5 `0.067362`, NDCG@10 `0.073342`.
- Target: effrank `27.3852`, valid Pearson `0.415419`, Stage5 validation top-5 `+0.3234 pp` (p=`9.68e-14`), top-10 `+0.1496 pp` (p=`6.41e-04`), target overlap@10 vs uniform `0.891433`.
- SID: L1 distinct `56`, L3 collision `0.048176` (equal uniform), L1 hard ER `0.809664`, conditional G3 `1.666242`.
- Decision: reject G12; G9 remains best adaptive. Next G13 soft KL anchor on non-support rows only is not yet run; pause or continue per loop policy.
