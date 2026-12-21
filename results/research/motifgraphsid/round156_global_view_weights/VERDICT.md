# Round 156 verdict

- Status: H156-1 REFUTED; H156-2 SUPPORTED.
- G8 R@10 `0.096601` vs G7 `0.100153` (`-0.3552 pp`), G_uniform `0.101122` (`-0.4521 pp`); R@5 `0.078112`, NDCG@5 `0.064922`, NDCG@10 `0.070885`.
- Target geometry near uniform: effrank `27.2515`, valid Pearson `0.413105` (uniform `0.413085`), top-10 overlap exactly `0.0569026`, Stage5 validation top-10 `-0.0243 pp` (p=`0.3915`), target overlap@10 vs uniform `0.992774`.
- SID: L1 distinct `48` (uniform `52`), L1 hard ER `0.784555`, conditional G3 `1.820786` (uniform `1.758423`), L3 collision `0.053114` (uniform `0.048176`).
- Decision: reject G8. G7 remains best adaptive variant. Next G9 tests explicit KL attention regularization toward uniform on top of the G7 objective.
