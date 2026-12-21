# Round 157 verdict

- Status: H157-1 SUPPORTED; H157-2 REFUTED as stated (G9 did improve over G7).
- G9 is the best adaptive variant: R@10 `0.100315` (`+0.0162 pp` vs G7 `0.100153`, `+0.2341 pp` vs G3, `-0.0807 pp` vs G_uniform `0.101122`); R@5 `0.081180`, NDCG@5 `0.067826`, NDCG@10 `0.073987`.
- Target: effrank `27.4247` (above uniform `27.3148`), valid Pearson `0.415097`, target overlap@10 vs uniform `0.911409` (G7 `0.809706`); Stage5 validation top-5 `+0.1941 pp` (p=`8.95e-08`), top-10 `-0.0081 pp` (p=`0.9063`).
- SID: L1 distinct `54` (G7 `59`, uniform `52`), L3 collision `0.050191` (G7 `0.051199`, uniform `0.048176`), L1 hard ER `0.796706`, conditional G3 `1.686215`.
- Decision: retain G9 as best adaptive; next G10 replaces soft KL anchor with hard per-view logit centering (zero mean logit per view over valid items) on the G7 objective to remove global view-shift bias while preserving per-item relative preferences.
