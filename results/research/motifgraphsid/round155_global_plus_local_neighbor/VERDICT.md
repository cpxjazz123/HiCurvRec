# Round 155 verdict

- Status: H155-1 SUPPORTED (best adaptive variant, approaches uniform); H155-2 SUPPORTED (still below G_uniform).
- G7 R@10 `0.100153` vs G3 `0.097974` (`+0.2180 pp`), G6 `0.096964` (`+0.0456 pp`), G_uniform `0.101122` (`-0.0969 pp`).
- Target geometry recovered: effrank `27.2971` vs uniform `27.3148`; valid JSD Pearson `0.416073` (vs G3 `0.415918`, uniform `0.413085`); valid top-10 overlap `0.056333`; Stage5 validation top-10 delta `+0.2022 pp` (p=`9.50e-5`), target top-10 overlap vs uniform `0.809706`.
- SID: L1 distinct `59` vs uniform `52`; L1 hard ER `0.784071` best overall (G3 `0.790287`, uniform `0.796989`); L3 collision `0.051199` vs uniform `0.048176`; conditional G3 `1.697174` vs uniform `1.758423`.
- Decision: retain G7 as best adaptive fusion variant; next G8 tests item-shared global view weights with the same G7 objective to reduce per-item coarse SID fragmentation and close the remaining gap.
