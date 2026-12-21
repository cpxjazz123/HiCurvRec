# Round 154 verdict

- Status: REFUTED (H154-1); SUPPORTED (H154-2).
- G6 R@10 `0.096964` vs G3 `0.097974` vs G_uniform `0.101122` (delta vs uniform `-0.4158 pp`; vs G3 `-0.1009 pp`, while NDCG@5/10 are +0.0278/+0.0171 pp vs G3).
- Pure local top-10 contrastive supervision collapsed target geometry: effective rank `27.3148 -> 8.5281`, valid JSD Pearson `0.4131 -> 0.2505`, top-10 overlap `0.0569 -> 0.0404`, attention C4 mean `0.7457`; SID L1 distinct `52 -> 109`, L1 hard ER `0.796989 -> 0.875464`, conditional G3 `1.7584 -> 1.0451`.
- Stage5 validation target top-10 hits vs G_uniform stayed positive (`+1.8840 pp`, p=`4.69e-38`) but test R@10 remained `-0.4158 pp`; target diagnostics do not guarantee downstream SID/T5 improvement.
- Decision: reject G6. Next hypothesis G7: normalized global full-pair correlation plus local top-10 contrastive loss at fixed equal weight, same uniform init/frozen projections.
