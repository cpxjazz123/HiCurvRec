## #624 closed: BoundedDualKernelRQ clears gate A marginally

- Stage3 `2,487 / 24,772` (`R@10=0.1003956`), gate A `2,481` **PASS** (+6).
- vs Euclidean #501: `+36`; vs #612: `-24`; vs #579: `-123`; vs #604: `-124`.
- The bounded floor does what the diagnosis predicted: L2 first-loss drops `8,733 -> 8,198` while L1 rises `11,866 -> 12,104`. Connectivity is preserved, but total quality remains below the unbounded kernel.
- Stage2 collision `0.034066`; SID gate pass with diagnostic warnings (quant_error `0.120`, effective_rank `10.29`).
- Stage4 PASS; R2 `r2:genrec/326/`. Evidence `results/research/issue624/`.
