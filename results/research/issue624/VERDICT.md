# Issue #624 verdict

`PASS (gate A, marginal)`: `BoundedDualKernelRQ` reaches `2,487` hits (`R@10=0.1003956`), clearing gate A `2,481` by 6. The bounded floor works as diagnosed: L2 first-loss falls from `8,733` (#622) to `8,198` while connectivity is preserved. But L1 first-loss rises to `12,104` and the result remains `-123` below #579 (`2,610`) and `-124` below #604 (`2,611`), so the bounded form is not a better kernel than the unbounded one; it is only better than the Euclidean floor.

- Stage2 collision `0.034066`; quant_error `0.120`, effective_rank `10.29` (diagnostic warnings).
- vs #501 Euclidean: `+36`; vs #612: `-24`; vs #579: `-123`.
- Stage4 PASS; R2 `r2:genrec/326/`.
