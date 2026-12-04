## #626 closed: duplicate beta fixed, BoundedDualKernel v2 clears gate A

- Root cause confirmed: the decay branch used `exp(-beta*d^2/...)` and then multiplied by `beta` again, flattening the kernel. After using the shared `phi(d)` exponent exactly, `kernel_hyp_min` falls `0.4615 -> 0.4010` and weight mean `0.8461 -> 0.7603`.
- Stage3 `2,550 / 24,772` (`R@10=0.1029388`), gate A `2,481` **PASS** (+69); `+63` vs defective #624.
- vs #501 `+99`; vs #612 `+39`; vs #579 `-60`; vs #604 `-61`. L2 first-loss `8,076`.
- Regression test now asserts the shared basis at mid-range distances, closing the blind spot.
- Stage2 collision `0.031647`; SID gate pass (diagnostic warnings); Stage4 PASS; R2 `r2:genrec/327/`. Evidence `results/research/issue626/`.
