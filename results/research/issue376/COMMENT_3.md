## Public hard assignment for parent prefixes (issue #377)

Fixed in `finehop.py`: parent tokens now come from the public `raw_module.rq(z.detach(), infer_use_sk=False)` under
`no_grad`, with `_skip_ddp_reduce` set per layer; no codebook/quantizer state is updated.

Parity evidence (`results/research/issue376/test_parent_parity.py`, real checkpoint):

- 9,922 items: h1/h2 mismatches **0** vs the previous argmin computation.
- Frozen `RQLayer` per-level Sinkhorn rule: `l1_use_sk=False`, `l2_use_sk=False`, `l3_use_sk=True`.
- A crafted active-Sinkhorn cost differs from argmin on 8,905 L3 items, but L3 is not a parent prefix; the parent
  masks use L1/L2, which are argmin in both paths.

Because the parent/residual/support-mask values are identical, the existing Stage2 run (`stage2_b514...`, collision
0.847410) and its negative result remain valid; no retrain or seed change is made.
