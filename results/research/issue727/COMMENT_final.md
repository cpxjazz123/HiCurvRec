Completed #727 as a **valid negative result**.

- Candidate `TIGER_2018_graphrecip_overlapdamp_v2_rq` copied from frozen `graphcoord/TIGER_2018_graphrecip_rq`; `model/*.py` byte-identical.
- Active kernel: fitted `c=[0.57816,0.42348,0.67305,0.50424]`, SVD32-relative gain `0.974400`, `β₊=0.655815`, `β₋=0`; weight mean `1.32517`, Jaccard-damped.
- 44 tests + 4-rank DDP; Stage2 collision `0.044648`; SID `bd12d55e…`; Stage3 admission allow.
- Stage3: **2,183 / 24,772** (R@10 `0.088124`), versus `baseline_ref(recip)=2,372` (**−189**) and `S(recip)=2,402` (**−219**).
- Paired vs #500 +51, #710 +78, #716 +68, #725 +90, `base_rq` +90; vs R2 163 −367, R2 123 −383.
- Layer first-loss: L1 12,808 / L2 7,703 / L3 1,302 / full SID 776; conditional L2|L1 0.35615, L3|L2 0.69444.
- Stage4 `PASS`, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/380/`.

Evidence: `results/research/issue727/`. No tuning, seed sweep, ablation, or replay.
