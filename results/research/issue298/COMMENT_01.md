## #298 — direction hold-out not met: the topology branch is not admitted to training

Per the issue's §3 rule, the branch's pos/neg direction was validated on an in-training time hold-out
before any training run. Per-user 50/50 split; the early graph; late persistence labels; the
pre-registered gate = the AUC (triangle predicted positive vs chain predicted negative) >= 0.55 with
the bootstrap CI lower bound > 0.50.

| role | pairs | persisted | rate |
|---|---|---|---|
| triangle | 48,062 | 3,801 | **7.91 %** |
| wedge | 58,484 | 548 | 0.94 % |
| chain | 555 | 8 | 1.44 % |

* **Role direction: AUC 0.5323, 95 % CI [0.5266, 0.5368]** — the CI excludes 0.5 (a real ordering)
  but the point estimate and the CI lower bound are **below the frozen 0.55** → **gate FAIL**.
* **Curvature within the wedge class: AUC 0.4993, CI [0.4702, 0.5296]** — no increment.

The structural persistence differs ~5.5× across the roles, but the pre-registered pooled-AUC gate is
compressed by the class imbalance and is not met; inside the only class where the curvature could add
information, it is indistinguishable from chance.

**Consequence**: the hypothesis is reported **not supported**; no training admission; the downstream
stays untested (issue §3). If a future issue pre-registers a rate-ratio or balanced-sampling statistic
instead, the topology branch could be revisited; the curvature increment is absent regardless.
Evidence: `results/research/issue298/{RUN_LOG,STUDY_298,VERDICT}.md`.
