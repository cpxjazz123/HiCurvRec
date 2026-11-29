## #309 — acceptance frozen; paired sample-level comparison of the seven verified 2018 SIDs

Read-only: existing SIDs, archived per-sample predictions (24,772 rows each, verified), evaluation
records. No retraining. Cohort = the seven protocol-comparable models of #308 (the inconsistent
eighth excluded). Main contrast beh_rq/dcb68899 (0.103585) vs brLH_rq (0.078274); the other five
for replication.

Pre-registered: per sample anchor = history[-1] → target; classify by each SID's L1 prefix
(both / high-only / low-only / neither; L2 secondary); per-class n, coverage, hit rates, one-sided
hit counts; reconcile the class contributions to the R@10 difference; user-level paired bootstrap;
earlier-history sharing and frequency strata exploratory; no causal claims.
