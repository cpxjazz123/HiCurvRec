## #308 — result: the SID-layer metrics do not predict Stage3 R@10; L2 positive retention significantly inverts

**Counting** (ledger ↔ actual R2 ↔ local artifacts): ledger-confirmed 2018 archives **2** (116
brM2, 117 brLH); actual R2 objects matched by SID sha256 **2**; locally four-piece-complete,
identity-verified sets **8**; protocol-comparable main queue **7** (the eighth,
beh_rq/34480456, has `num_epochs=0` Stage3 reruns → protocol-inconsistent, listed separately).
The R2 bucket (117 numbers, 3,517 objects) does not contain the other five main-queue SIDs
(base_rq, rq, beh_rq/2ad97bf6, beh_rq/dcb68899, rgeo_rq) — an archive-completeness gap.

**Main queue** (same protocol: 150 epochs, seed 42, batch 4096, infer 512, codebook
[256,256,256,1], beam 20, 2018 dataset; same valid population sha `c6d90d58…`, same #277
evaluator):

| model | P | N | C | Hard ER | L2 pos | R@10 |
|---|---|---|---|---|---|---|
| base_rq | 0.092161 | 0.009135 | 0.082544 | 10.088 | 0.035928 | 0.084491 |
| rq | 0.127483 | 0.004666 | 0.043237 | 27.321 | 0.054214 | 0.081665 |
| beh_rq/2ad97bf6 | 0.179477 | 0.010712 | 0.087684 | 16.754 | 0.067213 | 0.077184 |
| beh_rq/dcb68899 | 0.153439 | 0.007450 | 0.046362 | 20.596 | 0.058171 | **0.103585** |
| rgeo_rq | 0.153278 | 0.006950 | 0.046059 | 22.055 | 0.059139 | 0.080656 |
| brM2_rq | 0.152793 | 0.007170 | 0.054626 | 21.311 | 0.058857 | 0.080817 |
| brLH_rq | 0.158041 | 0.007450 | 0.043237 | 21.214 | 0.059785 | 0.078274 |

**Correlations with R@10** (n=7; Spearman primary, LOO): **L2 positive retention ρ = −0.893,
p = 0.0068, LOO [−1.00, −0.83] stable**; P ρ = −0.643 (p = 0.119, sign-stable); L3 retention and
conditional enrichment ρ = −0.571 (both sign-stable); N ρ = −0.107, C ρ = −0.054, Hard ER
ρ = −0.071 (unstable, no monotone association). NDCG@10 (+0.821) is a trivial Stage3-output control.

**Reading**: the highest-R@10 model (beh_rq/dcb68899, 0.103585) has mid P and mid L2 retention; the
highest-P model (beh_rq/2ad97bf6, 0.179477) has the second-lowest R@10 — the #306 LH arm fits the
same pattern. Observational, n=7, single dataset, shared branch families: no causal claim, no
mechanism attribution.

**Deliverables**: `AUDIT_308.json` (per-model identity verification + protocol fingerprints +
correlations), `TABLE_308.json`, `SCATTER_308.png/svg`, `R2_AUDIT_308.json`, `audit_308.py`,
`r2_audit_308.py`.
