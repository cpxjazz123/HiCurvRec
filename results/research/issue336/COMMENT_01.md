## #336 — result: the high-recall SID's structural advantages do not reproduce

Exact bindings (the #335 121/123 mixing resolved by the SID/checkpoint/trace hashes): 123 =
beh_rq/dcb68899 (SID a4aae887, R@10 0.103585), 121 = beh_rq/2ad97bf6 (SID a75ce44b, 0.077184),
117 = brLH (SID ab949411, 0.078274); all three reproduce exactly.

Same-L1 relations (the 2018 training graph built with the frozen `behavior_graph` construction — the
infra graph itself is the 2023 generation and is not mixed): the high-recall 123's same-L1
predecessor cosine **0.01023** (lowest; 121 0.01175, 117 0.01028); the direct-edge share 0.0249
(121 0.0271, 117 0.0266); the same-L2 pair share 0.0157 (121 0.0315, 117 0.0172); the same-L2 vs
diff-L2 context gap **0.0080** (121 0.0273, 117 0.0271). **Neither structural hypothesis holds**:
the 123 does not concentrate similar L1 contexts, and its L2 separation is the weakest, while its
recall is the highest.

Decode alignment (the both-true-L1 samples, the user-paired bootstrap): 123 vs 121 — the L2
+0.0197 [+0.0097,+0.0293], the full SID +0.0515 [+0.0434,+0.0596], the hit +0.0495
[+0.0421,+0.0570]; 123 vs 117 — the L2 +0.0622, the full +0.0426, the hit +0.0397; 121 vs 117 —
the L2 +0.0424 but the full −0.0127 and the hit −0.0109. The consistent difference is the
decode-stage survival (the Stage3-training difference), not the relation structure. No Stage2
diagnostic recommended. Evidence: `results/research/issue336/{ANALYSIS_336.json,VERDICT.md,RUN_LOG.md}`.
