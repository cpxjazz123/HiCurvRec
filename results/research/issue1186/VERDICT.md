# Issue #1186 verdict

**NEGATIVE_VALID: v63 CLCS stops at the stage-A gate.**

Stage2 completed 1,000 epochs and exported a unique four-code SID
(9,922/9,922, G1=0). Stage3 completed 150 count-only epochs:
L1=9,420, L2=2,716, L3=2,572, full=1,621; Recall@10=0.0654368.
The pre-registered gate requires L1 >= 11,604 and full > 2,136; both fail.
No Stage4/R2/replay/rerank/postprocess. Next non-tuning direction: restore L1
capacity/assignment before suffix permutation.
