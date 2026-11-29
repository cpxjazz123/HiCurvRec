## #318 — result: the aux head reads only the last item; the decoder reads every position

**A (auxC2 aux head)**: the input is the encoder output of the single last-history item (the
anchor); earlier positions never enter the tensor. Anchor swap (21,881 rows): Top-1 0.236154 →
0.236194, MRR −0.000100 [−0.000352, +0.000140]; 92.81 % vector-changed/ranking-unchanged,
7.19 % ranking changed. For this path the "full permutation" ≡ the anchor swap.

**B (Stage3, replays 0 mismatches)**:

| model / pass | L1 survived | L2\|L1 | R@10 | median rank |
|---|---|---|---|---|
| dcb real | 0.5109 | 0.3399 | 0.103585 | 5 |
| dcb last swap | 0.5109 | 0.3015 | 0.064712 | 6 |
| dcb first swap | 0.5109 | 0.3015 | 0.064512 | 6 |
| LH real | 0.4246 | 0.3064 | 0.078274 | 6 |
| LH last swap | 0.4246 | 0.2508 | 0.038309 | 8 |
| LH first swap | 0.4246 | 0.2506 | 0.038229 | 8 |

Paired L2-survival losses: dcb +0.02327/+0.02317 (CIs above 0), LH +0.03878/+0.03900 — **any single
position (first or last) costs about as much as the full permutation** (#315: +0.0232/+0.0365);
the history signal is distributed. L1 is again bit-invariant.

**Conclusion**: the aux path's input is structurally minimal (one anchor) while the decoder uses
the full history — the aux nulls (#315–#317) are explained by the input definition.
**Follow-up (falsifiable)**: pool the full-history representation into the aux input (stop-gradient
kept). Prediction: the real-vs-permuted conditional-L2 MRR gain turns positive and the L2 survival
improves, SID stays healthy (C ≈ 0.04); control = this single-anchor arm reproduces the null.
Evidence: `results/research/issue318/{ANALYSIS_318A.json,ANALYSIS_318B.json,analysis_318a.py,analysis_318b.py}`.
