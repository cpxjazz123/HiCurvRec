## #1158 tracker status

The v60 freeze archive and G1-G4 offline admission spec are now in
`results/research/issue1158/`. G1 is machine-checkable (`g1_check.py`); its v60g
control shows `col1=0/9,922` but `col2=7,127/9,922`, so v60g does **not** satisfy
the new double-prefix gate.

This issue remains **OPEN** by its own rule: it may close only after a complete
v61 G1-G4 hypothesis is submitted. No G1-G4 hypothesis exists yet; no training,
rerun, rerank, or tuning was performed.
