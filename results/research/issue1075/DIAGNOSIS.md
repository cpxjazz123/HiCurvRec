# Diagnosis - move from SID token/regularisation to target representation

v28-v32 changed or regularised SID tokens/usage/trigrams; all stayed below v26.
v33 leaves the SID export and Phase-1 target untouched and adds a curvature-only
residual target for the L3 codebook. The residual is built from graph Forman
curvature, not from test/evaluation behavior. L1/L2 target arrays and the
cumulative graph loss keep the frozen Phase-1 values.
