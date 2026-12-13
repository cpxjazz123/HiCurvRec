# Issue #1135 diagnosis

v55 was negative at full 1,769, L1 10,342, L2 2,890, L3 2,247; raw Forman
`mean|F|=3.594` gave `t=0.02749`, too close to identity. v56 normalizes
`Fhat=F/mean|F|`, gives `mean|Fhat|=1` and `t=e^-1=0.367879`, keeping the v54/v55
combinatorial Laplacian, uniform zero mode, and single target. This run measures
whether restoring heat-kernel scale improves L1/full without destroying L2/L3
transfer. No tuning or repeat seed.
