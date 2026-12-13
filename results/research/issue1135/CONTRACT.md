# Issue #1135 contract - v56 normalized Forman pilot

Target `results/research/issue1134/target/motif_recip_formannorm_coords.npz`
(SHA `135f99cc...`, digest `da66ce92...`); `Fhat=F/mean|F|`, `t=e^-1`,
`L=D-A`, `Z'=(1-beta)Z+beta H_t Z`; 235 components, valid 2,052, rank 32.
Stage2 single card 1000 epochs, global 4096, seed 42; Stage3 single GPU 150
epochs, beam 20, `GENREC_COUNT_ONLY=1`; one run; no Stage4/R2/replay/multi-seed.
Main rule `full > 2,136`; L1 expectation `> 11,604`.
