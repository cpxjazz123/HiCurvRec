# Issue #1131 contract - v54 combined-heat pilot

Target `results/research/issue1130/target/motif_recip_combheat_coords.npz`
(SHA `b781a743...`, digest `fd618d43...`); `L=D-A`, `H_t=exp(-tL)`,
`Z'=(1-beta)Z+beta H_t Z`; 235 components, valid 2,052, rank 32.
Stage2 single card 1000 epochs, global 4096, seed 42; Stage3 single GPU 150
epochs, beam 20, `GENREC_COUNT_ONLY=1`; one run; no Stage4/R2/replay/multi-seed.
Main rule `full > 2,136`; L1 expectation `> 11,604`.
