## #307 — acceptance frozen; Stage3 of the LH SID

Frozen SID identity verified: `item_sids.json` sha256 `ab9494113c0283aac85396442f4ef402b5c59f71e9faa4b9f0410954a5a86c40`
(matches the issue) at `results/stage2_RQ-VAE/_runs/stage2_64407d56c4ee4e8c9c79146e3bc62115/TIGER_2018_brLH_rq/result/`
with `rqvae_best.pth` beside it; the Stage2 run is not retrained.

The Stage3 protocol = the frozen 2018 Stage3 (150 epochs, seed 42, #277 evaluation); the main metric
test R@10; the delta vs the native baseline is overall performance only. Stage2 background: P =
0.158041, N = 0.007450, C = 0.043237 (the joint acceptance failed on N).
