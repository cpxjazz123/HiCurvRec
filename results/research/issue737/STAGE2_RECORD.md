# Issue #737 — Rotation Trick Stage2 record

- ARM: `stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq`
- candidate commit: `7e92c727cb396f37bb81a8ef27b3bbd0346a6ac4`
- source digest: `4467b182020a348c696da6e21ad7ae2fbb1584249a03c431fe44a9217fb785fa`
- config SHA-256: `1a236440215c87051bd920e98bf9828b32e14fec3bbf0919a3f4593e8e35fc19`
- run ID: `stage2_e2efdce3ff5b4ba0b03e5bfaa7ba7d4b`
- protocol: single-card, world 1, batch 4096 per step (global 4096), 1000 epochs, seed 42
- final train metrics: epoch 1000, loss `1.37131e-4`, raw unique `5730 / 9922`, raw collision `0.4224955`
- SID SHA-256: `11f3560f6f3b9a4fb408efc382b0860e6bb7131c6c4da1e1a4a90ef5ea94f226`
- checkpoint SHA-256: `a049e3f9abdcc104983b0d3e762b14ab89bf1da5e118128fb8e3fb20801ed745`
- SID row width: 4; items: 9,922; full SID unique: 9,922
- three-code unique / collision: `5,728 / 0.4226970369`
- layer occupancy (L1/L2/L3): `60 / 93 / 256`
- L1 Hard ER: `4.2730366441`
- L1 positive/negative prefix hit: `0.1541660 / 0.0360788`
- distinct L2 prefixes: `1,080`; L3 refinement gain: `3.6993785 bits`
- independent/framework reload: `same_l1=1.0`, `same_l3=1.0`, `differing_items=0`, `tokens_match=true`; checkpoint export rewrote 22 items (`original_differing_items=22`)
- Stage2 metrics record: `results/stage2_RQ-VAE/TIGER_2018_rot2_rq/stage2_metrics/11f3560f6f3b9a4fb408efc382b0860e6bb7131c6c4da1e1a4a90ef5ea94f226.json`
- collision is above the 0.40 Stage3 gate; Stage3 is entered only with the explicit waiver and records `collision_gate_waived=true`.
