# Issue #289 — R02 contract

* Tree: `stage2_RQ-VAE/TIGER_l1_encb10_rq/` (a byte-level copy of R01's tree except the constants below;
  R01 archived to `stage2_RQ-VAE/_archive/TIGER_l1_encb_rq`).
* **The single main change vs R01: the codebook budget 2 % → 10 %** (`PAIR_BUDGET_CODEBOOK = 0.10`).
  Evidence: #288 R02 (`TIGER_l1_budget10_rq`) is the same-host family's best P (0.084368) with its
  10 % codebook budget; R01 holds the family's only N pass (0.0087452) from the encoder's 2 % path.
  R02 keeps the encoder budget at 2 % (`PAIR_BUDGET_ENCODER = 0.02`) and raises only the codebook's.
* Everything else is R01's frozen configuration: the #274 curvature index, the distance-ranking hinge
  (margin 0.2), the ramp 200, the pair groups 64, the protocol, seed 42, the 3000-epoch budget,
  768/32/three-level 256-code SID, no Stage3.
* Expected direction (from the two measured precedents): P up toward ~0.082-0.085 (the codebook's
  stronger pair geometry), N up slightly (the #288 R02 cost) but offset by R01's encoder path,
  C down slightly (the #288 R02's 0.157970 < the #288 R01's 0.162078).
* The acceptance thresholds are unchanged: P > 0.08097285816257246, N < 0.008752316503966327,
  C < 0.1511367795989751.
* Tests: the R01 suite (24 tests, unchanged by a constant change) must pass; the mutation harness is
  not rerun (the mechanism code is byte-identical except the two budget constants).
