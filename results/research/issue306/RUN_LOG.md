# Issue #306 — RUN_LOG

## Freeze (2026-11-29)

* issue: #306 `Stage2: isolate middle and high difficulty curvature gains with low difficulty held fixed`
* body: `results/research/issue306/ISSUE_BODY.md`, sha `b149004a6220c17b`
* INFRA_MODE = `FROZEN`; the 2018 dataset; Stage2 only; Stage3 forbidden.
* Training: **two** new groups — LM (low+mid curvature, high cooc) and LH (low+high curvature, mid
  cooc); H (#305), S1 and S2 reused.

## Pre-registered rules (frozen)

* The strata/pool/temperature/budget/anchors/negatives = #304/#305's frozen values; the per-stratum
  positives = #304's S1 (cooc) and S2 (curvature) tables item by item.
* LM = the low and mid slots from S2's curvature order, the high slots from S1's cooc order;
  LH = the low and high slots from S2, the mid slots from S1.
* The acceptance: vs H (the marginal effect of the added stratum: ΔP/N/C, the per-stratum repair,
  the broken edges/proportion); the two P tests vs S1 with the pre-registered Holm correction
  (family α = 0.05); the joint requirement: P significantly up and N/C not risen; vs S2 descriptive.

## Acceptance (frozen)

* W1 the tables' integrity and the off switch.
* W2 the branch's real path and the per-stratum selection check.
* W3 the marginal effects vs H and the two Holm-corrected P tests vs S1; the joint P/N/C criterion.

## Results

* S1 0.151744/0.007392/0.048277; S2 0.156104/0.007397/0.045757; H 0.152874/0.006952/0.045354;
  LM 0.146900/0.006343/0.043741; LH 0.158041/0.007450/0.043237.
* LM vs H: dP −0.005974 (sig. neg.), dN −0.000609, dC −0.001613. LH vs H: dP +0.005167 (sig. pos.),
  dN +0.000498, dC −0.002117. LH vs S1: dP +0.006297 [0.003512, 0.009244], dN +0.000058, dC −0.005039.
* Holm: LH vs S1 P-up p=0.0 rejected; LM p=1.0 not rejected.
* Localization: high stratum → P and the broken-share reduction; low stratum → N (and repair);
  mid stratum → harmful to P.
