# Issue #305 — RUN_LOG

## Freeze (2026-11-29)

* issue: #305 `Stage2: restrict curvature-based positive sampling to the low L1 difficulty stratum`
* body: `results/research/issue305/ISSUE_BODY.md`, sha `1e8fe9837716d59b`
* INFRA_MODE = `FROZEN`; the 2018 dataset; Stage2 only; Stage3 forbidden.
* Training: **one** new group (the hybrid: the low-difficulty slots = #304 S2's curvature order; the
  mid/high slots = #304 S1's co-occurrence order); S1/S2 reuse their checkpoints/SIDs.

## Pre-registered rules (frozen)

* The strata/temperature/pool = #304's frozen values (T = 0.00553899, cuts 0.86352 / 0.97803, the
  missed-positive pool); the per-stratum budget (K = 4 round-robin), the anchors and the extra
  negatives item by item identical to #304; the branch coefficient/init/seed/data order/native
  sampling per #304; the Sinkhorn cost = baseline.
* The hybrid table: the low stratum's slots follow S2's curvature order; the mid/high strata's slots
  follow S1's co-occurrence order.

## Acceptance (frozen)

* V1 the hybrid table's integrity (the per-slot strata, the identical negatives, the shared budget)
  and the off switch.
* V2 the branch's real path + the low-stratum directional swap check.
* V3 the primary (vs S1): P with the paired CI lower bound > 0; N/C not risen.
  Secondary (vs S2): the retained gain reported; the per-stratum repair rates and the broken-share
  reported with the reconciliation.

## Results

* S1 0.151744/0.007392/0.048277; S2 0.156104/0.007397/0.045757; H 0.152874/0.006952/0.045354.
* H vs S1: dP +0.001130 [−0.001736, +0.004039] (FAIL), dN −0.000440 [−0.000476, −0.000405] (PASS),
  dC −0.002923 (PASS). H vs S2: dP −0.003229, dN −0.000445, dC −0.000403.
* The strata decomposition: the low stratum alone reproduces the low-stratum repair and gives the best
  N/C; S2's P gain and the broken-edge reduction come from the mid/high strata.
