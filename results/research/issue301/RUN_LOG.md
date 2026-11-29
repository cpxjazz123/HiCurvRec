# Issue #301 — RUN_LOG

## Freeze (2026-11-29)

* issue: #301 `Stage2: compare recency, anchor coverage, and hard negatives in the co-occurrence branch`
* body: `results/research/issue301/ISSUE_BODY.md`, sha `da6e87cf45ae5179` (see `sha256sum`)
* INFRA_MODE = `FROZEN`; the current framework; the 2018 dataset; Stage2 only; Stage3 forbidden.
* Arms: **A** native baseline = the frozen `beh_rq` run (SID `a4aae887…`); **B** = the #300
  co-occurrence branch (SID `5d232671…`, ΔP +0.002341 CI [−0.000607, +0.005370] vs A); **C**
  recency-ordered extra positives; **D** the coverage reallocation; **E** hard negatives by the
  native-checkpoint L1 prefix. C/D/E are single-variable departures from B; three new 1000-epoch
  runs.

## Pre-registered rules (frozen before the runs)

* C: within the same co-occurrence count, order the extra-positive candidates by the pair's **last
  occurrence position** in the training stream (most recent first); everything else as B.
* D: anchors with at least K + 4 eligible candidates contribute 2 positives; anchors with 1..K−1
  eligible positives are now included with the candidates they have; the total positives/negatives
  per epoch and the ratio stay at the B level (the freed budget goes to the newly covered anchors).
* E: within the same legal extra-negative pool, prefer candidates sharing the **native checkpoint's
  L1 prefix** with the anchor (the frozen `beh_rq` SID's L1 codes); the pool-insufficient fallback
  is B's rule.
* P non-inferiority margin for E vs B: **−0.002** absolute (the observed cross-arm ΔP noise band is
  ~0.003; the margin is two-thirds of it, recorded before the runs).
* Holm correction across the three primary tests (C vs B, D vs B on P; E vs B on N), family alpha
  0.05.

## Acceptance (frozen)

* R1 the identity: with the branch coefficient 0 the native loss/gradients are reproduced; the
  tables' integrity (K, coverage, legality); C/D/E each differ from B only in the stated factor.
* R2 the three primary tests after the Holm correction: (C vs B) P up, N/C not risen; (D vs B) P up,
  N/C not risen; (E vs B) N down, P not below −0.002, C not risen.
* R3 B vs A reported for consistency with #300.

## Results

* Arms: A 0.153439/0.007450/0.046362; B 0.155781/0.007080/0.043540; C 0.153359/0.007247/0.043741;
  D 0.154368/0.007440/0.055533; E 0.152349/0.006898/0.041524 (P/N/C).
* B vs A: dP +0.002341 [−0.000607, +0.005370], dN −0.000370 [−0.000420, −0.000318], dC −0.002822.
* C vs B: dP −0.002422; D vs B: dP −0.001413, dC +0.011994; E vs B: dP −0.003431 [−0.006297,
  −0.000727], dN −0.000182 [−0.000233, −0.000135], dC −0.002016.
* Holm: E_vs_B_N_down p=0.000 rejected; D_vs_B_P_up p=0.828; C_vs_B_P_up p=0.958 not rejected.
  E's P non-inferiority fails (CI lower −0.0063 < the −0.002 margin).
* Conclusion: C/D fail on P; E achieves the N objective (Holm) and lowers C but violates the P
  non-inferiority — a genuine P/N trade-off.
