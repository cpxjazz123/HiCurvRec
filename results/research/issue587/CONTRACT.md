# Issue #587 contract — IsoSpecRicciRQ v2

## Mode

`FROZEN`; only the `s_iso` scale, target wiring, arm name and tests change.

## Mechanism

1. Keep #586 isotropic standardization.
2. `s_iso = sqrt(mean(centered**2))` (element-wise global RMS, i.e. /RANK).
3. `coords=(raw-mu)/s_iso`, `sd=s_iso` repeated.
4. Mean column variance must be 1.0; row mean square must be RANK.
5. No other formula or hyper-parameter changes.

## Acceptance

1. Hard assertions: element mean square 1, mean column variance 1, row mean
   square RANK.
2. Stage2/3 frozen protocol, SID admission, Stage4, R2, paired report.
Gate B only after gate A >=2,481.
