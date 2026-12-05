# Issue #705 contract — magnetic Laplacian complex-phase embedding

## Mode

`FROZEN`. Only the candidate mechanism (`model/maglap.py`, its tests) and the
frozen trainer wiring in the new tree are changed. No `tools/`, `assets/`,
Stage3 entry, admission rule, Skill or `CLAUDE.md` change.

## Root cause / gap

#700 calibrated the ffl baseline to `baseline_ref = 2,324`, `S(ffl) = 2,354`.
All existing ffl experts (`#683` 2,321, `#685` 2,264, `#665` 2,253) fail. The
baseline FFL target is a real symmetric motif diffusion that discards directed
phase. The next test is whether an explicitly complex, direction-aware
Laplacian target adds usable structure.

## Mechanism

For frozen directed forward graph `B`:

```
P = D_out^{-1} B
S = (P - P^T) / 4                 (normalised asymmetric transition phase)
A = 1[B + B^T > 0]
theta_ij = 2*pi*q*S_ij, q=1
H = A * exp(i*theta)              (Hermitian)
L = diag(A 1) - H                 (magnetic Laplacian)
```

Take the 16 eigenvectors of smallest eigenvalue magnitude of `L`, fix each
eigenvector's global phase so its largest entry is real positive, and use the
concatenation of real and imaginary parts as 32 real coordinates. Standardise
per dimension over valid items. At `q=0` this is the ordinary symmetric
Laplacian; at `q=1` one-way edges carry a quarter-turn phase and imaginary
components are nonzero.

The coordinates replace the FFL target at fixed strength `MAGLAP_ALPHA=1.0`
(no tuning, no learned gate) and enter the frozen graph-coordinate loss through
the unchanged one-level Sinkhorn assignment/codebook path.

## Falsifiable prediction

If directed phase carries item structure beyond real FFL diffusion, the new SID
and Stage3 should exceed the calibrated `S(ffl)=2,354` hits. If not, the run is a
negative result and ffl stays unpassed.

## Acceptance

- mechanism tests: analytic 2-node, known directed 3-cycle spectrum, q=0
  symmetric limit, reference matrix match, phase-fixing, determinism, gradient;
- real 1-epoch entry and four-card DDP run;
- Stage2 1000 epochs seed 42; SID metrics recorded before Stage3;
- Stage3 150 epochs/beam 20; Stage4 audit; six-piece R2 archive;
- verdict against `> 2,354`.
