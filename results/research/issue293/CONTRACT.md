# Issue #293 — CONTRACT (frozen 2026-11-29)

## Mechanism

Roles (closed-form, pre-registered): triangle (participates in ≥1 undirected triangle on the 2018
training graph) → κ=1.0; wedge (no triangle, degree ≥2) → κ=0.5; chain (degree 1) → κ=1e-3;
isolated (degree 0) → κ=1e-3. The map is constant; no value is tuned.

The only geometric change: the Sinkhorn assignment on the last RQ level uses the per-role curvature
cost instead of the squared Euclidean cost. For a row with role curvature κ, with the latent p and
the codebook vectors q_j:

  p̂ = project_to_ball(p, κ),  q̂_j = project_to_ball(q_j, κ)
  d² = |p̂|² + |q̂_j|² − 2 p̂·q̂_j
  cost = (2/√κ) · asinh( √κ · √(d²+ε) / √((1−κ|p̂|²)(1−κ|q̂_j|²)) )

with the machine-ε floor ε = eps·max(|p̂|², |q̂_j|², 1) and the clamps of `model/r48k_geometry`
(`BALL_EPS`, `project_to_ball`). Float64 inside, cast back to the latent dtype. The cost for rows of
equal κ is computed as one group through the closed form above (no [B,K,D] tensor).

## Boundaries

* `ROLE_KAPPA = None` ⇒ the original squared-Euclidean cost and the original `_indices` path,
  bitwise (the off switch; test C2).
* A role-κ vector whose length does not match the latent batch falls back to the Euclidean cost
  (defensive; the trainer always passes the aligned vector).
* κ=1.0 (ball radius 1) and κ=1e-3 (the Euclidean limit) both stay inside the ball by projection;
  the distance is finite at coincidence by the ε floor.
* The Sinkhorn rule itself (epsilon 0.003, 5 iterations, the centre-and-scale normalisation and the
  balanced iterations) is untouched (CLAUDE.md §19h).

## Paper / official comparison

The role geometry is this project's own construction (no external paper); the distance form is
issue #179's asinh ball distance, already validated against the arccosh definition. The assignment
stays the baseline's Sinkhorn (RecBole3.0 RQLayer form).

## Judging

Stage3 `test_R@10` (2018 population) vs the paired baseline 0.1036; adoption floor 0.065; SID
collision and layered structure reported as diagnostics.
