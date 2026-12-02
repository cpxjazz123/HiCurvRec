# Issue #505 contract — curvature-adaptive motif diffusion (`graphm3_curv`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curv_rq` copies the Euclidean
`graphm3` tree and adds a unit-origin $\kappa$-Stereographic manifold
$\mathcal{M}_c$ with metric $g_x^c=(1+c\|x\|^2)^{-2}I$ (sectional curvature
$K=4c$):

$$\exp_0^c(v)=\tan_c(\|v\|)\frac{v}{\|v\|},\qquad
\log_0^c(x)=\arctan_c(\|x\|)\frac{x}{\|x\|},$$

$$x\oplus_c y=\frac{(1-2c\langle x,y\rangle-c\|y\|^2)x+(1+c\|x\|^2)y}
{1-2c\langle x,y\rangle+c^2\|x\|^2\|y\|^2},\qquad
d_c(x,y)=\arctan_c\big(\|(-x)\oplus_c y\|\big).$$

`tan_c`/`arctan_c` switch to the Taylor branches $r\pm c r^3/3$ for
$|c|<10^{-6}$, so $c=0$ is smooth with a non-zero gradient in $c$. Hyperbolic
points are projected to $\|x\|\le(1-\delta)/\sqrt{|c|}$ and sphere-branch
tangent vectors to $\|v\|\le(\pi/2-\delta)/\sqrt{c}$.

Each quantization level owns a curvature $c_\ell=c_{\max}\tanh(\alpha_\ell)$
($c_{\max}=0.25$, $\alpha_\ell=0$ initially) and the readout a shared
$c_g=c_{\max}\tanh(\alpha_g)$. Codes are selected by squared geodesic distance
on $\mathcal{M}_{c_\ell}$ (L3 keeps the frozen Sinkhorn rule). The VQ loss uses
the scale-corrected distance $\hat d_c=d_c/\rho(c;r)$ with the differentiable
batch ratio

$$\rho(c;X)=\frac{\operatorname{mean}d_c(\exp_0^c(x_i),\exp_0^c(x_{i+1}))+\epsilon}
{\operatorname{mean}\|x_i-x_{i+1}\|+\epsilon},$$

which blocks the Toponogov "push $c$ positive to shrink distances" shortcut.
The residual recursion is on the manifold,
$r_{\ell+1}=\log_0^{c_\ell}\big((-q_{\ell,k^*})\oplus_{c_\ell}p_\ell\big)$,
while the decoder input uses the tangent-space straight-through
$\hat z_\ell=r_\ell+(e_{\ell,k^*}-r_\ell).\text{detach}()$.

The frozen `#488` triangle target is reused unchanged
(`results/research/issue488/motif_tri_coords.npz`,
sha256 `25cc820c…`); the readout loss is the scale-corrected geodesic Huber

$$u=\log_0^{c_g}\big((-\exp_0^{c_g}(y_{\text{tri}}))\oplus_{c_g}\exp_0^{c_g}(\hat y)\big),
\quad \mathcal{L}=\operatorname{Huber}_\delta(u/\rho(c_g;y_{\text{tri}})).$$

At $c_1=c_2=c_3=c_g=0$ every expression is componentwise identical to the
Euclidean `graphm3` path.

## Root cause targeted

The motif-diffusion series is flat around $\sim0.0996$ for closed triangles; no
experiment has tested whether the *geometry* of the quantization/lookup space
is the binding constraint. The curvature manifold is the first test that lets
the representation leave Euclidean space while staying anchored to it at
initialization.

## Causal path and falsifiable predictions

- H42: curvature adaptation improves over Euclidean `graphm3` (`> 0.099629`).
- H43: the manifold stays near $c=0$ and the score is unchanged (geometry is not
  the constraint; the triplet structure already saturates).
- H44: curvature drifts strongly and hurts (mis-adapted geometry / optimization
  cost).

Anti-cheat control: $\rho(c)$ must keep the scale-free loss from being lowered by
$c\to+c_{\max}$ alone; the synthetic tree/sphere test asserts the sign of the
learned curvature follows the data geometry.

## Boundaries

`FROZEN`; single run, seed 42, no ablation/multi-seed (§19g). Only the candidate
tree and its dedicated tests change.
