# Introduction

Vector quantization [gray1984vector] is an approach to discretize a continuous vector space. It defines a finite set of vectors---referred to as the codebook---and maps any vector in the continuous vector space to the closest vector in the codebook. However, deep learning paradigms that use vector quantization are often difficult to train because replacing a vector with its closest codebook counterpart is a non-differentiable operation [huh2023straightening]. This characteristic was not an issue at its creation during the Renaissance of Information Theory for applications like noisy channel communication [cover1999elements]; however in the era deep learning, it presents a challenge as gradients cannot directly flow through layers that use vector quantization during backpropagation.

In deep learning, vector quantization is largely used in the eponymous Vector Quantized-Variational AutoEncoder (VQ-VAE) [vqvae]. A VQ-VAE is an AutoEncoder with a vector quantization layer between the encoder's output and decoder's input, thereby quantizing the learned representation at the bottleneck. While VQ-VAEs are ubiquitous in state-of-the-art generative modeling [ldm; @jukebox; @sora], their gradients cannot flow from the decoder to the encoder uninterrupted as they must pass through a non-differentiable vector quantization layer.

A solution to the non-differentiability problem is to approximate gradients via a "straight-through estimator" (STE) [ste]. During backpropagation, the STE copies and pastes the gradients from the decoder's input to the encoder's output, thereby skipping the quantization operation altogether. However, this approximation can lead to poor-performing models and codebook collapse: a phenomena where a large percentage of the codebook converge to zero norm and are unused by the model [fsq]. Even if codebook collapse does not occur, the codebook is often under-utilized, thereby limiting the information capacity of the VQ-VAEs's bottleneck [jukebox].

<figure id="fig:rotation_trick_method" data-latex-placement="t">
<embed src="figures/v4_method.pdf" style="width:100.0%" />
<figcaption><span>Illustration of the rotation trick. In the forward pass, encoder output <span class="math inline">\(e\)</span> is rotated and rescaled to <span class="math inline">\(q_1\)</span>. For simplicity, the rotations of other encoder outputs are not shown. In the backward pass, the gradient at <span class="math inline">\(q_1\)</span> moves to <span class="math inline">\(e\)</span> so that the angle between <span class="math inline">\(\nabla_{q_1} \mathcal{L}\)</span> and <span class="math inline">\(q_1\)</span> is preserved. Now, points within the same codebook region receive different gradients depending on their relative angle and magnitude to the codebook vector. For example, points with high angular distance can be <em>pushed</em> into new codebook regions, thereby increasing codebook utilization.</span></figcaption>
</figure>

r0.40

input example $x$ $e \gets \text{Encoder}(x)$ $q \gets$ nearest codebook vector to $e$ [$R \gets$ rotation matrix that aligns $e$ to $q$]{style="color: finalblue"} [$\tilde{q} \gets \text{stop-gradient}\left[\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}R\right]e$]{style="color: finalblue"} $\tilde{x} \gets \text{Decoder}($[$\tilde{q}$]{style="color: finalblue"}$)$ loss $\gets \mathcal{L}(x, \tilde{x})$ loss

In this work, we propose an alternate way to propagate gradients through the vector quantization layer in VQ-VAEs. For a given encoder output $e$ and nearest codebook vector $q$, we smoothly transform $e$ to $q$ via a rotation and rescaling linear transformation and then send this output---rather than the direct result of the codebook lookup---to the decoder. As the input to the decoder, $\tilde{q}$, is now treated as a smooth linear transformation of $e$, gradients flow back from the decoder to the encoder unimpeded. To avoid differentiating through the rotation and rescaling, we treat both as constants with respect to $e$ and $q$. We explain why this choice is necessary in [8.7](#appx:detach){reference-type="ref+Label" reference="appx:detach"}. Following the convention of @vae, we call this restructuring "the rotation trick." It is illustrated in [1](#fig:rotation_trick_method){reference-type="ref+Label" reference="fig:rotation_trick_method"} and described in [\[alg:rotation_trick\]](#alg:rotation_trick){reference-type="ref+Label" reference="alg:rotation_trick"}.

The rotation trick does not change the output of the VQ-VAE in the forward pass. However, during the backward pass, it transports the gradient $\nabla_q \mathcal{L}$ at $q$ to become the gradient $\nabla_e \mathcal{L}$ at $e$ so that the angle between $q$ and $\nabla_q \mathcal{L}$ *after* the vector quantization layer equals the angle between $e$ and $\nabla_e \mathcal{L}$ *before* the vector quantization layer. Preserving this angle encodes relative angular distances and magnitudes into the gradient and changes how points within the same codebook region are updated.

The STE applies the same update to all points within the same codebook region, maintaining their relative distances. However as we will show in [4.3](#sec:voronoi_analysis){reference-type="ref+Label" reference="sec:voronoi_analysis"}, the rotation trick can push points within the same codebook region farther apart---or pull them closer together---depending on the direction of the gradient vector. The former capability can correspond to increased codebook usage while the latter to lower quantization error. In the context of lossy compression, both capabilities are desirable for reducing the distortion and increasing the information capacity of the vector quantization layer.

When applied to several open-source VQ-VAE repositories, we find the rotation trick substantively improves reconstruction performance, increases codebook usage, and decreases the distance between encoder outputs and their corresponding codebook vectors. For instance, training the VQGAN from @ldm on ImageNet [imagenet] with the rotation trick improves reconstruction FID from 5.0 to 1.1, reconstruction IS from 141.5 to 200.2, increases codebook usage from 2% to 27%, and decreases quantization error by two orders of magnitude.

# Related Work

Many researchers have built upon the seminal work of @vqvae to improve VQ-VAE performance. While non-exhaustive, our review focuses on methods that address training instabilities caused by the vector quantization layer. We partition these efforts into two categories: (1) methods that sidestep the STE and (2) methods that improve codebook-model interactions.

**Sidestepping the STE.** Several prior works have sought to fix the problems caused by the STE by avoiding deterministic vector quantization. @gumbelvq employ the Gumbel-Softmax trick [gumbel] to fit a categorical distribution over codebook vectors that converges to a one-hot distribution towards the end of training, @gautam2023soft quantize using a convex combination of codebook vectors, and @takida2022sq employ stochastic quantization. Unlike the above that cast vector quantization as a distribution over codebook vectors, @huh2023straightening propose an alternating optimization where the encoder is optimized to output representations close to the codebook vectors while the decoder minimizes reconstruction loss from a fixed set of codebook vector inputs. While these approaches sidestep the training instabilities caused by the STE, they can introduce their own set of problems and complexities such as low codebook utilization at inference and the tuning of a temperature schedule [zhang2023regularized]. As a result, many applications and research papers continue to employ VQ-VAEs that are trained using the STE [ldm; @maskgit; @huang2023towards; @zhu2023designing; @dong2023peco].

**Codebook-Model Improvements.** Another way to attack codebook collapse or under-utilization is to change the codebook lookup. Rather than use Euclidean distance, @vitvqgan employ a cosine similarity measure, @goswami2024hypervq a hyperbolic metric, and @lee2022autoregressive stochastically sample codes as a function of the distance between the encoder output and codebook vectors. Another perspective examines the learning of the codebook. @splitting split high-usage codebook vectors, @jukebox [lancucki2020robust; @zheng2023online] resurrect low-usage codebook vectors throughout training, @dynamiccodebook dynamically selects one of $m$ codebooks for each datapoint, and @fsq [bsq; @lfq; @chiu2022self] fix the codebook vectors to an *a priori* geometry and train the model without learning the codebook at all. Other works propose loss penalties to encourage codebook utilization. @zhang2023regularized add a KL-divergence penalty between codebook utilization and a uniform distribution while @lfq add an entropy loss term to penalize low codebook utilization. While effective at targeting specific training difficulties, as each of these methods continue to use the STE, the training instability caused by this estimator persist. Most of our experiments in [5](#sec:experiments){reference-type="ref+Label" reference="sec:experiments"} implement a subset of these approaches, and we find that replacing the STE with the rotation trick further improves performance.

# Straight Through Estimator (STE) {#sec:ste_gradients}

In this section, we review the Straight-Through Estimator (STE) and visualize its effect on the gradients. We then explore two STE alternatives that---at first glance---appear to correct the approximation made by the STE.

For notation, we define a sample space $\mathcal{X}$ over the input data with probability distribution $p$. For input $x \in \mathcal{X}$, we define the encoder as a deterministic mapping that parameterizes a posterior distribution $p_\mathcal{E}(e|x)$. The vector quantization layer, $\mathcal{Q}(\cdot)$, is a function that selects the codebook vector $q \in \mathcal{C}$ nearest to the encoder output $e$. Under Euclidean distance, it has the form: 
$$
\begin{aligned}
        \mathcal{Q}(q=i|e) &= \begin{cases} 1 \text{ if } i = \mathop{\mathrm{arg\,min}}_{1 \leq j \leq |\mathcal{C}|} {   \lVert e -q_j \rVert}_2 \\ 0 \text{ otherwise} \end{cases}
\end{aligned}
$$
 The decoder is similarly defined as a deterministic mapping that parameterizes the conditional distribution over reconstructions $p_\mathcal{D}(\tilde{x}|q)$. As in the VAE [vae], the loss function follows from the ELBO with the KL-divergence term zeroing out as $p_\mathcal{E}(e|x)$ is deterministic and the utilization over codebook vectors is assumed to be uniform. @vqvae additionally add a "codebook loss" term ${   \lVert sg(e) - q \rVert}_2^2$ to learn the codebook vectors and a "commitment loss" term $\beta {   \lVert e - sg(q) \rVert}_2^2$ to pull the encoder's output towards the codebook vectors. $sg$ stands for stop-gradient and $\beta$ is a hyperparameter, typically set to a value in $[0.25, 2]$. For predicted reconstruction $\tilde{x}$, the optimization objective becomes: 
$$
\begin{aligned}
    \mathcal{L}(\tilde{x}) &= {   \lVert x - \tilde{x} \rVert}_2^2 + {   \lVert sg(e) - q \rVert}_2^2 + \beta {   \lVert e - sg(q) \rVert}_2^2
\end{aligned}
$$
 In the subsequent analysis, we focus only on the ${   \lVert x - \tilde{x} \rVert}_2^2$ term as the other two are not functions of the decoder. During backpropagation, the model must differentiate through the vector quantization function $\mathcal{Q}(\cdot)$. We can break down the backward pass into three terms: 
$$
\begin{aligned}
    \frac{\partial \mathcal{L}}{\partial x} &= \frac{\partial \mathcal{L}}{\partial q} \frac{\partial q}{\partial e} \frac{\partial e}{\partial x}
\end{aligned}
$$
 where $\frac{\partial \mathcal{L}}{\partial q}$ represents backpropagation through the decoder, $\frac{\partial q}{\partial e}$ represents backpropagation through the vector quantization layer, and $\frac{\partial e}{\partial x}$ represents backpropagation through the encoder. As vector quantization is not a smooth transformation, $\frac{\partial q}{\partial e}$ cannot be computed and gradients cannot flow through this term to update the encoder in backpropagation.

<figure id="fig:gradient_field" data-latex-placement="t">
<embed src="figures/rebuttal/v2_gradient_field.pdf" style="width:100.0%" />
<figcaption><span>Visualization of how the straight-through estimator (STE) transforms the gradient field for <span class="math inline">\(16\)</span> codebook vectors for (top) <span class="math inline">\(f(x,y) = x^2 + y^2\)</span> and (bottom) <span class="math inline">\(f(x,y) = \log(|\frac{1}{2}x + \tanh(y)|)\)</span>. The STE takes the gradient at the codebook vector <span class="math inline">\((q_x,q_y)\)</span> and “copies-and-pastes” it to all other locations within the same codebook region, forming a “checker-board” pattern in the gradient field. </span></figcaption>
</figure>

To solve the issue of non-differentiability, the STE copies the gradients from $q$ to $e$, bypassing vector quantization entirely. Simply, the STE sets $\frac{\partial q}{\partial e}$ to the identity matrix $I$ in the backward pass: 
$$
\begin{aligned}
    \frac{\partial \mathcal{L}}{\partial x} &= \frac{\partial \mathcal{L}}{\partial q} I \frac{\partial e}{\partial x}
\end{aligned}
$$
 The first two terms $\frac{\partial \mathcal{L}}{\partial q} \frac{\partial q}{\partial e}$ combine to $\frac{\partial \mathcal{L}}{\partial e}$ which, somewhat misleadingly, does not actually depend on $e$. As a consequence, the location of $e$ within the Voronoi partition generated by codebook vector $q$---be it close to $q$ or at the boundary of the region---has no impact on the gradient update to the encoder.

An example of this effect is visualized in [2](#fig:gradient_field){reference-type="ref+Label" reference="fig:gradient_field"} for two example functions. In the STE approximation, the "exact" gradient at the encoder output is replaced by the gradient at the corresponding codebook vector for each Voronoi partition, irrespective of where in that region the encoder output $e$ lies. As a result, the exact gradient field becomes "partitioned" into $16$ different regions---all with the same gradient update to the encoder---for the $16$ vectors in the codebook.

Returning to our question, is there a better way to propagate gradients through the vector quantization layer? At first glance, one may be tempted to estimate the curvature at $q$ and use this information to transform $\frac{\partial q}{\partial e}$ as $q$ moves to $e$. This is accomplished by taking a second order expansion around $q$ to approximate the value of the loss at $e$: 
$$
\begin{aligned}
    \mathcal{L}_e &\approx \mathcal{L}_q + (\nabla_q \mathcal{L})^T(e-q) + \frac{1}{2} (e-q)^T(\nabla_q^2 \mathcal{L})(e-q)
\end{aligned}
$$
 Then we can compute the gradient at the point $e$ instead of $q$ up to second order approximation with: 
$$
\begin{aligned}
    \frac{\partial \mathcal{L}}{\partial e} &\approx \frac{\partial}{\partial e}\left[\mathcal{L}_q + (\nabla_q \mathcal{L})^T(e-q) + \frac{1}{2} (e-q)^T(\nabla_q^2 \mathcal{L})(e-q)\right]\\
    &= \nabla_q \mathcal{L} + (\nabla_q^2 \mathcal{L})(e-q)
\end{aligned}
$$

While computing Hessians with respect to model parameters are typically prohibitive in modern deep learning architectures, computing them with respect to only the codebook is feasible. Moreover as we must only compute $(\nabla_q^2 \mathcal{L})(e-q)$, one may take advantage of efficient Hessian-Vector products implementations in deep learning frameworks [dagréou2024howtocompute] and avoid computing the full Hessian matrix.

Extending this idea a step further, we can compute the exact gradient $\frac{\partial \mathcal{L}}{\partial e}$ at $e$ by making two passes through the network. Let $\mathcal{L}_q$ be the loss with the vector quantization layer and $\mathcal{L}_e$ be the loss without vector quantization, i.e. $q = e$ rather than $q = \mathcal{Q}(e)$. Then one may form the total loss $\mathcal{L} = \mathcal{L}_q + \lambda \mathcal{L}_e$, where $\lambda$ is a small constant like $10^{-6}$, to scale down the effect of $\mathcal{L}_e$ on the decoder's parameters and use a gradient scaling multiplier of $\lambda^{-1}$ to reweigh the effect of $\mathcal{L}_e$ on the encoder's parameters to $1$. As $\frac{\partial q}{\partial e}$ is non-differentiable, gradients from $\mathcal{L}_q$ will not flow to the encoder.

**While seeming to correct the encoder's gradients, replacing the STE with either approach will likely result in worse performance.** This is because computing the exact gradient with respect to $e$ is actually the AutoEncoder [hinton1993autoencoders] gradient, the model that VAEs [vae] and VQ-VAEs [vqvae] were designed to replace given the AutoEncoder's propensity to overfit and difficultly generalizing. Accordingly using either Hessian approximation or exact gradients via a double forward pass will cause the encoder to be trained like an AutoEncoder and the decoder to be trained like a VQ-VAE. This mis-match in optimization objectives is likely another contributing factor to the poor performance we observe for both methods in [\[tab:vqvae\]](#tab:vqvae){reference-type="ref+Label" reference="tab:vqvae"}, and a deeper analysis into these characteristics is presented in [8.3](#appx:hess_anyl){reference-type="ref+Label" reference="appx:hess_anyl"}.

# The Rotation Trick {#sec:rot_trick}

As discussed in [3](#sec:ste_gradients){reference-type="ref+Label" reference="sec:ste_gradients"}, updating the encoder's parameters by approximating, or exactly, computing the gradient at the encoder's output is undesirable. Similarly, the STE appears to lose information: the location of $e$ within the quantized region---be it close to $q$ or far away at the boundary---has no impact on the gradient update to the encoder. Capturing this information, i.e. using the location of $e$ in relation to $q$ to transform the gradients through $\frac{\partial q}{\partial e}$, could be beneficial to the encoder's gradient updates and an improvement over the STE.

Viewed geometrically, we ask how to move the gradient $\nabla_q \mathcal{L}$ from $q$ to $e$, and what characteristics of $\nabla_q \mathcal{L}$ and $q$ should be preserved during this movement. The STE offers one possible answer: move the gradient from $q$ to $e$ so that its direction and magnitude are preserved. However, this paper supplies a different answer: move the gradient so that the angle between $\nabla_q \mathcal{L}$ and $q$ is preserved as $\nabla_q \mathcal{L}$ moves to $e$. We term this approach "the rotation trick", and in [4.3](#sec:voronoi_analysis){reference-type="ref+Label" reference="sec:voronoi_analysis"} we show that preserving the angle between $q$ and $\nabla_q \mathcal{L}$ conveys desirable properties to how points move within the same quantized region.

## The Rotation Trick Preserves Angles {#sec:angle_preservation}

In this section, we formally define the rotation trick. For encoder output $e$, let $q = \mathcal{Q}(e)$ represent the corresponding codebook vector. $\mathcal{Q}(\cdot)$ is non-differentiable so gradients cannot flow through this layer during the backward pass. The STE solves this problem---maintaining the direction and magnitude of the gradient $\nabla_q \mathcal{L}$---as $\nabla_q \mathcal{L}$ moves from $q$ to $e$ with some clever hacking of the backpropagation function in deep learning frameworks: 
$$
\begin{aligned}
    \tilde{q} &= e - \underbrace{(q-e)}_{\text{constant}}
\end{aligned}
$$
 which is a parameterization of vector quantization that sets the gradient at the encoder output to the gradient at the decoder's input. The rotation trick offers a different parameterization: casting the forward pass as a rotation and rescaling that aligns $e$ with $q$:

r0.45 ![image](figures/v3_angle_preservation.pdf){width="45%"}

$$
\begin{aligned}
    \tilde{q} &= \underbrace{\left[\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}R\right]}_{\text{constant}} e
\end{aligned}
$$
 $R$ is the rotation[^1] transformation that aligns $e$ with $q$ and $\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}$ rescales $e$ to have the same magnitude as $q$. Note that both $R$ and $\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}$ are functions of $e$. To avoid differentiating through this dependency, we treat them as fixed constants---or detached from the computational graph in deep learning frameworks---when differentiating. This choice is explained in [8.7](#appx:detach){reference-type="ref+Label" reference="appx:detach"}.

While the rotation trick does not change the output of the forward pass, the backward pass changes. Rather than set $\frac{\partial q}{\partial e} = I$ as in the STE, the rotation trick sets $\frac{\partial q}{\partial e}$ to be a rotation and rescaling transformation: 
$$
\begin{aligned}
    \frac{\partial \tilde{q}}{\partial e} &= \frac{{   \lVert q \rVert}}{{{   \lVert e \rVert}}} R
\end{aligned}
$$
 As a result, $\frac{\partial q}{\partial e}$ changes based on the position of $e$ in the codebook partition of $q$, and notably, the angle between $\nabla_q \mathcal{L}$ and $q$ is preserved as $\nabla_q \mathcal{L}$ moves to $e$. This effect is visualized in [\[fig:rotation_trick\]](#fig:rotation_trick){reference-type="ref+Label" reference="fig:rotation_trick"}. While the STE translates the gradient from $q$ to $e$, the rotation trick rotates it so that the angle between $\nabla_q \mathcal{L}$ and $q$ is preserved. In a sense, the rotation trick and the STE are sibilings. They choose different characteristics of the gradient as desiderata and then preserve those characteristics as the gradient flows around the non-differentiable vector quantization operation to the encoder.

## Efficient Rotation Computation

The rotation transformation $R$ that rotates $e$ to $q$ can be efficiently computed with Householder matrix reflections. We define $\hat{e} = \frac{e}{{   \lVert e \rVert}}$, $\hat{q} = \frac{q}{{   \lVert q \rVert}}$, $\lambda = \frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}$, and $r = \frac{\hat{e} + \hat{q}}{{   \lVert \hat{e} + \hat{q} \rVert}}$. Then the rotation and rescaling that aligns $e$ to $q$ is simply: 
$$
\begin{aligned}
    \tilde{q} &= \lambda R e \\
    &= \lambda (I - 2rr^T + 2\hat{q}\hat{e}^T)e\\
    &= \lambda [e - 2rr^Te + 2\hat{q}\hat{e}^Te]
\end{aligned}
$$
 Due to space constraints, we leave the derivation of this formula to [8.5](#appx:householder){reference-type="ref+Label" reference="appx:householder"}. Parameterizing the rotation in this fashion avoids computing outer products and therefore consumes minimal GPU VRAM. Further, we did not detect a difference in wall-clock time between VQ-VAEs trained with the STE and VQ-VAEs trained with the rotation trick for our experiments in [5](#sec:experiments){reference-type="ref+Label" reference="sec:experiments"}.

## Voronoi Partition Analysis {#sec:voronoi_analysis}

<figure id="fig:voronoi" data-latex-placement="t">
<embed src="figures/v2_voronoi.pdf" style="width:100.0%" />
<figcaption><span>Depiction of how points within the same codebook region change after a gradient update (red arrow) at the codebook vector (orange circle). The STE applies the same update to each point in the same region. The rotation trick modifies the update based on the location of each point with respect to the codebook vector.</span></figcaption>
</figure>

R0.32 ![image](figures/rebuttal/v4_angle_heatmap.pdf){width="32%"}

In the context of lossy compression, vector quantization works well when the distortion, or equivalently quantization error ${   \lVert e-q \rVert}_2^2$, is low and the information capacity---equivalently codebook utilization---is high [cover1999elements]. Later in [5](#sec:experiments){reference-type="ref+Label" reference="sec:experiments"}, we will see that VQ-VAEs trained with the rotation trick have this *desiderata*---often reducing quantization error by an order of magnitude and substantially increasing codebook usage---when compared to VQ-VAEs trained with the STE. However, the underlying reason *why* this occurs is less clear.

In this section, we analyze the effect of the rotation trick by looking at how encoder outputs that are mapped to the same Voronoi region are updated. While the STE applies the same update to all points within the same partition, the rotation trick changes the update based on the location of points within the Voronoi region. It can push points within the same region farther apart or pull them closer together depending on the direction of the gradient vector. The former capability can correspond to increased codebook usage while the latter to lower quantization error.

Let $\theta$ be the angle between $e$ and $q$ and $\phi$ be the angle between $q$ and $\nabla_q \mathcal{L}$. When $\nabla_q \mathcal{L}$ and $q$ point in the same direction, i.e. $-\pi / 2 < \phi < \pi/2$, encoder outputs with large angular distance to $q$ are pushed *farther* away than they would otherwise be moved by the STE update. [\[fig:angle_heatmap\]](#fig:angle_heatmap){reference-type="ref+Label" reference="fig:angle_heatmap"} illustrates this effect. The points with large angular distance ([blue regions]{style="color: 064884"}) move further away from $q$ than the points with low angular distance (ivory regions).

The top right partitions of [3](#fig:voronoi){reference-type="ref+Label" reference="fig:voronoi"} present an example of this effect. The two clusters of points at the boundary---with relatively large angle to the codebook vector---are pushed away while the cluster of points with small angle to the codebook vector move with it. The ability to push points at the boundary out of a quantized region and into another is desirable for increasing codebook utilization. Specifically, codebook utilization improves when points are pushed into the Voronoi regions of previously unused codebook vectors. This capability is not shared by the STE, which moves all points in the same region by the same amount.

When $\nabla_q \mathcal{L}$ and $q$ point in opposite directions, i.e. $\pi / 2 < \phi < 3\pi / 2$, the distance among points within the same Voronoi region decreases as they are pulled towards the location of the updated codebook vector. This effect is visualized in [\[fig:angle_heatmap\]](#fig:angle_heatmap){reference-type="ref+Label" reference="fig:angle_heatmap"} ([green regions]{style="color: 008000"}) and the bottom partitions of [3](#fig:voronoi){reference-type="ref+Label" reference="fig:voronoi"} show an example. Unlike the STE update---that maintains the distances among points---the rotation trick pulls points with high angular distances closer towards the post-update codebook vector. This capability is desirable for reducing the quantization error and enabling the encoder to *lock on* [vqvae] to a target codebook vector.

Taken together, both capabilities can form a push-pull effect that achieves two *desiderata* of vector quantization: increasing information capacity and reducing distortion. Encoder outputs that have large angular distance to the chosen codebook vector are "pushed" to other, possibly unused, codebook regions by outwards-pointing gradients, thereby increasing codebook utilization. Concurrent with this effect, center-pointing gradients will "pull" points loosely clustered around the codebook vector closer together, locking on to the chosen codebook vector and reducing quantization error.

## Further Analysis

The Appendix contains several supplementary analyses. [8.2](#appx:himm_synthetic){reference-type="ref+Label" reference="appx:himm_synthetic"} compares the rotation trick with the STE for a non-convex synthetic example; [8.4](#appx:away_from_origin){reference-type="ref+Label" reference="appx:away_from_origin"} looks at the behavior far away from the origin; and [8.8](#sec:reflection_trick){reference-type="ref+Label" reference="sec:reflection_trick"} analyzes the effect of using a reflection rather than a rotation. Finally, [8.9](#appx:grad_scaling){reference-type="ref+Label" reference="appx:grad_scaling"} examines scaling the gradient's norm by $\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}$ and explores alternatives.

# Experiments {#sec:experiments}

In [4.3](#sec:voronoi_analysis){reference-type="ref+Label" reference="sec:voronoi_analysis"}, we showed the rotation trick enables behavior that would increase codebook utilization and reduce quantization error by changing how points within the same Voronoi region are updated. However, the extent to which these changes will affect applications is unclear. In this section, we evaluate the effect of the rotation trick across many different VQ-VAE paradigms.

We begin with image reconstruction: training a VQ-VAE with the reconstruction objective of @vqvae and later extend our evaluation to the more complex VQGANs [taming], the VQGANs designed for latent diffusion [ldm], and then the ViT-VQGAN [vitvqgan]. Finally, we evaluate VQ-VAE reconstructions on videos using a TimeSformer [timesformer] encoder and decoder. Due to space constraints, the video results are presented in [8.1](#sec:video){reference-type="ref+Label" reference="sec:video"}. In total, our empirical analysis spans 11 different VQ-VAE configurations. For all experiments, aside from handling $\boldsymbol{\frac{\partial q}{\partial e}}$ differently, the models, hyperparameters, and training settings are identical and described in [8.10](#appx:training_settings){reference-type="ref+Label" reference="appx:training_settings"}.

[]{#tab:vqvae label="tab:vqvae"}

## VQ-VAE Evaluation {#sec:vqvae}

We begin with a straightforward evaluation: training a VQ-VAE to reconstruct examples from ImageNet [imagenet]. Following @vqvae, our training objective is a linear combination of the reconstruction, codebook, and commitment loss: 
$$
\begin{aligned}
    \mathcal{L} = {   \lVert x - \tilde{x} \rVert}_2^2 + {   \lVert sg(e) - q \rVert}_2^2 + \beta {   \lVert e - sg(q) \rVert}_2^2
\end{aligned}
$$
 where $\beta$ is a hyperparameter scaling constant. Following convention, we drop the codebook loss term from the objective and instead use an exponential moving average to update the codebook vectors.

**Evaluation Settings.** For $256\times 256 \times 3$ input images, we evaluate two different settings: (1) compressing to a latent space of dimension $32 \times 32 \times 32$ with a codebook size of $1024$ following @vitvqgan and (2) compressing to $64 \times 64 \times 3$ with a codebook size of $8192$ following @ldm. In both settings, we compare with a Euclidean and cosine similarity codebook lookup.

**Evaluation Metrics.** We log both training and validation set reconstruction metrics. Of note, we compute reconstruction FID [fid] and reconstruction IS [is] on reconstructions from the full ImageNet validation set as a measure of reconstruction quality. We also compute codebook usage, or the percentage of codebook vectors that are used in each batch of data, as a measure of the information capacity of the vector quantization layer and quantization error ${   \lVert e-q \rVert}_2^2$ as a measure of distortion.

**Baselines.** Our comparison spans the STE estimator (*VQ-VAE*), stochastic quantization with Gumbel-Softmax [gumbelvq], (*Gumbel VQ-VAE*) the Hessian approximation described in [3](#sec:ste_gradients){reference-type="ref+Label" reference="sec:ste_gradients"} (*VQ-VAE w/ Hessian Approx*), the exact gradient backward pass described in [3](#sec:ste_gradients){reference-type="ref+Label" reference="sec:ste_gradients"} (*VQ-VAE w/ Exact Gradients*), and the rotation trick (*VQ-VAE w/ Rotation Trick*). All methods share the same architecture, hyperparameters, and training settings, and these settings are summarized in [1](#table:vqvae_hparams){reference-type="ref+label" reference="table:vqvae_hparams"} of the Appendix. There is no functional difference among methods in the forward pass; the only differences relates to how gradients are propagated through $\frac{\partial q}{\partial e}$ during backpropagation.

**Results.** [\[tab:vqvae\]](#tab:vqvae){reference-type="ref+Label" reference="tab:vqvae"} displays our findings. We find that using the rotation trick reduces the quantization error---sometimes by an order of magnitude---and improves low codebook utilization. Both results are expected given the Voronoi partition analysis in [4.3](#sec:voronoi_analysis){reference-type="ref+Label" reference="sec:voronoi_analysis"}: points at the boundary of quantized regions are likely pushed to under-utilized codebook vectors while points loosely grouped around the codebook vector are condensed towards it. These two features appear to have a meaningful effect on reconstruction metrics: training a VQ-VAE with the rotation trick substantially improves r-FID and r-IS.

We also see that the Hessian Approximation or using Exact Gradients results in poor reconstruction performance. While the gradients to the encoder are, in a sense, "more accurate", training the encoder like an AutoEncoder [hinton1993autoencoders] likely introduces overfitting and poor generalization. Moreover, the mismatch in training objectives between the encoder and decoder is likely an aggravating factor and partly responsible for both models' poor performance.

[]{#table:vqgan_1 label="table:vqgan_1"}

[]{#table:vqgan_2 label="table:vqgan_2"}

## VQGAN Evaluation {#sec:vqgan}

Moving to the next level of complexity, we evaluate the effect of the rotation trick on VQGANs [taming]. The VQGAN training objective is: 
$$
\begin{aligned}
\mathcal{L}_{\text{VQGAN}} &= \mathcal{L}_{\text{Per}} + {   \lVert sg(e) - q \rVert}_2^2 + \beta {   \lVert e - sg(q) \rVert}_2^2 + \lambda \mathcal{L}_{\text{Adv}}
\end{aligned}
$$
 where $\mathcal{L}_{\text{Per}}$ is the perceptual loss from @johnson2016perceptual and replaces the $L_2$ loss used to train VQ-VAEs. $L_{Adv}$ is a patch-based adversarial loss similar to the adversarial loss in Conditional GAN [conditional_gan]. $\beta$ is a constant that weights the commitment loss while $\lambda$ is an adaptive weight based on the ratio of $\nabla \mathcal{L}_{\text{Per}}$ to $\nabla \mathcal{L}_{\text{Adv}}$ with respect to the last layer of the decoder.

**Experimental Settings.** We evaluate VQGANs under two settings: (1) the paradigm amenable to autoregressive modeling with Transformers as described in @taming and (2) the paradigm suitable to latent diffusion models as described in @ldm. The first setting follows the convolutional neural network and default hyperparameters described in @taming while the second follows those from @ldm. A full description of both training settings is provided in [2](#table:vqgan_hparams){reference-type="ref+label" reference="table:vqgan_hparams"} of the Appendix.

**Results.** Our results are listed in [\[table:vqgan_1\]](#table:vqgan_1){reference-type="ref+Label" reference="table:vqgan_1"} for the first setting and [\[table:vqgan_2\]](#table:vqgan_2){reference-type="ref+Label" reference="table:vqgan_2"} for the second. Similar to our findings in [5.1](#sec:vqvae){reference-type="ref+Label" reference="sec:vqvae"}, we find that training a VQ-VAE with the rotation trick substantially decreases quantization error and improves codebook usage. Moreover, reconstruction performance as measured on the validation set by the total loss, r-FID, and r-IS are improved across both modeling paradigms.

[]{#table:vitvqgan label="table:vitvqgan"}

## ViT-VQGAN Evaluation {#sec:vitvqgan}

Improving upon the VQGAN model, @vitvqgan propose using a ViT [vit] rather than CNN to parameterize the encoder and decoder. The ViT-VQGAN uses factorized codes and $L_2$ normalization on the output and input to the vector quantization layer to improve performance and training stability. Additionally, the authors change the training objective, adding a logit-laplace loss and restoring the $L_2$ reconstruction error to $\mathcal{L}_{\text{VQGAN}}$.

**Experimental Settings.** We follow the open source implementation of <https://github.com/thuanz123/enhancing-transformers> and use the default model and hyperparameter settings for the small ViT-VQGAN. A complete description of the training settings can be found in [\[table:vitvqgan_hparams\]](#table:vitvqgan_hparams){reference-type="ref+Label" reference="table:vitvqgan_hparams"} of the Appendix.

**Results.** [\[table:vitvqgan\]](#table:vitvqgan){reference-type="ref+Label" reference="table:vitvqgan"} summarizes our findings. Similar to our previous results for VQ-VAEs in [5.1](#sec:vqvae){reference-type="ref+Label" reference="sec:vqvae"} and VQGANs in [5.2](#sec:vqgan){reference-type="ref+Label" reference="sec:vqgan"}, codebook utilization and reconstruction metrics are significantly improved; however in this case, the quantization error is roughly the same.

# Limitations

R0.5 ![image](figures/rebuttal/v2_limitation.pdf){width="50%"}

A limitation of the rotation trick can arise when the encoder outputs or codebook vectors are forced to be close to 0 norm (i.e., ${   \lVert e \rVert} \approx 0$ or ${   \lVert q \rVert} \approx 0$). In this case, the angle between $e$ and $q$ may be obtuse. When this happens, the rotation trick will "over-rotate" the gradient $\nabla_q \mathcal{L}$ as it is transported from $q$ to $e$ so that $\nabla_q \mathcal{L}$ and $\nabla_e \mathcal{L}$ now point in different directions (i.e. the cosine of the angle between $\nabla_e \mathcal{L}$ and $\nabla_q \mathcal{L}$ will be negative). An example is visualized in [\[fig:limitation\]](#fig:limitation){reference-type="ref+Label" reference="fig:limitation"}.

This is undesirable because---when the angle between $e$ and $q$ is obtuse---the rotation trick will violate the assumption that when $e \approx q$, $\nabla_q \mathcal{L} \approx \nabla_e \mathcal{L}$, and it will likely result in worse performance than VQ-VAEs trained with the STE. While obtuse angles between $e$ and $q$ are very unlikely---by design, the codebook vectors should be "angularly close" to the vectors that are mapped to them---however, if there is a restriction that forces codewords to have near $0$ norm, then the rotation trick will likely perform worse than the STE.

# Conclusion {#sec:conclusion}

In this work, we explore different ways to propagate gradients through the vector quantization layer of VQ-VAEs and find that preserving the angle---rather than the direction---between the codebook vector and gradient induces desirable effects for how points within the same codebook region are updated. These effects cause a substantial improvement in model performance. Across 11 different settings, we find that training VQ-VAEs with the rotation trick improves their reconstructions. For example, training one of the VQGANs used in latent diffusion with the rotation trick improves r-FID from 5.0 to 1.1 and r-IS from 141.5 to 200.2, reduces quantization error by two orders of magnitude, and increases codebook usage by 13.5x.

### Acknowledgments {#acknowledgments .unnumbered}

We thank Henry Bosch, Benjamin Spector, Dan Biderman, Jordan Juravsky, Mayee Chen, Owen Dugan, Sabri Eyuboglu, and the Hazy Group as a whole for their invaluable feedback and help during revisions of this work. We gratefully acknowledge the support of NIH under No. U54EB020405 (Mobilize), NSF under Nos. CCF2247015 (Hardware-Aware), CCF1763315 (Beyond Sparsity), CCF1563078 (Volume to Velocity), and 1937301 (RTML); US DEVCOM ARL under Nos. W911NF-23-2-0184 (Long-context) and W911NF-21-2-0251 (Interactive Human-AI Teaming); ONR under Nos. N000142312633 (Deep Signal Processing); Stanford HAI under No. 247183; NXP, Xilinx, LETI-CEA, Intel, IBM, Microsoft, NEC, Toshiba, TSMC, ARM, Hitachi, BASF, Accenture, Ericsson, Qualcomm, Analog Devices, Google Cloud, Salesforce, Total, the HAI-GCP Cloud Credits for Research program, the Stanford Data Science Initiative (SDSI), and members of the Stanford DAWN project: Meta, Google, and VMWare. The U.S. Government is authorized to reproduce and distribute reprints for Governmental purposes notwithstanding any copyright notation thereon. Any opinions, findings, and conclusions or recommendations expressed in this material are those of the authors and do not necessarily reflect the views, policies, or endorsements, either expressed or implied, of NIH, ONR, or the U.S. Government.

# Appendix

[]{#table:video label="table:video"}

## Video Evaluation {#sec:video}

Expanding our analysis beyond the image modality, we evaluate the effect of the rotation trick on video reconstructions from the BAIR Robot dataset [bair] and from the UCF101 action recognition dataset [ucf101]. We follow the quantization paradigm used by ViT-VQGAN, but replace the ViT with a TimeSformer [timesformer] video model. Due to compute limitations, both encoder and decoder follow a relatively small TimeSformer model: 8 layers, 256 hidden dimensions, 4 attention heads, and 768 MLP hidden dimensions. A complete description of the architecture, training settings, and hyperparameters are provided in [8.10.4](#appx:video){reference-type="ref+Label" reference="appx:video"}.

**Results.** [\[table:video\]](#table:video){reference-type="ref+Label" reference="table:video"} shows our results. For both datasets, training a TimeSformer-VQGAN model with the STE results in codebook collapse. We explored several different hyperparameter settings; however in all cases, codebook utilization drops to almost 0% within the first several epochs. On the other hand, models trained with the rotation trick do not exhibit any training instability and produce high quality reconstructions as indicated by r-FVD [fvd]. Several non-cherry picked video reconstructions are displayed in [8.10.4](#appx:video){reference-type="ref+Label" reference="appx:video"}.

## Non-Convex Synthetic Example {#appx:himm_synthetic}

r0.4 ![image](figures/rebuttal/himmblau.pdf){width="39%"}

To supplement our analysis in [4.3](#sec:voronoi_analysis){reference-type="ref+Label" reference="sec:voronoi_analysis"}, we include a numerical simulation of vector quantization for minimizing Himmelblau's function ([\[fig:himmblau\]](#fig:himmblau){reference-type="ref+Label" reference="fig:himmblau"}) across 100 gradient updates for the STE and rotation trick gradient estimators to highlight the differences in their behaviors. Our simulation uses an EMA with a decay rate of 0.8 as described in @vqvae to update the codebook vectors and a learning rate of $1e-3$ to update the pre-quantized points. Points for both the STE and the rotation trick simulation use the same random initialization for both codewords and pre-quantized vectors. The only difference is whether the STE or the rotation trick is used as the gradient estimator through the vector quantization operation.

[4](#fig:voronoi_simulation){reference-type="ref+Label" reference="fig:voronoi_simulation"} visualizes our results after 33, 66, and 100 gradient updates. The orange circles represent codebook vectors, the green dots the initial points, and the blue dots the updated points. Contour lines are drawn in each diagram to indicate regions of equal loss, with blue representing regions of low loss and red indicating regions of high loss. Similar to our findings in [5](#sec:experiments){reference-type="ref+Label" reference="sec:experiments"}, we see that the rotation trick clusters points more tightly around each codebook vector when compared to the STE, resulting in lower distortion. Moreover, the codebook vectors more rapidly converge to the four equal local minima in Himmelblau's function, resulting in a lower objective function value when averaged across all points.

<figure id="fig:voronoi_simulation" data-latex-placement="t">
<embed src="figures/rebuttal/voronoi_simulation.pdf" style="width:100.0%" />
<figcaption><span>Synthetic experiment for minimizing Himmelblau’s function with vector quantization using the STE gradient estimator (top row) and the rotation trick (bottom row). The rotation trick more quickly converges to these minima and achieves substantively lower distortion between codewords and pre-quantized points.</span></figcaption>
</figure>

## Hessian Approximation and Exact Gradient Analysis {#appx:hess_anyl}

In this section, we expand our analysis in [3](#sec:ste_gradients){reference-type="ref+Label" reference="sec:ste_gradients"} and offer some intuition for why using exact gradients, or a Hessian approximation of the exact gradients, may convey undesirable characteristics. We begin by showing the Hessian approximates the exact gradient up to second order term with a Taylor series expansion. We can write the loss $\mathcal{L}_e$ exactly as an infinite series of around $q$: 
$$
\begin{aligned}
    \mathcal{L}_e = \mathcal{L}_q + (\nabla_q \mathcal{L})^T(e-q) + \frac{1}{2}(e-q)^T(\nabla^2_q \mathcal{L})(e-q) + \frac{1}{6}(e-q)^T \nabla^3_q \mathcal{L} (e-q,e-q) + ….
\end{aligned}
$$
 so that the loss computed by the Hessian approximation differs from the loss computed with the exact gradients method by the remainder term from truncating the Taylor series expansion after the second term: 
$$
\begin{aligned}
    \{\mathcal{L}_e\}_{\text{Hessian}} &= \mathcal{L}_q + (\nabla_q \mathcal{L})^T(e-q) + \frac{1}{2}(e-q)^T(\nabla^2_q \mathcal{L})(e-q)
\end{aligned}
$$
 When differentiating both of these losses to compute the gradients, the difference between the exact gradient update and the Hessian update is: 
$$
\begin{aligned}
    \frac{\partial \mathcal{L}_e}{\partial e} - \{\frac{\partial \mathcal{L}_e}{\partial e}\}_{\text{Hessian}} &= \frac{\partial}{\partial e}\mathcal{O}({   \lVert e - q \rVert}^3)
\end{aligned}
$$
 where 
$$
\begin{aligned}
    \mathcal{O}({   \lVert e-q \rVert}^3) &= \frac{1}{6}(e-q)^T \nabla^3_q \mathcal{L} (e-q,e-q) + …
\end{aligned}
$$
 The Hessian idea described in [3](#sec:ste_gradients){reference-type="ref+Label" reference="sec:ste_gradients"} approximates the exact gradients to the encoder as if quantization did not occur, i.e. it approximates the gradient used to update the encoder in the original AutoEncoder [hinton1993autoencoders] model.

<figure id="fig:hessian_counter" data-latex-placement="t">
<embed src="figures/rebuttal/v2_hessian_counter_example.pdf" style="width:100.0%" />
<figcaption><span>Examples of how the gradient can change due to the presence of negative curvature or an indefinite Hessian. As the loss in each partition is quadratic, the exact gradient will equal the Hessian approximation. Notice that when <span class="math inline">\(q \approx e\)</span>, <span class="math inline">\(\nabla_q \mathcal{L} \approx \nabla_e \mathcal{L}\)</span> for both the STE and the rotation trick. As the Hessian approximation and exact gradients use the curvature of the loss surface to move <span class="math inline">\(\nabla_q \mathcal{L}\)</span> from <span class="math inline">\(q\)</span> to <span class="math inline">\(e\)</span>, the direction of the gradient can change substantively, even when <span class="math inline">\(q \approx e\)</span>.</span></figcaption>
</figure>

We now explore some instances where the exact gradients, or their Hessian approximation, may produce undesirable behavior in vector quantization. An inductive bias [inductive_bias] for vector quantization to work well is that when $e$ is "close" to $q$, their gradients are also "close", i.e. if $e \approx q$ then $\nabla_e \mathcal{L} \approx \nabla_q \mathcal{L}$. Intuitively, if the distortion between $e$ and $q$ is small---i.e. $q$ is a very good codeword for $e$---then these points should move together during a gradient update. If they do not, the distortion would increase.

This assumption holds for both the STE and Rotation Trick gradients; however, it can be violated by the Hessian approximation or the exact gradient approaches, especially when the curvature around $q$ is negative or the Hessian is indefinite and forms a saddle point.

[5](#fig:hessian_counter){reference-type="ref+Label" reference="fig:hessian_counter"} illustrates three such cases. As both the STE and Rotation Trick do not use the loss surface to move $\nabla_q \mathcal{L}$ from $q$ to $e$, when $q \approx e$, $\nabla_q \mathcal{L} \approx \nabla_e \mathcal{L}$. However, approaches that use the curvature around $q$, such as the Hessian approximation or exact gradients, to either find or approximate the loss at $e$ can have $\nabla_e \mathcal{L}$ point in a very different direction from $\nabla_q \mathcal{L}$, even when $q$ is close to $e$. The top-left and bottom partitions of [5](#fig:hessian_counter){reference-type="ref+Label" reference="fig:hessian_counter"} scatter the gradients as they move from $q$ to the points in these partitions due to negative curvature. A similar effect occurs in the top-right partition of [5](#fig:hessian_counter){reference-type="ref+Label" reference="fig:hessian_counter"} due to the presence of a saddle point.

## Behavior Away From The Origin {#appx:away_from_origin}

<figure id="fig:translated_voronoi" data-latex-placement="t">
<embed src="figures/rebuttal/translation_voronoi_region.pdf" style="width:100.0%" />
<figcaption><span>Depiction of how points within the same codebook region change after a gradient update (red arrow) at the codebook vector (orange circle) when all points are far from the origin. The STE is invariant to the this translation; however as the angle between <span class="math inline">\(e\)</span> and <span class="math inline">\(q\)</span> decreases as these vectors translated away from the origin, the effect of the rotation trick will decrease. In the limit, the rotation trick reduces to the STE.</span></figcaption>
</figure>

R0.30 ![image](figures/rebuttal/translated_origin.pdf){width="30%"}

Unlike the STE, the rotation trick is not invariant to the location of the origin. In this section, we explore this characteristic and its effect on how points within the same Voronoi region are updated. For example, suppose each codebook vector and encoder output in [3](#fig:voronoi){reference-type="ref+Label" reference="fig:voronoi"} were shifted by some constant vector so that each now has all positive components. How would this affect the rotation trick's gradient estimator?

Consider one codebook vector $q$ and one encoder output $e$ separated by angle $\theta$. We define $\hat{q} = q + d$ and $\hat{e} = e + d$ where $d$ is some large displacement vector. Let $\hat{\theta}$ be the angle between $\hat{q}$ and $\hat{e}$. We visualize this example in [\[fig:shifted_origin\]](#fig:shifted_origin){reference-type="ref+Label" reference="fig:shifted_origin"}. From the law of cosines: 
$$
\begin{aligned}
    {   \lVert q - e \rVert}^2 = {   \lVert q \rVert}^2 + {   \lVert e \rVert}^2 - 2 {   \lVert q \rVert} {   \lVert e \rVert} \cos(\theta)
\end{aligned}
$$
 and 
$$
\begin{aligned}
    {   \lVert \hat{q} - \hat{e} \rVert}^2 = {   \lVert q - e \rVert}^2 = {   \lVert \hat{q} \rVert}^2 +  {   \lVert \hat{e} \rVert}^2 - 2 {   \lVert \hat{q} \rVert}{   \lVert \hat{e} \rVert} \cos(\hat{\theta})
\end{aligned}
$$
 Substituting, we find that 
$$
\begin{aligned}
    \cos(\hat{\theta}) = \frac{{   \lVert q \rVert}^2 + {   \lVert e \rVert}^2 - 2 {   \lVert q \rVert} {   \lVert e \rVert} \cos(\theta) - {   \lVert q +d \rVert}^2 - {   \lVert e + d \rVert}^2}{-2 {   \lVert q + d \rVert}{   \lVert e + d \rVert}}
\end{aligned}
$$
 and consider the case when $\hat{q}$ and $\hat{e}$ are far from the origin, i.e.,${   \lVert d \rVert} >> {   \lVert q \rVert}, {   \lVert e \rVert}$. Then we have: 
$$
\begin{aligned}
    \cos(\hat{\theta}) \approx \frac{-2 {   \lVert d \rVert}^2}{-2 {   \lVert d \rVert}^2} = 1
\end{aligned}
$$
 So as $d \rightarrow \infty$, $\hat{\theta} \rightarrow 0$. This implies that $\frac{{   \lVert \hat{q} \rVert}}{{{   \lVert \hat{e} \rVert}}} \rightarrow 1$ and $\hat{R} \rightarrow I$, which is exactly the STE update. As points move away from the origin, the rotation trick smoothly transforms into the STE.

We visualize an example of this effect in [6](#fig:translated_voronoi){reference-type="ref+Label" reference="fig:translated_voronoi"}, where each point from [3](#fig:voronoi){reference-type="ref+Label" reference="fig:voronoi"} is translated by positive ten along each dimension. As illustrated above, the effect for the "push" gradient in the top-right quadrant remains but it's effect is reduced, i.e., more similar to the STE update. The top-left partition becomes a "pull" because the gradient now points towards the origin, so points within this region move closer together. Finally, the gradient in the bottom region no longer points towards the origin, but is now more orthogonal to the codebook vector. As a result, we see more of a rotation applied to the points in this region than the contraction that is depicted in [3](#fig:voronoi){reference-type="ref+Label" reference="fig:voronoi"}.

## HouseHolder Reflection Transformation {#appx:householder}

For any given $e$ and $q$, the rotation $R$ that aligns $e$ with $q$ in the plane spanned by both vectors can be efficiently computed with Householder matrix reflections.

**Definition 1** (Householder Reflection Matrix). *For a unit norm vector $a \in \mathbb{R}^{d}$, $I - 2aa^T \in \mathbb{R}^{d\times d}$ is reflection matrix across the subspace (hyperplane) orthogonal to $a$.*

**Remark 1**. *Let $a,b \in \mathbb{R}^d$ that define hyperplanes $a^\perp$ and $b^\perp$ respectively. Then a reflection across $a^\perp$ followed by a reflection across $b^\perp$ is a rotation of $2 \theta$ in the plane spanned by $a,b$ where $\theta$ is the angle between $a,b$.*

**Remark 2**. *Let $a,b \in \mathbb{R}^d$ with ${   \lVert a \rVert} = {   \lVert b \rVert} = 1$. Define $c = \frac{a + b}{{   \lVert a + b \rVert}}$ as the vector half-way between $a$ and $b$ so that $\angle(a,b) =\theta$ and $\angle(a,c) = \angle(b,c) = \frac{\theta}{2}$. From [1](#def:householder){reference-type="ref+Label" reference="def:householder"}, $(I-2cc^T)$ encodes a reflection across $c^\perp$ and $(I - 2bb^T)$ encodes a reflection across $b^\perp$. From [1](#remark:householder){reference-type="ref+Label" reference="remark:householder"}, $(I - 2bb^T)(I - 2cc^T)$ then corresponds to a rotation of $2(\frac{\theta}{2}) = \theta$ in the plane spanned by $b$ and $c$. As the $\text{span}(b,c) = \text{span}(a,b)$, $(I - 2bb^T)(I - 2cc^T)$ corresponds to a rotation of $\theta$ in the plane spanned by $a$ and $b$. Therefore, $(I - 2bb^T)(I - 2cc^T)a = b$.*

Returning to vector quantization with $q = [\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}} R]e$, we can write $R$ as the product of two Householder reflection matrices that rotates $e$ to $q$ in the plane spanned between them. Without loss of generality, assume $e$ and $q$ are unit norm, and let $\theta$ be the angle between $e$ and $q$. Setting $r = \frac{e+q}{{   \lVert e + q \rVert}}$ and simplifying yields: 
$$
\begin{aligned}
    R &= (I-2qq^T)(I-2rr^T)\\
    &= I - 2qq^T - 2rr^T + 4qq^Trr^T\\
    &= I - 2qq^T - 2rr^T + 4q\left[q^Tr\right]r^T\\
    &= I - 2qq^T - 2rr^T + 4q\left[q^T\frac{e+q}{{   \lVert e+q \rVert}}\right]r^T\\
    &= I - 2qq^T - 2rr^T + 4q\left[\frac{q^Te+q^Tq}{{   \lVert e+q \rVert}}\right]r^T\\
    &= I - 2qq^T - 2rr^T + 4q\left[\frac{{   \lVert q \rVert}{   \lVert e \rVert}\cos \theta+{   \lVert q \rVert}{{   \lVert q \rVert}}}{{   \lVert e+q \rVert}}\right]r^T\\
    &= I - 2qq^T - 2rr^T + 4q\left[\frac{\cos \theta+1}{{   \lVert e+q \rVert}}\right]r^T\\
    &= I - 2qq^T - 2rr^T + 4q\left[\frac{{   \lVert e+q \rVert}^2}{2{   \lVert e+q \rVert}}\right]r^T\\
    &= I - 2qq^T - 2rr^T + \frac{4{   \lVert e+q \rVert}^2}{2{   \lVert e+q \rVert}}qr^T\\
    &= I - 2qq^T - 2rr^T + \frac{4{   \lVert e+q \rVert}^2}{2{   \lVert e+q \rVert}^2}q(e+q)^T\\
    &= I - 2qq^T - 2rr^T + 2qe^T + 2qq^T\\
    &= I - 2rr^T + 2qe^T
\end{aligned}
$$

## Proof the Rotation Trick Preserves Angles {#appx:angle_preservation}

For encoder output $e$ and corresponding codebook vector $q$, we provide a formal proof that the rotation trick preserves the angle between $\nabla_q \mathcal{L}$ and $q$ as $\nabla_q \mathcal{L}$ moves to $e$. Unlike the notation in the main text, which assumes $q \in \mathbb{R}^{d\times1}$, we use batch notation in the following proof to illustrate how the rotation trick works when training neural networks. Specifically, $q\in \mathbb{R}^{b\times d}$ and $R \in \mathbb{R}^{b \times d \times d}$ where $b$ is the number of examples in a batch and $d$ is the dimension of the codebook vector.

**Remark 3**. *The angle between $q$ and $\nabla_q \mathcal{L}$ is preserved as $\nabla_q \mathcal{L}$ moves to $e$.*

*Proof.* With loss of generality, suppose ${   \lVert e \rVert} = {   \lVert q \rVert} = 1$. Then we have 
$$
\begin{aligned}
        q &= eR^T \\
        \frac{\partial q}{\partial e} &= R
\end{aligned}
$$
 The gradient at $e$ will then equal: 
$$
\begin{aligned}
        \nabla_e \mathcal{L} &= \nabla_q \mathcal{L} \left[\frac{\partial q}{\partial e}\right] \\
        &= \nabla_q \mathcal{L} \left[ R\right]
\end{aligned}
$$
 Let $\theta$ be the angle between $q$ and $\nabla_q \mathcal{L}$ and $\phi$ be the angle between $e$ and $\nabla_q \mathcal{L}$. Via the Euclidean inner product, we have: 
$$
\begin{aligned}
        {   \lVert \nabla_q \mathcal{L} \rVert} \cos \theta &= q \left[\nabla_q \mathcal{L}\right]^T \\
        &= eR^T \left[\nabla_q \mathcal{L}\right]^T\\
        &= e \left[\nabla_q \mathcal{L} R\right]^T \\
        &= e \left[\nabla_e \mathcal{L}\right]^T\\
        &= {   \lVert \nabla_q \mathcal{L} \rVert} \cos \phi
\end{aligned}
$$
 so $\theta = \phi$ and the angle between $q$ and $\nabla_q \mathcal{L}$ is preserved as $\nabla_q \mathcal{L}$ moves to $e$. ◻

## Treating $R$ and $\frac{||q||}{||e||}$ as Constants {#appx:detach}

In the rotation trick, we treat $R$ and $\frac{||q||}{||e||}$ as constants and detached from the computational graph during the forward pass of the rotation trick. In this section, we explain why this is the case.

The rotation trick computes the input to the decoder $\tilde{q}$ after performing a non-differentiable codebook lookup on $e$ to find $q$. It is defined as: 
$$
\begin{aligned}
    \tilde{q} &= \frac{||q||}{||e||}Re
\end{aligned}
$$
 As shown in [4](#sec:rot_trick){reference-type="ref+Label" reference="sec:rot_trick"}, $R$ is a function of both $e$ and $q$. However, using the quantization function $\mathcal{Q}(e) = q$, we can rewrite both $\frac{||q||}{||e||}$ and $R$ as a single function of $e$: 
$$
\begin{aligned}
    f(e) &= \frac{{   \lVert \mathcal{Q}(e) \rVert}}{{   \lVert e \rVert}}\left[I - 2\left[\frac{e + \mathcal{Q}(e)}{{   \lVert e + \mathcal{Q}(e) \rVert}}\right]\left[\frac{e + \mathcal{Q}(e)}{{   \lVert e + \mathcal{Q}(e) \rVert}}\right]^T + 2 \mathcal{Q}(e)e^T\right]\\
    &= \frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}R
\end{aligned}
$$
 The rotation trick then becomes 
$$
\begin{aligned}
    \tilde{q} &= f(e)e
\end{aligned}
$$
 and differentiating $\tilde{q}$ with respect to $e$ gives us: 
$$
\begin{aligned}
    \frac{\partial \tilde{q}}{\partial e} &= f'(e)e + f(e)
\end{aligned}
$$
 However, $f'(e)$ cannot be computed as it would require differentiating through $\mathcal{Q}(e)$, which is a non-differentiable codebook lookup. We therefore drop this term and use only $f(e)$ as our approximation of the gradient through the vector quantization layer: $\frac{\partial \tilde{q}}{\partial e} = f(e)$. This approximation conveys more information about the vector quantization operation than the STE, which sets $\frac{\partial \tilde{q}}{\partial e} = I$.

## The Reflection Trick {#sec:reflection_trick}

<figure id="fig:reflection_trick_vectors" data-latex-placement="t">
<embed src="figures/rebuttal/reflection_trick.pdf" style="width:50.0%" />
<figcaption><span>Illustration of how the gradient at <span class="math inline">\(q\)</span> moves to <span class="math inline">\(e\)</span> via the STE, the rotation trick, and the reflection trick. The reflection trick matches the behavior of the rotation trick when the gradient <span class="math inline">\(\nabla_q \mathcal{L}\)</span> is parallel to <span class="math inline">\(q\)</span>. However, it will reverse the components of the gradients orthogonal to <span class="math inline">\(q\)</span> for points in q’s partition. This effect is illustrated in the bottom two rows of the rightmost column.</span></figcaption>
</figure>

<figure id="fig:reflection_trick_voronoi" data-latex-placement="t">
<embed src="figures/rebuttal/reflection_trick_voronoi.pdf" style="width:100.0%" />
<figcaption><span>Depiction of how points within the same codebook region change after a gradient update (red arrow) at the codebook vector (orange circle). The STE applies the same update to each point in the same region. The reflection trick (<a href="#sec:reflection_trick" data-reference-type="ref+Label" data-reference="sec:reflection_trick">8.8</a>) modifies the update based on the location of each point with respect to the codebook vector. Note the top-left region of the reflection trick update, where the points actually move in the opposite direction of the gradient update.</span></figcaption>
</figure>

One may also use a single reflection to align $e$ to $q$, rather than a rotation. For instance, using the notation from [8.5](#appx:householder){reference-type="ref+Label" reference="appx:householder"}, setting $r=\frac{e-q}{{   \lVert e-q \rVert}}$ and reflecting across the plane orthogonal to this vector via the Householder reflection $(I-2rr^T)$ will reflect $e$ to $q$. We denote this reflection as $\tilde{R}$ so that $\tilde{q} = \frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}\tilde{R}e$. We call this approach "the reflection trick."

The reflection trick can result in undesirable behavior during the backward pass. While it replicates the rotation trick when $\nabla_q \mathcal{L}$ is parallel to $q$, as illustrated in the top two rows of [7](#fig:reflection_trick_vectors){reference-type="ref+Label" reference="fig:reflection_trick_vectors"} and the top-right and bottom regions of [8](#fig:reflection_trick_voronoi){reference-type="ref+Label" reference="fig:reflection_trick_voronoi"}, it reflects orthogonal components of the gradient across the hyperplane orthogonal to $e-q$ so that these components are reversed. Simply, if the quantized gradient points "left" then the reflected gradient will point "right", and vice-versa. This behavior is undesirable for points with low distortion, $e \approx q$, because it will cause $e$ to move away from $q$ along the components of the gradient orthogonal to $q$, thereby increasing distortion for two points that are a "good match". The top-left partition of [8](#fig:reflection_trick_voronoi){reference-type="ref+Label" reference="fig:reflection_trick_voronoi"} illustrates one such example. In this case, the gradient pushes the codebook vector "left" while the points in this region are pushed in the opposite direction of the gradient.

We evaluate this effect experimentally following the VQ-VAE evaluation paradigm from [\[tab:vqvae\]](#tab:vqvae){reference-type="ref+Label" reference="tab:vqvae"} and the VQGAN evaluation paradigm from [\[table:vqgan_2\]](#table:vqgan_2){reference-type="ref+Label" reference="table:vqgan_2"}. While we did not train these models to completion due to GPU resource limitations, both paradigms exhibited poor convergence when trained with the reflection trick. Specifically, after one epoch, the validation loss was approximately 3x higher than the rotation trick for both 8192 and 16384 codebook VQGANs in [\[table:vqgan_2\]](#table:vqgan_2){reference-type="ref+Label" reference="table:vqgan_2"}. For the Euclidean codebook model with latent Shape $64\times64\times3$ in [\[tab:vqvae\]](#tab:vqvae){reference-type="ref+Label" reference="tab:vqvae"}, the validation loss was approximately 2x higher than the rotation trick after 15 epochs.

## Gradient Norm Scaling in the Rotation Trick {#appx:grad_scaling}

In this section, we analyze the effect of the $\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}$ term in the rotation trick. While this norm rescaling is necessary to transform $e$ into $q$ during the forward pass, one could avoid the multiplicative factor by instead formulating the rotation trick as: 
$$
\begin{aligned}
    \tilde{q} &= \underbrace{R}_{\text{constant}} e + \underbrace{(q - R e)}_{\text{constant}}
\end{aligned}
$$
 A possible benefit of this latter formulation is that $\frac{\partial q}{\partial e} = R$, an orthogonal transformation with determinant one that does not shrink or expand space by a factor of $\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}$. In this section, we analyze the differences between these two approaches and formulate both as specific instantiations of a more general family of rotation-based gradient approximations.

### Comparison Between $\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}$ and $(q-Re)$

An inductive bias of vector quantization is that when $e \approx q$, then $\nabla_e \mathcal{L} \approx \nabla_q \mathcal{L}$. Simply, when the distortion between $e$ and $q$ is small, the gradient for both $e$ and $q$ should be approximately the same. However when ${   \lVert e \rVert} \approx 0$ and a Euclidean metric is used to determine the closest codebook vector, the angle between $e$ and $q$ can be obtuse as illustrated in [\[fig:limitation\]](#fig:limitation){reference-type="ref+Label" reference="fig:limitation"}. In this instance, the rotation trick will cause the gradient $\nabla_e \mathcal{L}$ to "over-rotate" and point away from $\nabla_q \mathcal{L}$.

Using a grad scaling of $\frac{||q||}{||e||}$ can fix this. When $||e|| \approx 0$ and $||e|| < ||q||$, the norm of the gradient will be scaled up to push $e$ away from the origin. Pushing $e$ away from the origin makes the angle between $e$ and $q$ more of a factor when computing the Euclidean distance: 
$$
\begin{aligned}
    {   \lVert e-q \rVert} &= \sqrt{{   \lVert e \rVert}^2 + {   \lVert q \rVert}^2 - 2 {   \lVert e \rVert}{   \lVert q \rVert}\cos \theta}
\end{aligned}
$$
 so $e$ is more likely to map to a different $q$ that forms an acute angle with it as ${   \lVert e \rVert}$ increases.

Now consider if ${   \lVert q \rVert} \approx 0$ and ${   \lVert e \rVert} > {   \lVert q \rVert}$. When this occurs, the update to $e$ will vanish because $\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}} \approx 0$. This behavior may also be desirable because when $q$ is close to the origin, there's a higher likelihood the angle between $e$ and $q$ would be obtuse.

<figure id="fig:rot_trick_gradient_field" data-latex-placement="t">
<embed src="figures/rebuttal/rot_trick_grad_fields.pdf" />
<figcaption><span>Visualization of how different choices of <span class="math inline">\(\gamma(e)\)</span> in the rotation trick affect the gradient field for (top) <span class="math inline">\(f(x,y) = x^2 + y^2\)</span> and (bottom) <span class="math inline">\(f(x,y) = \log(|\frac{1}{2}x + \tanh(y)|)\)</span>. To prevent cluttered visualizations, the maximum and minimum gradient norms are capped within the gradient field.</span></figcaption>
</figure>

We also explore this factor in ablation experiments for VQ-VAEs and VQGANs. [\[tab:additive_vqvae\]](#tab:additive_vqvae){reference-type="ref+Label" reference="tab:additive_vqvae"} mirrors [\[tab:vqvae\]](#tab:vqvae){reference-type="ref+Label" reference="tab:vqvae"} and summarizes our findings for VQ-VAEs while [\[table:vqgan_additive\]](#table:vqgan_additive){reference-type="ref+Label" reference="table:vqgan_additive"} mirrors [\[table:vqgan_2\]](#table:vqgan_2){reference-type="ref+Label" reference="table:vqgan_2"} and summarizes our findings for the VQGANs used in latent diffusion. In [\[tab:additive_vqvae\]](#tab:additive_vqvae){reference-type="ref+Label" reference="tab:additive_vqvae"}, we do not observe a difference between using $\tilde{q} = \frac{||q||}{||e||}Re$ and $\tilde{q} = Re + (q-Re)$. However, for the VQGAN results in [\[table:vqgan_additive\]](#table:vqgan_additive){reference-type="ref+Label" reference="table:vqgan_additive"}, we find that using the grad scaling factor modestly improves performance.

### General Family of Rotation-Based Gradient Estimators

Generalizing the additive and multiplicative formulations of the rotation trick, we formulate both as specific instantiations of a more general family: 
$$
\begin{aligned}
    \tilde{q} &= \gamma(e)Re + (q-\gamma(e)Re)
\end{aligned}
$$
 where $\gamma(e)$ determines the multiplicative scaling factor. For $\tilde{q} = \frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}Re$, $\gamma(e) = \frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}$ and for $\tilde{q} = Re + (q-Re)$, $\gamma(e) = 1$. However, one can explore other scaling factors such as 
$$
\begin{aligned}
    \gamma(e) &= \frac{1}{8{   \lVert q-e \rVert}^2}
\end{aligned}
$$
 We visualize the gradient fields for different formulations of $\gamma(e)$ in [9](#fig:rot_trick_gradient_field){reference-type="ref+Label" reference="fig:rot_trick_gradient_field"}.

It is almost certain that other formulations of $\gamma(e)$ from the ones we explore in this work would improve the training dynamics or performance of VQ-VAEs. In particular, *a priori* fixing $\gamma(e)$ to satisfy an inductive bias or developing an adaptive scaling factor that dynamically sets $\gamma(e)$ similar to the functions that adapt task weights in multi-task learning throughout training [uw; @gradnorm] are exciting directions for future work.

## Training Settings {#appx:training_settings}

We detail the training settings used in our experimental analysis in [5](#sec:experiments){reference-type="ref+Label" reference="sec:experiments"}. While a text description can be helpful for understanding the experimental settings, our released code should be referenced to fully reproduce the results presented in this work.

### VQ-VAE Evaluation.

[1](#table:vqvae_hparams){reference-type="ref+Label" reference="table:vqvae_hparams"} summarizes the hyperparameters used for the experiments in [5.1](#sec:vqvae){reference-type="ref+Label" reference="sec:vqvae"}. For the encoder and decoder architectures, we use the Convolutional Neural Network described by @taming. The hyperparameters for the cosine similarity codebook lookup follow from @vitvqgan and the hyperparameters for the Euclidean distance codebook lookup follow from the default values set in the Vector Quantization library from <https://github.com/lucidrains/vector-quantize-pytorch>. All models replace the codebook loss with the exponential moving average described in @vqvae with decay = 0.8. The notation for both encoder and decoder architectures is adapted from @taming.

For the Gumbel VQ-VAE baseline, we follow the implementation of <https://github.com/karpathy/deep-vector-quantization> and use the suggested schedule to attenuate the softmax temperature from $1.0$ to $\frac{1}{16}$ over the course of training. Aside from the difference in quantization, i.e. deterministic versus stochastic, the architecture and optimization of the Gumbel VQ-VAE model are identical to the VQ-VAE baseline.

+---------------------------------------+---------------------------------------------------+---------------------------------------------------+
|                                       | Cosine Similarity Lookup                          | Euclidean Lookup                                  |
+:======================================+:=======================:+:=======================:+:=======================:+:=======================:+
| 2-3 (lr)4-5                           | ($1024$, $32$)          | ($8192$, $3$)           | ($1024$, $32$)          | ($8192$, $3$)           |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| Input size                            | $256\times 256\times 3$ | $256\times 256\times 3$ | $256\times 256\times 3$ | $256\times 256\times 3$ |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| Latent size                           | $16\times 16\times 32$  | $64\times64\times 3$    | $16\times 16\times 32$  | $64\times64\times 3$    |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| $\beta$ (commitment loss coefficient) | 1.0                     | 1.0                     | 1.0                     | 1.0                     |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| encoder/decoder channels              | 128                     | 128                     | 128                     | 128                     |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| encoder/decoder channel mult.         | \[1, 1, 2, 2, 4\]       | \[1, 2, 4\]             | \[1, 1, 2, 2, 4\]       | \[1, 2, 4\]             |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| \[Effective\] Batch size              | 256                     | 256                     | 256                     | 256                     |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| Learning rate                         | $1\times 10^{-4}$       | $1\times 10^{-4}$       | $5\times 10^{-5}$       | $5\times 10^{-5}$       |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| Weight Decay                          | $1\times 10^{-4}$       | $1\times 10^{-4}$       | $0$                     | $0$                     |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| Codebook size                         | 1024                    | 8192                    | 1024                    | 8192                    |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| Codebook dimension                    | 32                      | 3                       | 32                      | 3                       |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+
| Training epochs                       | 25                      | 20                      | 25                      | 20                      |
+---------------------------------------+-------------------------+-------------------------+-------------------------+-------------------------+

: Hyperparameters for the experiments in [\[tab:vqvae\]](#tab:vqvae){reference-type="ref+Label" reference="tab:vqvae"}. ($1024$, $32$) indicates a model trained with a codebook size of $1024$ and codebook dimension of $32$. Similarly, $(8192$, $3$) indicates a model trained with codebook size of $8192$ and codebook dimension of $3$. {#table:vqvae_hparams}

### VQGAN Evaluation {#vqgan-evaluation}

[2](#table:vqgan_hparams){reference-type="ref+Label" reference="table:vqgan_hparams"} summarizes the hyperparameters for the VQGAN experiments in [5.2](#sec:vqgan){reference-type="ref+Label" reference="sec:vqgan"}. For the Gumbel VQGAN model, we follow the default hyperparameters and settings from @ldm. Non-cherry picked reconstructions for the models trained in [\[table:vqgan_1\]](#table:vqgan_1){reference-type="ref+Label" reference="table:vqgan_1"} and [\[table:vqgan_2\]](#table:vqgan_2){reference-type="ref+Label" reference="table:vqgan_2"} are depicted in [10](#fig:vqgan_examples){reference-type="ref+Label" reference="fig:vqgan_examples"}. As indicated by the increased r-FID score, the reconstructions out by the VQGAN trained with the rotation trick appear to better reproduce the original image, especially fine details.

<figure id="fig:vqgan_examples" data-latex-placement="t">
<embed src="figures/v2_vqgan_examples.pdf" style="width:100.0%" />
<figcaption><span>Non-cherry picked reconstructions for VQGAN results in <a href="#table:vqgan_1" data-reference-type="ref+Label" data-reference="table:vqgan_1">[table:vqgan_1]</a> and <a href="#table:vqgan_2" data-reference-type="ref+Label" data-reference="table:vqgan_2">[table:vqgan_2]</a>. <em>ROT</em> is an abbreviation for the rotation trick.</span></figcaption>
</figure>

                                   [\[table:vqgan_1\]](#table:vqgan_1){reference-type="ref+Label" reference="table:vqgan_1"} VQGAN   [\[table:vqgan_2\]](#table:vqgan_2){reference-type="ref+Label" reference="table:vqgan_2"} VQGAN   [\[table:vqgan_2\]](#table:vqgan_2){reference-type="ref+Label" reference="table:vqgan_2"} VQGAN
  ------------------------------- ------------------------------------------------------------------------------------------------- ------------------------------------------------------------------------------------------------- -------------------------------------------------------------------------------------------------
  Input size                                                           $256\times 256\times 3$                                                                           $256\times 256\times 3$                                                                           $256\times 256\times 3$
  Latent size                                                         $16\times 16 \times 256$                                                                           $64 \times 64 \times 3$                                                                           $32 \times 32 \times 4$
  Codebook weight                                                               $1.0$                                                                                             $1.0$                                                                                             $1.0$
  Discriminator weight                                                          $0.8$                                                                                            $0.75$                                                                                             $0.6$
  encoder/decoder channels                                                      $128$                                                                                             $128$                                                                                             $128$
  encoder/decoder channel mult.                                           $[1, 1, 2, 2, 4]$                                                                                    $[1, 2, 4]$                                                                                     $[1, 2, 2, 4]$
  \[Effective\] Batch size                                                       48                                                                                                16                                                                                                16
  \[Effective\] Learning rate                                           $4.5 \times 10^{-6}$                                                                              $4.5 \times 10^{-6}$                                                                              $4.5 \times 10^{-6}$
  Codebook size                                                                $1024$                                                                                            $8192$                                                                                            $16384$
  Codebook dimensions                                                           $256$                                                                                              $3$                                                                                               $4$
  Training Epochs                                                          18/50$^\dagger$                                                                                         $4$                                                                                               $4$

  : Hyperparameters for the experiments in [\[table:vqgan_1\]](#table:vqgan_1){reference-type="ref+Label" reference="table:vqgan_1"} and [\[table:vqgan_2\]](#table:vqgan_2){reference-type="ref+Label" reference="table:vqgan_2"}. We implement the rotation trick in the open source <https://github.com/CompVis/taming-transformers> for the experiments in [\[table:vqgan_1\]](#table:vqgan_1){reference-type="ref+Label" reference="table:vqgan_1"} and implement the rotation trick in <https://github.com/CompVis/latent-diffusion> for [\[table:vqgan_2\]](#table:vqgan_2){reference-type="ref+Label" reference="table:vqgan_2"}. In both settings, we use the default hyperparameters. $\dagger$: 18 epochs for ImageNet and 50 epochs for FFHQ & CelebA-HQ. {#table:vqgan_hparams}

### ViT-VQGAN Evaluation {#vit-vqgan-evaluation}

Our experiments in [5.3](#sec:vitvqgan){reference-type="ref+Label" reference="sec:vitvqgan"} use the ViT-VQGAN implemented in the open source repository <https://github.com/thuanz123/enhancing-transformers>. The default hyperparameters follow those specified by @vitvqgan, and our experiments use the default architecture settings specified by the ViT small model configuration file.

We depict several reconstructions in [11](#fig:vitvqgan_examples){reference-type="ref+Label" reference="fig:vitvqgan_examples"} and see that the ViT-VQGAN trained with the rotation trick is able to better replicate small details that the ViT-VQGAN trained with the STE misses. This is expected as the rotation trick drops r-FID from 29.2 to 11.2 as shown in [\[table:vitvqgan\]](#table:vitvqgan){reference-type="ref+Label" reference="table:vitvqgan"}.

<figure id="fig:vitvqgan_examples" data-latex-placement="t">
<div class="minipage">
<p><span id="table:vitvqgan_hparams" data-label="table:vitvqgan_hparams"></span></p>
<table>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;">ViT-VQGAN Settings</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Input size</td>
<td style="text-align: center;"><span class="math inline">\(256\times 256\times 3\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Patch size</td>
<td style="text-align: center;"><span class="math inline">\(8\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Encoder / Decoder Hidden Dim</td>
<td style="text-align: center;"><span class="math inline">\(512\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Encoder / Decoder MLP Dim</td>
<td style="text-align: center;"><span class="math inline">\(1024\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Encoder / Decoder Hidden Depth</td>
<td style="text-align: center;"><span class="math inline">\(8\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Encoder / Decoder Hidden Num Heads</td>
<td style="text-align: center;"><span class="math inline">\(8\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Codebook Dimension</td>
<td style="text-align: center;"><span class="math inline">\(32\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Codebook Size</td>
<td style="text-align: center;"><span class="math inline">\(8192\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Codebook Loss Coefficient</td>
<td style="text-align: center;">1.0</td>
</tr>
<tr>
<td style="text-align: left;">Log Laplace loss Coefficient</td>
<td style="text-align: center;">0.0</td>
</tr>
<tr>
<td style="text-align: left;">Log Gaussian Coefficient</td>
<td style="text-align: center;">1.0</td>
</tr>
<tr>
<td style="text-align: left;">Perceptual loss Coefficient</td>
<td style="text-align: center;">0.1</td>
</tr>
<tr>
<td style="text-align: left;">Adversarial loss Coefficient</td>
<td style="text-align: center;">0.1</td>
</tr>
<tr>
<td style="text-align: left;">[Effective] Batch size</td>
<td style="text-align: center;">32</td>
</tr>
<tr>
<td style="text-align: left;">Learning rate</td>
<td style="text-align: center;"><span class="math inline">\(1\times 10^{-4}\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Weight Decay</td>
<td style="text-align: center;"><span class="math inline">\(1\times 10^{-4}\)</span></td>
</tr>
<tr>
<td style="text-align: left;">Training epochs</td>
<td style="text-align: center;">10</td>
</tr>
</tbody>
</table>
</div>
<div class="minipage">
<embed src="figures/v2_vitvqgan_examples.pdf" />
</div>
<figcaption>Non-cherry picked reconstructions for ViT-VQGAN results in <a href="#table:vitvqgan" data-reference-type="ref+Label" data-reference="table:vitvqgan">[table:vitvqgan]</a>. <em>ROT</em> is an abbreviation for the rotation trick.</figcaption>
</figure>

### TimeSformer Video Evaluation {#appx:video}

We use the Hugging Face implementation of the TimeSformer from <https://huggingface.co/docs/transformers/en/model_doc/timesformer> and the ViT-VQGAN vector quantization layer from <https://github.com/thuanz123/enhancing-transformers>. We loosely follow the hyperparameters listed in @vitvqgan and implement a small TimeSformer encoder and decoder due to GPU VRAM constraints. We reuse the dataloading functions of both BAIR Robot Pushing and UCF101 dataloaders from @videogpt at <https://github.com/wilson1yan/VideoGPT>. A complete description of the settings we use for the experiments in [8.1](#sec:video){reference-type="ref+Label" reference="sec:video"} are listed in [3](#table:video_hparams){reference-type="ref+Label" reference="table:video_hparams"}.

We also visualize the reconstructions for the TimeSformer-VQGAN trained with the rotation trick and the STE. [12](#fig:bair_examples){reference-type="ref+Label" reference="fig:bair_examples"} shows the reconstructions for BAIR Robot Pushing, and [13](#fig:ucf_examples){reference-type="ref+Label" reference="fig:ucf_examples"} shows the reconstructions for UCF101. For both datasets, the model trained with the STE undergoes codebook collapse early into training. Specifically, it learns to only use $\frac{4}{1024}$ of the available codebook vectors for BAIR Robot Pushing and $\frac{2}{2048}$ for UCF101 in a batch of 2 input examples. Small manual tweaks to the architecture and training hyperparameters did not fix this issue.

In contrast, VQ-VAEs trained with the rotation trick do not manifest this training instability. Instead, codebook usage is relatively high---at 43% for BAIR Robot Pushing and 30% for UCF101---and the reconstructions accurately match the input, even though both encoder and decoder are very small video models.

<figure id="fig:bair_examples" data-latex-placement="t">
<embed src="figures/v2_bair_video_examples.pdf" style="width:100.0%" />
<figcaption><span>BAIR Robot Pushing reconstruction examples. While the model trains on 16 video frames at a time, we only visualize 4 at a time in this figure. The model trained with the STE undergoes codebook collapse, using 4 out of the 1024 codebook vectors for reconstruction and therefore crippling the information capacity of the vector quantization layer. On the other hand, the VQ-VAE trained with the rotation trick instead uses an average of 441 of the 1024 codebook vectors in each batch of 2 example videos.</span></figcaption>
</figure>

<figure id="fig:ucf_examples" data-latex-placement="t">
<embed src="figures/ucf_video_examples.pdf" style="width:100.0%" />
<figcaption><span>UCF-101 reconstruction examples. While the model trains on 16 video frames at a time, we only visualize 4 at a time in this figure. The model trained with the STE undergoes codebook collapse, using approximately 2 out of the 2048 codebook vectors for reconstruction and therefore crippling the information capacity of the vector quantization layer. The VQ-VAE trained with the rotation trick instead uses an average of 615 of the 2048 codebook vectors in each batch of 2 example videos.</span></figcaption>
</figure>

+------------------------------------+-----------------------------------------------------------------------+
|                                    | TimeSformer-VQGAN Settings                                            |
+:===================================+:===============================:+:===================================:+
| 2-3                                | BAIR Robot Pushing              | UCF101 Action Recognition           |
+------------------------------------+---------------------------------+-------------------------------------+
| Input size                         | $16 \times 64\times 64\times 3$ | $16 \times 128 \times 128 \times 3$ |
+------------------------------------+---------------------------------+-------------------------------------+
| Patch size                         | $2$                             | $4$                                 |
+------------------------------------+---------------------------------+-------------------------------------+
| Encoder / Decoder Hidden Dim       | $256$                           | $256$                               |
+------------------------------------+---------------------------------+-------------------------------------+
| Encoder / Decoder MLP Dim          | $768$                           | $768$                               |
+------------------------------------+---------------------------------+-------------------------------------+
| Encoder / Decoder Hidden Depth     | $8$                             | $8$                                 |
+------------------------------------+---------------------------------+-------------------------------------+
| Encoder / Decoder Hidden Num Heads | $4$                             | $4$                                 |
+------------------------------------+---------------------------------+-------------------------------------+
| Codebook Dimension                 | $32$                            | $32$                                |
+------------------------------------+---------------------------------+-------------------------------------+
| Codebook Size                      | $1024$                          | $2048$                              |
+------------------------------------+---------------------------------+-------------------------------------+
| Codebook Loss Coefficient          | 1.0                             | 1.0                                 |
+------------------------------------+---------------------------------+-------------------------------------+
| Log Laplace loss Coefficient       | 0.0                             | 0.0                                 |
+------------------------------------+---------------------------------+-------------------------------------+
| Log Gaussian Coefficient           | 1.0                             | 1.0                                 |
+------------------------------------+---------------------------------+-------------------------------------+
| Perceptual loss Coefficient        | 0.1                             | 0.1                                 |
+------------------------------------+---------------------------------+-------------------------------------+
| Adversarial loss Coefficient       | 0.1                             | 0.1                                 |
+------------------------------------+---------------------------------+-------------------------------------+
| \[Effective\] Batch size           | 24                              | 20                                  |
+------------------------------------+---------------------------------+-------------------------------------+
| Learning rate                      | $1\times 10^{-4}$               | $4.5\times 10^{-6}$                 |
+------------------------------------+---------------------------------+-------------------------------------+
| Weight Decay                       | $1\times 10^{-4}$               | $1\times 10^{-4}$                   |
+------------------------------------+---------------------------------+-------------------------------------+
| Training epochs                    | 30                              | 3                                   |
+------------------------------------+---------------------------------+-------------------------------------+

: Hyperparameters for the experiments in [\[table:video\]](#table:video){reference-type="ref+Label" reference="table:video"}. A TimeSformer [timesformer] is used for the Encoder and Decoder architecture as implemented at <https://huggingface.co/docs/transformers/en/model_doc/timesformer>. The vector quantization layer between Encoder and Decoder follow from @vitvqgan as implemented in <https://github.com/thuanz123/enhancing-transformers>. {#table:video_hparams}

### Creation of Voronoi Region Figure

In this section, we describe the creation of [3](#fig:voronoi){reference-type="ref+Label" reference="fig:voronoi"} as well as the other figures that use this format. For the top-right and bottom partitions, we fix the codebook to a set of preset values and sample pre-quantized points from four different Gaussian distributions. For the pre-quantized points in the top-left partition, we manually set them to form a crescent shape around the codeword.

We similarly fix constant gradient vectors for each partition, and apply them to the pre-quantized points after transformation by the STE, i.e. simply moving the gradient to each pre-quantized point in the quantized region, or by the rotation trick, i.e. rotating the gradient based on the angle between the pre-quantized point and closest codebook vector and rescaling appropriately. We multiply the gradient by a small constant---the learning rate---and then apply the gradient to each pre-quantized point. We repeat the above 25 times, at each point re-computing the angle and magnitude between the pre-quantized point and the codebook vector for the rotation trick update. For simplicity, we do not update the codebook vectors themselves or recompute codebook regions throughout the numerical simulation.

## Comparison within Generative Modeling Applications

Absent from our work is an analysis on the effect of VQ-VAEs trained with the rotation trick on down-stream generative modeling applications. We see this comparison as outside the scope of this work and do not claim that improving reconstruction metrics, codebook usage, or quantization error in "Stage 1" VQ-VAE training will lead to improvements in "Stage 2" generative modeling applications.

While poor reconstruction performance will clearly lead to poor generative modeling, recent work [lfq] suggests that---at least for autoregressive modeling of codebook sequences with MaskGit [maskgit]---the connection between VQ-VAE reconstruction performance and downstream generative modeling performance is non-linear. Specifically, increasing the size of the codebook past a certain amount will improve VQ-VAE reconstruction performance but make downstream likelihood-based geneative modeling of codebook vectors more difficult.

We believe this nuance may extend beyond MaskGit, and that the *desiderata* for likelihood-based generative models will likely be different than that for score-based generative models like diffusion. It is even possible that different preferences appear within the same class. For example, left-to-right autoregressive modeling of codebook elements with Transformers [transformers] may exhibit different preferences for Stage 1 VQ-VAE models than those of MaskGit.

These topics deserve a deep, and rich, analysis that we would find difficult to include within this work as our focus is on propagating gradients through vector quantization layers. As a result, we entrust the exploration of these questions to future work.

## Gradient Estimators as Parallel Transport

In this section, we analyze the STE and the rotation trick through the lens of differential geometry, specifically as the parallel transport of the gradient $\nabla_q \mathcal{L}$ vector from the codeword $q$ to the encoder output $e$. For this analysis in this section, we only consider the rotational component $R_\theta$ of the rotation trick, not the rescaling by $\frac{{   \lVert q \rVert}}{{   \lVert e \rVert}}$.

### Background on Hyperspherical Coordinates {#sec:sph_coords}

Hyperspherical coordinate systems are ubiquitous in applications of math and physics, where certain formulas become greatly simplified by parameterizing the location of points by the radius and angles to coordinate axes. An familiar instantiation of the hyperspherical coordinate system may be polar coordinates with radial component $r$ and polar angle $\theta$: 
$$
\begin{aligned}
    x &= r \cos \theta \\
    y &= r \sin \theta
\end{aligned}
$$
 or the instantiation of the hyperspherical coordinate system for three dimensions, otherwise known as spherical coordinates, with radial component $r$, polar angle $\theta$ and azimuthal angle $\phi$: 
$$
\begin{aligned}
    x &= r \cos \theta \\
    y &= r \sin \theta \cos \phi\\ 
    z &= r \sin \theta \sin \phi
\end{aligned}
$$

More generally, hyperspherical coordinates are composed by a radial coordinate $r$ and $d-1$ angular coordinates $\theta_1, ... , \theta_{d-1}$ where $\theta_1, ... \theta_{d-2}$ are supported over $[0, \pi]$ while $\theta_d{-1}$ ranges from $[0, 2\pi]$. We outline one common conversion from Cartesian coordinates to hyperspherical coordinates below, and other conversions are equivalent up to permutation of the coordinate axes: 
$$
\begin{aligned}
    x_1 &= r \cos(\theta_1) \\
    x_2 &= r \sin(\theta_1) \cos(\theta_2) \\
    x_3 &= r \sin(\theta_1)\sin(\theta_2) \cos(\theta_3) \\
    &\vdots\\ 
    x_{d-1} &= r \sin(\theta_1)\cdots\sin(\theta_{d-2})\cos(\theta_{d-1})\\
    x_d &= r\sin(\theta_1)\cdots\sin(\theta_{d-2})\sin(\theta_{d-1})
\end{aligned}
$$
 and the reverse transform from Cartesian coordinates to hyperspherical coordinates: 
$$
\begin{aligned}
    r &= \sqrt{(x_1)^2 + (x_2)^2 + ... + (x_d)^2} \\
    \theta_1 &= \arctan2(\sqrt{(x_d)^2 + ... + (x_2)^2}, x_1)\\
    \theta_2 &= \arctan2(\sqrt{(x_d)^2 + ... + (x_3)^2}, x_2)\\
    &\vdots\\
    \theta_{d-2} &= \arctan2(\sqrt{(x_d)^2 + (x_{d-1})^2}, x_{d-2})\\
    \theta_{d-1} &= \arctan2(\sqrt{(x_d)^2}, x_{d-1})
\end{aligned}
$$
 where $\arctan2(x,y)$ returns the angle measurement in radians over the support $(-\pi, \pi]$ between between $x$ and $y$.\
Unlike the Cartesian coordinate system, the hyperspherical basis vectors are not identical over the entire space; they change with position. For instance, moving outwards along $r$ will increase the length of $\frac{\partial}{\partial \theta^i}$ as an infinitesimal change in $\theta^i$ will now cover a larger arclength distance---i.e. the line segment traveled by changing the angle $\theta^i$---than that same infinitesimal change with a smaller $r$. This effect is visualized for three dimensions in [14](#fig:basis_change){reference-type="ref+Label" reference="fig:basis_change"}.

<figure id="fig:basis_change" data-latex-placement="t">
<embed src="figures/basis_change.pdf" style="width:100.0%" />
<figcaption><span>Visualization of basis vectors at different points under Cartesian (left) and spherical (right) coordinatate systems. Notice that the Cartesian basis vectors do not change from point-to-point; however, the spherical basis vectors change in both direction and magnitude. Even at the same radius, the <span class="math inline">\(\frac{\partial}{\partial \phi}\)</span> coordinate changes based on the azimuth angle <span class="math inline">\(\theta\)</span> because the same infinitesimal change in <span class="math inline">\(\phi\)</span> will result in a longer (or smaller) change in arclength depending on the radius of the circle at latitude <span class="math inline">\(\theta\)</span>.</span></figcaption>
</figure>

At any given point in hyperspherical coordinates $\tilde{p}$, the transformation from Cartesian basis vectors $\frac{\partial}{\partial x^1}, \frac{\partial}{\partial x^2}, ...$ to hyperspherical basis vectors $\frac{\partial}{\partial r}, \frac{\partial}{\partial \theta^1}, ...$ can be computed with the multivariate chain rule: 
$$
\begin{aligned}
    \frac{\partial}{\partial \theta^i} &= \sum_{k=1}^d\frac{\partial x^k}{\partial \theta^i}\frac{\partial}{\partial x^k}
\end{aligned}
$$
 where $\frac{\partial x^i}{\partial \theta^i}$ can be computed from the coordinate transform functions, i.e. $x_1 = r\cos(\theta_1)$. It is typical to express these relationships in a matrix that transforms an arbitrary vector $v$ in Cartesian coordinates at point $p$ to its counterpart in hyperspherical coordinates $\tilde{v}$ at $\tilde{p}$: 
$$
\begin{aligned}
    \begin{bmatrix}
        \frac{\partial}{\partial x^1} & \frac{\partial}{\partial x^2} & \cdots & \frac{\partial}{\partial x^d}
    \end{bmatrix}\underbrace{
    \begin{bmatrix} 
\frac{\partial x^1}{\partial r} & \frac{\partial x^1}{\partial \theta^1} & \cdots & \frac{\partial x^1}{\partial \theta^{d-1}} \\ 
\frac{\partial x^2}{\partial r} & \frac{\partial x^2}{\partial \theta^1} & \cdots & \frac{\partial x^2}{\partial \theta^{d-1}} \\ 
\vdots & \vdots & \ddots & \vdots \\ 
\frac{\partial x^d}{\partial r} & \frac{\partial x^d}{\partial \theta^1} & \cdots & \frac{\partial x^d}{\partial \theta^{d-1}} 
\end{bmatrix}
    }_{\text{The Jacobian } J} &= \begin{bmatrix} \frac{\partial}{\partial r} & \frac{\partial}{\partial \theta^1} & \cdots & \frac{\partial}{\partial \theta^{d-1}} \end{bmatrix}
\end{aligned}
$$
 As illustrated in [14](#fig:basis_change){reference-type="ref+Label" reference="fig:basis_change"}, $J$ does not necessarily have determinant equal to one and changes as a function of position, so the norms of the basis vectors spanning the hyperspherical tangent space change based on position. More generally, this notion of distance is captured by the line element: the length of a line segment resulting from an infinitesimal change along the coordinate axes. The Cartesian line element is given by: 
$$
\begin{aligned}
    ds^2 &= (dx^1)^2 + (dx^2)^2 + ... + (dx^d)^2
\end{aligned}
$$
 while the hyperspherical line element is: 
$$
\begin{aligned}
    ds^2 &= dr^2 + r^2(d\theta^1)^2 + r^2\sin^2\theta_1(d\theta^1)^2+ r^2\left[ \prod_{i=2}^{d-1}\sin^2\theta_i \right](d\theta^{d-1})^2\\
\end{aligned}
$$
 which reflects that distance traveled by small changes in the hyperspherical coordinates "increases" with increasing radius and "decreases" with distance from the equator. To ensure that the norm of the basis vectors does not change during conversion, it is common to renormalize hyperspherical basis vectors to have unit norm for all points. However, a notion of norm is not defined *a priori* for hyperspherical vectors; the metric tensor imposed on this space defines the inner product which in turn defines a sense of arclength.

Using the induced metric from Cartesian coordinates, we can inherit the inner product from Cartesian coordinates on the hyperspherical coordinate system by expressing hyperspherical basis vectors as a linear combination of Cartesian basis vectors and then computing the norm of this resulting vector in the Cartesian tangent space: 
$$
\begin{aligned}
    {   \lVert \frac{\partial}{\partial \theta^i} \rVert} &= \sqrt{{\langle \frac{\partial}{\partial \theta^i} \; , \; \frac{\partial}{\partial \theta^i} \rangle}}\\
    &= \sqrt{\left[\sum_{k=1}^d\frac{\partial x^k}{\partial \theta^i}\frac{\partial}{\partial x^k}\right] \cdot \left[\sum_{j=1}^d\frac{\partial x^j}{\partial \theta^i}\frac{\partial}{\partial x^j}\right]}\\
    &= \sqrt{\sum_{k=1}^d\frac{\partial x^k}{\partial \theta^i}\frac{\partial x^k}{\partial \theta^i}\left[\frac{\partial}{\partial x^k}\cdot\frac{\partial}{\partial x^k} \right]}\\
    &= \sqrt{\sum_{k=1}^d(\frac{\partial x^k}{\partial \theta^i})^2}
\end{aligned}
$$

The first fundamental form gives us the normalization constants: 
$$
\begin{aligned}
    \mathcal{I} &= \begin{bmatrix}
        1^2 & 0 & 0 &... & 0\\
        0 & r^2 & 0 &... & 0\\
        0 & 0 & r^2 \sin^2 \theta_1 & ... & 0\\
        \vdots & \vdots & \vdots & \ddots & \vdots \\
        0 & 0 & 0 &... & r^2\prod_{i=1}^{d-1}sin^2\theta_i\\
    \end{bmatrix}
\end{aligned}
$$
 as the diagonal represents the inner product ${\langle \frac{\partial}{\partial \theta^i} \; , \; \frac{\partial}{\partial \theta^i} \rangle}$, and we would like to renormalize each basis vector to have unit norm: ${   \lVert \frac{\partial}{\partial \theta^i} \rVert} = \sqrt{{\langle \frac{\partial}{\partial \theta^i} \; , \; \frac{\partial}{\partial \theta^i} \rangle}}$. Therefore, our normalized hyperspherical basis vectors $\frac{\partial}{\partial \hat{r}}, \frac{\partial}{\partial \hat{\theta_1}}, ...$ become:

$$
\begin{aligned}
    \frac{\partial}{\partial \hat{r}} &= \frac{\partial}{\partial r}\\
    \frac{\partial}{\partial \hat{\theta}_{i}} &= (\mathcal{I}_{ii})^{-\frac{1}{2}} \frac{\partial}{\partial \theta_i}
\end{aligned}
$$
 Using our convention from earlier, we can now compute the transformation from Cartesian basis vectors to normalized hyperspherical basis vectors: 
$$
\begin{aligned}
    \frac{\partial}{\partial \hat{\theta}^i} &= (\mathcal{I}_{ii})^{-\frac{1}{2}}\sum_{k=1}^d \frac{\partial x^k}{\partial \theta^i} \frac{\partial}{\partial x^k}
\end{aligned}
$$
 to compose the normalized "Jacobian" $\hat{J}$: 
$$
\begin{aligned}
        \begin{bmatrix}\frac{\partial}{\partial x^1} & \frac{\partial}{\partial x^2} & \cdots & \frac{\partial}{\partial x^d}\end{bmatrix} \underbrace{\begin{bmatrix} 
\frac{\partial x^1}{\partial \hat{r}} & \frac{\partial x^1}{\partial \hat{\theta}_1} & \cdots & \frac{\partial x^1}{\partial \hat{\theta}_{d-1}} \\ 
\frac{\partial x^2}{\partial \hat{r}} & \frac{\partial x^2}{\partial \hat{\theta}_1} & \cdots & \frac{\partial x^2}{\partial \hat{\theta}_{d-1}} \\ 
\vdots & \vdots & \ddots & \vdots \\ 
\frac{\partial x^d}{\partial \hat{r}} & \frac{\partial x^d}{\partial \hat{\theta}_1} & \cdots & \frac{\partial x^d}{\partial \hat{\theta}_{d-1}} 
\end{bmatrix}}_{\hat{J}\in SO(d)} &= \begin{bmatrix} \frac{\partial}{\partial \hat{r}} & \frac{\partial}{\partial \hat{\theta}^1} & \cdots & \frac{\partial}{\partial \hat{\theta}^{d-1}} \end{bmatrix}
\end{aligned}
$$
 Rescaling the hyperspherical basis vectors to have unit norm at all points causes the matrix $J$ to become the orthogonal matrix with determinant equal to one $\hat{J}$. This set of $d\times d$ matrices belongs to the group $SO(d)$, which represents the set of $d$-dimensional rotations about the origin. Similarly, the backwards change-of-basis $\hat{J}^{-1} = \hat{J}^T$ converts vectors in hyperspherical coordinates to Cartesian coordinates.

As a result, vectors from the tangent space at $p$ in Cartesian coordinates simply rotate to convert to the normalized tangent space at $\tilde{p}$ in hyperspherical coordinates. Specifically, for a point $\tilde{p} = (r, \theta_1, \theta_2, ..., \theta_{d-1})$ and a vector $\tilde{v} = \tilde{c}_1r + \tilde{c}_2\theta^1 + ... + \tilde{c}_d\theta^{d-1}$, converting $v = c_1x^1 + ... + c_d x^d$ from Cartesian to hyperspherical coordinates is the transformation: 
$$
\begin{aligned}
    \tilde{v} &= \hat{J}^Tv
\end{aligned}
$$
 where $\hat{J}$ operates on vector $v$---i.e. $\hat{J}v$---by first rotating by angle $\tilde{c}_2$ in the $x^1-x^2$ plane (i.e. the $\theta^1$ axis of rotation), then by angle $\tilde{c}_3$ in the $x^2-x^3$ plane (i.e. the $\theta^2$ axis of rotation), so on and so forth until a final rotation by angle $\tilde{c}_d$ in the $x^{d-1}-x^d$ plane (i.e. the $\theta^{d-1}$ axis of rotation). Composing these rotations together leads to a rotation from $\tilde{p}_0 = (1,0,0, ..., 0)$ to $\tilde{p}$: 
$$
\begin{aligned}
    \hat{J}v &= (R_{\tilde{p}_0\rightarrow\tilde{p}})v = (R_{\theta_d}^{x^{d-1}-x^d}\cdots R_{\theta_2}^{x^2-x^3}R^{x^1-x^2}_{\theta_1})v\\
    \hat{J}^{-1}v = \hat{J}^Tv &= (R_{\tilde{p}_0\rightarrow\tilde{p}})^Tv = (R_{\theta_d}^{x^{d-1}-x^d}\cdots R_{\theta_2}^{x^2-x^3}R^{x^1-x^2}_{\theta_1})^Tv = R_{\tilde{p}\rightarrow \tilde{p}_0}v
\end{aligned}
$$
 where we define $R_{\tilde{a} \rightarrow \tilde{b}}$ to be the rotation from $\tilde{a}$ to $\tilde{b}$ as described above and $R_{\theta_i}^{x^i-x^j}$ to be the rotation by angle $\theta_i$ in the $x^i-x^j$ plane. Important for our later discussion on the rotation trick, this rotational characteristic causes moving a fixed vector along a curve in hyperspherical coordinates to rotate in Cartesian coordinates.

**Remark 4**. *Using the renormalized transformation in [\[eqn:1\]](#eqn:1){reference-type="ref+Label" reference="eqn:1"}, a constant vector field $\tilde{v}$ in hyperspherical coordinates corresponds to a rotated vector field in Cartesian coordinates.*

*Proof.* At Cartesian point $p$ and corresponding hyperspherical point $\tilde{p}$: 
$$
\begin{aligned}
        v_p^T\left[R_{\theta_d}^{x^{d-1}-x^d}\cdots R_{\theta_2}^{x^2-x^3}R_{\theta_1}^{x^1-x^2} \right] &= \tilde{v}_{\tilde{p}}^T\\
        \left[R_{\theta_d}^{x^{d-1}-x^d}\cdots R_{\theta_2}^{x^2-x^3}R_{\theta_1}^{x^1-x^2} \right]^T v_p &= \tilde{v}_{\tilde{p}}\\
        \left[R_{\tilde{p} \rightarrow \tilde{p}_0}\right]v_p &= \tilde{v}_{\tilde{p}}
\end{aligned}
$$
 so a constant vector field $\tilde{v}$ in hyperspherical coordinates will correspond to a cartesian vector field where each vector at point $p$ is rotated by the rotation that alights $\tilde{p}$ to $\tilde{p}_0$. ◻

Another important characteristic relates to the metric tensor with normalized hyperspherical basis vectors. We can explicitly compute the induced metric in hyperspherical coordiantes in terms of our renormalized basis vectors: 
$$
\begin{aligned}
    \hat{\mathcal{I}} &= \begin{bmatrix}
        \frac{\partial}{\partial \hat{r}}\cdot\frac{\partial}{\partial \hat{r}} & 0 & 0 &... & 0\\
        0 & \frac{\partial}{\partial \hat{\theta}_1}\cdot \frac{\partial}{\partial \hat{\theta}_1} & 0 &... & 0\\
        0 & 0 & \frac{\partial}{\partial \hat{\theta}_2}\cdot \frac{\partial}{\partial \hat{\theta}_2} & ... & 0\\
        \vdots & \vdots & \vdots & \ddots & \vdots \\
        0 & 0 & 0 &... & \frac{\partial}{\partial \hat{\theta}_{d-1}}\cdot \frac{\partial}{\partial \hat{\theta}_{d-1}}\\
    \end{bmatrix}\\
    &= \begin{bmatrix}
        (\mathcal{I}_{11})^{-1}\frac{\partial}{\partial r}\cdot\frac{\partial}{\partial r} & 0 & 0 &... & 0\\
        0 & (\mathcal{I}_{22})^{-1}\frac{\partial}{\partial \theta_1}\cdot \frac{\partial}{\partial \theta_1} & 0 &... & 0\\
        0 & 0 & (\mathcal{I}_{33})^{-1}\frac{\partial}{\partial \theta_2}\cdot \frac{\partial}{\partial \theta_2} & ... & 0\\
        \vdots & \vdots & \vdots & \ddots & \vdots \\
        0 & 0 & 0 &... & (\mathcal{I}_{dd})^{-1}\frac{\partial}{\partial \theta_{d-1}}\cdot \frac{\partial}{\partial \theta_{d-1}}\\
    \end{bmatrix}\\
        &= \begin{bmatrix}
        (\mathcal{I}_{11})^{-1}(\mathcal{I}_{11}) & 0 & 0 &... & 0\\
        0 & (\mathcal{I}_{22})^{-1}(\mathcal{I}_{22}) & 0 &... & 0\\
        0 & 0 & (\mathcal{I}_{33})^{-1}(\mathcal{I}_{33}) & ... & 0\\
        \vdots & \vdots & \vdots & \ddots & \vdots \\
        0 & 0 & 0 &... & (\mathcal{I}_{dd})^{-1}(\mathcal{I}_{dd})\\
    \end{bmatrix}\\
    &= \begin{bmatrix}
        1 & 0 & 0 &... & 0\\
        0 & 1 & 0 &... & 0\\
        0 & 0 & 1 & ... & 0\\
        \vdots & \vdots & \vdots & \ddots & \vdots \\
        0 & 0 & 0 &... & 1\\
    \end{bmatrix}
\end{aligned}
$$
 which yields the identity matrix. This is perhaps unsurprising: we normalize basis vectors so that $\frac{\partial}{\partial \hat{\theta^i}}\cdot \frac{\partial}{\partial \hat{\theta^i}} = 1$.

Another way to view the renormalized tangent plane transformation is as a change-of-basis in the Cartesian coordiante system, with the basis vectors spanning each tangent space in Cartesian coordinates rotated to align with the directions of hyperspherical basis vectors. Rotating the tangent space at each point in Cartesian coordinates does not change the Euclidean metric tensor---$R^TIR = I$---so it remains the identity. These two formulations are equivalent: renormalizing the basis vectors in the hyperspherical tangent space to have unit norm corresponds to rotating the basis vectors in the Cartesian coordinate system to align with the hyperspherical basis vectors at all points.

### STE as Parallel Transport {#ste_analysis}

From the description of the STE in @ste, a gradient vector $\nabla_q \mathcal{L}$ is transported from $q$ to $e$ during the backwards pass in such a way that its direction and magnitude is preserved. Critically, the curve along which $\nabla_q \mathcal{L}$ is transported is not specified; the effect is to simply "copy-and-paste" the vector from $q$ to $e$.

To use the machinery of calculus, we assume that $\nabla_q \mathcal{L}$ is transported from $q$ to $e$ along **any** smooth curve $\gamma(t)$ running from $q$ to $e$. Along this curve, we define the transport of $\nabla_q \mathcal{L}$ at position $\gamma(t)$ simply as $\nabla_q \mathcal{L}$ to emulate how the STE would move $\nabla_q \mathcal{L}$ from $q$ to $\gamma(t)$. Therefore, the direction and magnitude of $\nabla_q \mathcal{L}$ does not change along the curve $\gamma(t)$. An example of this transport is visualized in [15](#fig:identity_cartesian){reference-type="ref+Label" reference="fig:identity_cartesian"}, and in [5](#remark:ste){reference-type="ref+Label" reference="remark:ste"}, we show this formulation is equivalent to the parallel transport of $\nabla_q \mathcal{L}$ along any curve $\gamma(t)$ from $q$ to $e$ with the Levi-Civita connection.

<figure id="fig:identity_cartesian" data-latex-placement="t">
<embed src="figures/v3_identity_cartesian.pdf" style="width:80.0%" />
<figcaption><span>(top) Visualization of vector transport in Cartesian coordinates and renormalized hyperspherical coordinates along curves <span class="math inline">\(\gamma_1(t)\)</span>, <span class="math inline">\(\gamma_2(t)\)</span> and <span class="math inline">\(\gamma_3(t)\)</span>. Notice the hyperspherical basis changes from point to point. (bottom) Depiction of the transported vector in terms of the basis vectors <span class="math inline">\(\frac{\partial }{\partial x}\)</span> and <span class="math inline">\(\frac{\partial }{\partial y}\)</span> for Cartesian coordinates and <span class="math inline">\(\frac{\partial }{\partial \hat{r}}\)</span> and <span class="math inline">\(\frac{\partial }{\partial \hat{\theta}}\)</span> for hyperspherical coordinates. Notice how the components of <span class="math inline">\(\frac{\partial }{\partial \hat{r}}\)</span> and <span class="math inline">\(\frac{\partial }{\partial \hat{\theta}}\)</span> change for a constant vector field in the Cartesian tangent space.</span></figcaption>
</figure>

**Remark 5**. *The Straight Through Estimator (STE) is equivalent to the parallel transport of $\nabla_q \mathcal{L}$ along any curve connecting $q$ to $e$ with the identity metric tensor in Cartesian coordinates using the Levi-Civita connection.*

*Proof.* A vector field $v$ is parallel transported along a curve $\gamma(t)$ if the covariant derivative of $v$ in the direction of $\dot{\gamma}(t)$ is zero. Informally, the change in the vector field $v$ must exactly match how the basis vectors of the tangent plane change along $\gamma(t)$ to remain "parallel" along the curve: 
$$
\begin{aligned}
        \underbrace{\nabla_{\dot{\gamma}(t)} v = \vec{0}}_{\text{Parallel Transport Condition}}
\end{aligned}
$$

Using the identity metric tensor: 
$$
\begin{aligned}
        g_{ij} = \delta_{ij} = \begin{cases} 0 \text{ if } i \neq j\\ 1 \text{ if } i = j \end{cases}
\end{aligned}
$$
 with the Levi-Civita connection will result in all zero Christoffel symbols: 
$$
\begin{aligned}
        \Gamma^{m}_{ij} &= \frac{1}{2}g^{mk}(\frac{\partial g_{jk}}{\partial x^i} + \frac{\partial g_{ik}}{\partial x^j} - \frac{\partial g_{ij}}{\partial x^k}) = 0
\end{aligned}
$$
 where $g^{mk}$ is the $m,k$ entry of inverse metric tensor. Computing the covariant derivative for a general curve $\gamma(t)$: 
$$
\begin{aligned}
        \nabla_{\dot{\gamma}(t)} v &= \nabla_{\dot{\gamma}_1e_1 + \dot{\gamma_2}e_2 + ... + \dot{\gamma}_de_d} v \\
        &= \sum_{i=1}^d \dot{\gamma}_i \nabla_{e_i}v \\ 
        &= \sum_{i=1}^d \dot{\gamma}_i \frac{\partial}{\partial x^i}(v) \\
        &= \sum_{i=1}^d \underbrace{\dot{\gamma}_i \frac{\partial}{\partial x^i}(v_1e_1 + v_2e_2 + ... + v_de_d)}_{\text{must be equal to 0 for parallel transport}} \\
\end{aligned}
$$
 Considering the $i^{th}$ term in this summation: 
$$
\begin{aligned}
        0 = (\nabla_{\dot{\gamma}(t)}v)^i &= \dot{\gamma}_i \frac{\partial}{\partial x^i}(v_1e_1 + v_2e_2 + ... + v_de_d)\\
        &= \dot{\gamma}_i \frac{\partial}{\partial x^i}\left[v^ke_k \right]\\
        &= \dot{\gamma}_i \left[ \frac{\partial v^k}{\partial x^i} e_k + v^k \frac{\partial e_k}{\partial x^i}\right]\\
        &= \dot{\gamma}_i \left[ \frac{\partial v^k}{\partial x^i} e_k + v^k \Gamma^m_{ik}e_m\right]\\
        &= \dot{\gamma}_i \left[ \frac{\partial v^k}{\partial x^i} e_k \right]\\
\end{aligned}
$$
 For this equation to hold for an arbitrary $\gamma(t)$, $\frac{\partial v_k}{\partial x^i} = 0$ for $1 \leq k,i \leq d$. Therefore, $v_k$ must be a constant, and vector fields along curves must be constant to satisfy the parallel transport criteria.

Pulling this back to the STE, holding $\nabla_q \mathcal{L}$ constant along the curve $\gamma(t)$ from $q$ to $e$ results in a constant vector field along $\gamma(t)$. The covariant derivative of this vector field is zero, and therefore the STE parallel transports $\nabla_q \mathcal{L}$ from $q$ to $e$. ◻

### The Rotation Trick as Parallel Transport

In this section, we analyze the rotation trick through the lens of geometry. As in [8.12.2](#ste_analysis){reference-type="ref+Label" reference="ste_analysis"}, we extend the rotation trick to any smooth curve $\gamma(t)$ connecting $q$ to $e$ and define the transport of $\nabla_q \mathcal{L}$ at $\gamma(t)$ as the rotation trick applied to move $\nabla_q \mathcal{L}$ from $q$ to $\gamma(t)$. This definition allows us to use the structure of calculus, without imposing any prohibitive restrictions on the path taken from $q$ to $e$.

To build visual intuition, [16](#fig:identity_sph){reference-type="ref+Label" reference="fig:identity_sph"} illustrates how the rotation trick transforms an initial vector along three different curves $\gamma_1, \gamma_2, \gamma_3$ in both Cartesian coordinates and hyperspherical coordinates with normalized basis vectors. In Cartesian coordinates, the rotation trick changes the components of the basis vectors during transport to follow a rotation; however in normalized hyperspherical coordinates, the components of this vector during transport are constant because the basis vectors themselves rotate.

<figure id="fig:identity_sph" data-latex-placement="t">
<embed src="figures/v3_identity_sph.pdf" style="width:80.0%" />
<figcaption><span>(top) Visualization of vector transport in hyperspherical coordinates with normalized basis vectors and Cartesian coordinates along curves <span class="math inline">\(\gamma_1(t)\)</span>, <span class="math inline">\(\gamma_2(t)\)</span> and <span class="math inline">\(\gamma_3(t)\)</span>. The vectors along each curve in hyperspherical coordinates <em>rotate</em> to stay constant with respect to the natural rotation of the basis vectors. This same rotation in Cartesian coordinates yields a non-constant vector as the Cartesian basis vectors do not change from point to point. (bottom) Depiction of the transported vector in terms of the basis vectors <span class="math inline">\(\frac{\partial }{\partial \hat{r}}\)</span> and <span class="math inline">\(\frac{\partial }{\partial \hat{\theta}}\)</span> for hyperspherical coordinates and <span class="math inline">\(\frac{\partial }{\partial x}\)</span> and <span class="math inline">\(\frac{\partial }{\partial y}\)</span> for Cartesian coordinates. In the former case, the transported vector remains constant with respect to the normalized basis vectors, while in Cartesian coordinates, the components change along <span class="math inline">\(\gamma_3(t)\)</span>.</span></figcaption>
</figure>

**Remark 6**. *The rotation trick is equivalent to the parallel transport of $\nabla_q \mathcal{L}$ along any curve connecting $q$ to $e$ with the induced metric in hyperspherical coordinates with the normalized transformation described in [\[eqn:1\]](#eqn:1){reference-type="ref+Label" reference="eqn:1"} using the Levi-Civita connection.*

*Proof.* From [\[eqn:2\]](#eqn:2){reference-type="ref+Label" reference="eqn:2"}, the metric tensor in hyperspherical coordinates with normalized basis vectors---equivalently, the cartesian coordinate system with each tangent space rotated to align with the hyperspherical frame at every point---is the identity. Therefore, using the Levi-Civita connection leads to zero Christoffel symbols, and the parallel transport of a vector along any curve keeps the vector constant.

We define $T_pC$ as the tangent space of the Cartesian coordinate system at point $p$ and $T_{\tilde{p}}H$ as the tangent space of the hyperspherical coordinate system with normalized basis vectors at point $\tilde{p}$. It remains to show that for a vector $\nabla_q\mathcal{L} \in T_qC$ and corresponding $\nabla_{\tilde{q}}\tilde{\mathcal{L}} \in T_{\tilde{q}}H$, the transformation of $\nabla_{\tilde{q}}\tilde{\mathcal{L}} \in T_{\tilde{e}}H$ to $T_eC$ will yield $R_{q\rightarrow e} \nabla_q \mathcal{L}$ where $R_{q \rightarrow e}$ is the rotation trick's transformation, i.e. the rotation that rotates $q$ to $e$.

For a vector $\nabla_{\tilde{q}} \tilde{\mathcal{L}}$ in hyperspherical coordinates at point $\tilde{q} = (1, \theta_1, \theta_2, ..., \theta_{d-1})$ and using the normalized change-of-basis in [\[eqn:1\]](#eqn:1){reference-type="ref+Label" reference="eqn:1"}, the corresponding vector $\nabla_{q} \mathcal{L}$ in Cartesian coordinates is: 
$$
\begin{aligned}
    \nabla_{q} \mathcal{L}^T &= \nabla_{\tilde{q}} \tilde{\mathcal{L}}^T \left[\hat{J}^{-1}_{\tilde{q}}\right] \\
    \nabla_{q} \mathcal{L}&= \left[\hat{J}_{\tilde{q}}\right]  \nabla_{\tilde{q}} \tilde{\mathcal{L}} \\
    &= \left[R_{\tilde{p}_0\rightarrow \tilde{q}}\right] \nabla_{\tilde{q}} \tilde{\mathcal{L}}\\
    &= \left[R_{\theta_{d-1}}R_{\theta_{d-2}}\cdots R_{\theta_1}\right] \nabla_{\tilde{q}} \tilde{\mathcal{L}}
\end{aligned}
$$
 and the corresponding vector $\nabla_{\tilde{q}} \tilde{\mathcal{L}}$ at point $\tilde{e}$ is: 
$$
\begin{aligned}
    \nabla_{e} \mathcal{L}^T &= \nabla_{\tilde{q}} \tilde{\mathcal{L}}^T \left[\hat{J}^{-1}_{e}\right]\\
    \nabla_{e} \mathcal{L} &= \left[\hat{J}_{e}\right] \nabla_{\tilde{q}} \tilde{\mathcal{L}} \\
    &= \left[R_{\tilde{p}_0 \rightarrow \tilde{e}}\right] \nabla_{\tilde{q}} \tilde{\mathcal{L}} \\
    &= \left[R_{\tilde{q} \rightarrow \tilde{e}} R_{\tilde{p}_0 \rightarrow \tilde{q}}\right] \nabla_{\tilde{q}} \tilde{\mathcal{L}} \\ 
    &= R_{\tilde{q} \rightarrow \tilde{e}} \left[R_{\tilde{p}_0 \rightarrow \tilde{q}} \nabla_{\tilde{q}} \tilde{\mathcal{L}}\right] \\ 
    &= \left[R_{\tilde{q} \rightarrow \tilde{e}} \right] \nabla_q \mathcal{L}
\end{aligned}
$$
 which is exactly how the rotation trick transforms the vector. Informally, "copy-and-pasting" the vector $\nabla_{\tilde{q}}\tilde{\mathcal{L}}$ from $\tilde{q}$ to $\tilde{e}$ in hyperspherical coordinates with normalized basis vectors corresponds to rotating $\nabla_q \mathcal{L}$ by the rotation that aligns $q$ to $e$ in Cartesian coordinates. ◻

In summary, we consider a geometry where the tangent space is spanned by unit norm basis vectors $\frac{\partial}{\partial \hat{r}}, \frac{\partial}{\partial \hat{\theta}^1}, ..., \frac{\partial}{\partial \hat{\theta}^{d-1}}$ that match the direction of the typical hyperspherical basis vectors $\frac{\partial}{\partial r}, \frac{\partial}{\partial \theta^1}, ..., \frac{\partial}{\partial \hat{\theta}^{d-1}}$. The induced metric tensor is the identity, so the parallel transport of a vector along any curve holds its components constant. Converting a vector $\nabla_q \mathcal{L}$ to this tangent space via the normalized transformation in [\[eqn:1\]](#eqn:1){reference-type="ref+Label" reference="eqn:1"}, parallel transporting the resulting vector from $\tilde{q}$ to $\tilde{e}$, and then converting it back to Cartesian coordinates corresponds exactly to the rotation trick's transformation.

This is a remarkably simple result; the rotation trick and the STE can be viewed as the same operation. Both parallel transport the gradient $\nabla_q \mathcal{L}$ from $q$ to $e$ in a path-independent manner with the Euclidean metric. The only difference is the coordinate system where parallel transport occurs. The STE employs the Cartesian coordinate system while the rotation trick uses the hyperspherical coordinate system with normalized basis vectors.

[^1]: A rotation is defined as a linear transformation so that $RR^T = I$, $R^{-1} = R^T$, and det($R$) = 1.
