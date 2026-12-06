# Introduction

In recent years, vector quantization (VQ) [NIPS2017_7a98af17; @NEURIPS2019_5f8e2fa1] has emerged as a foundational technique in unsupervised representation learning [NEURIPS2020_92d1e1eb; @pmlr-v235-bruce24a] and latent generative models [Rombach_2022_CVPR; @yu2022vectorquantized; @yu2022scaling; @10158503; @wang2023neural; @zhu-etal-2024-generative]. By converting continuous representations into discrete codes, VQ models can effectively identify the inherent structure of data and enable various discrete modeling methods on continuous data, from high-quality image generation [Esser_2021_CVPR] to audio synthesis [efossez2023high]. The recent success of Large Language Models (LLMs) [achiam2023gpt] has highlighted the effectiveness of next-token prediction as a powerful and versatile training objective. Consequently, VQ models are taken as the direct method to transform data from various modalities [zhang-etal-2023-speechgpt; @sun2024autoregressive; @team2024chameleon] or scientific domains [gao2024foldtoken] to discrete sequences for next token prediction training. However, attempts to integrate VQ models as multimodal tokenizers to leverage the scaling laws of LLMs face significant challenges because of the difficulty of expanding the codebook. For example, the Chameleon model [team2024chameleon] constrains its codebook size to $8k$, which is significantly trailing behind the vocabulary size of LLMs (e.g., LLaMA3's vocabulary size is $128k$ [dubey2024llama]).

<figure id="fig:intro" data-latex-placement="t">
<embed src="material/intro1_2_big.pdf" />
<figcaption><strong>Comparison of Vanilla VQ and SimVQ.</strong> (a): (left) Disjoint optimization in Vanilla VQ. Only the nearest codes are updated, resulting in a high percentage of “dead” codes that are not updated. (b): (right) Joint optimization in SimVQ. The entire codebook is updated with a latent basis, ensuring all codes remain active.</figcaption>
</figure>

There is a broad agreement that increasing vocabulary size can consistently improve the performance of LLMs [tao2024scaling]. However, recent studies [Zhu2024ScalingTC] indicate that traditional VQ models often fail to utilize the additional parameters introduced by codebook expansion, leaving most codes inactive during training. The contradiction between codebook expansion and low codebook utilization in VQ models is known as the representation collapse problem [roy2018theory], where increasing the codebook size fails to improve the performance. To address these discrepancies, we conduct a theoretical analysis of the optimization procedure of VQ models and identify that the disjoint optimization of the codebook is the root cause of representation collapse. As illustrated in Fig. [1](#fig:intro){reference-type="ref" reference="fig:intro"}(a), the core mechanism of VQ models involves a nearest-neighbor replacement strategy, where the encoder's output features are replaced by the nearest vector in the codebook to serve as input to the decoder. The indices of the nearest vector are taken as the discrete representation of the data. This nearest-selection operator results in only a subset of codes being updated through gradient descent, while the remaining codes remain unchanged.

Some methods mitigate representation collapse by hand-designing complex optimization strategies, such as stochastic quantization [pmlr-v162-takida22a], distribution penalty [VQWasserstein; @Xiao2023SCVAESC], and codebook reset [zheng2023online] through sophisticated training strategies. Recently, some approaches [yu2022vectorquantized; @mentzer2024finite; @yu2024language] propose to reduce the dimension of the latent space to a very small scale (e.g., 8 v.s. 128) to alleviate the curse of dimensionality, thereby improving the overlap between the encoder's features and the codebook. However, while these methods enhance codebook utilization, they do so at the cost of model capacity, leading to worse performance compared to vanilla VQ models when the codebook size is small or representation collapse is not severe. Another approach, VQGAN-LC [Zhu2024ScalingTC], initializes the codebook with features extracted from the pre-trained CLIP model [pmlr-v139-radford21a] to create a well-structured latent space that better matches the distribution of the encoder output. Nevertheless, the latent space defined by an external pre-trained model limits the model's ability to generalize to diverse datasets and reaches a performance plateau as the codebook size increases. These limitations highlight the need for a more effective method to improve codebook utilization without compromising model capacity or relying on external models.

We critically assess prevalent methodologies and reveal that optimizing the latent space rather than individual code vectors is key to preventing representation collapse. Building on this insight, we introduce a simple yet effective method, termed SimVQ, to directly update the latent space spanned by the codebook by linear transforming the code vectors via a learnable latent basis. Specifically, the vectors in the codebook are reparameterized as a linear combination of the basis in the learnable linear layer $\boldsymbol{W}$: 
$$
\boldsymbol{C} \in \mathbb{R}^{K\times d} \Rightarrow \boldsymbol{CW} ~\text{with}~ \boldsymbol{W} \in \mathbb{R}^{d\times d},
$$
 where $K$ denotes the codebook size and $d$ represents the dimension of latent space. This reparameterization with linear transformation disentangles the optimization of the codebook into two components: the coefficient matrix $\boldsymbol{C}$ and the basis of linear space $\boldsymbol{W}$ respectively. As illustrated in Fig. [1](#fig:intro){reference-type="ref" reference="fig:intro"}(b), by optimizing the basis matrix $\boldsymbol{W}$, the latent space spanned by $\boldsymbol{CW}$ is rotated and stretched to match encoder's output feature. The entire codebook is updated jointly to prevent the representation collapse problem. The simplicity of the proposed method makes it highly portable and easily adaptable for improving VQ-based models across a wide range of domains, requiring only *one linear layer*.

In summary, our contributions to vector quantized models are as follows:

- We theoretically analyze the representation collapse problem in VQ models and reveal that optimizing the latent space spanned by the codebook, rather than individual code vectors, is crucial to addressing this issue.

- We propose a novel method, SimVQ, which reparameterizes the codebook vectors in VQ models via a linear transformation with a learnable latent basis. This simple yet effective approach is highly adaptable and easy to implement, making it broadly applicable across various machine learning contexts.

- We conduct an extensive evaluation of SimVQ across diverse modalities, including image and audio with different model architectures. The results show that SimVQ not only effectively addresses the representation collapse problem by achieving near-complete codebook utilization regardless of the codebook size, but also establishes new state-of-the-art performance. Furthermore, when scaling up the codebook size, SimVQ consistently delivers improved results.

# Related Work

VQ-VAE [NIPS2017_7a98af17] is the pioneering work to encode data into discrete representations. Building on these developments, VQGAN [Esser_2021_CVPR] combines VQ-VAE with adversarial networks to improve the perceptual quality of generated samples and establish a fundamental quantization protocol in latent generative models [Rombach_2022_CVPR; @yu2022scaling; @team2024chameleon]. Many traditional VQ works focus on training a better discrete representation rather than codebook utilization to improve reconstruction performance. For example, RVQ [Lee2022AutoregressiveIG] and MoVQ [Zheng2022HighQualityPI] enhance the reconstruction details with multichannel quantization. However, these methods suffer from a critical issue of representation collapse, as they struggle to scale the codebook size beyond 10k entries, limiting their scalability. In response to this challenge, several approaches have been proposed recently. DALLE [pmlr-v139-ramesh21a] employs the gumbel-softmax trick [DBLP:conf/iclr/JangGP17] and stochastic sampling strategies to activate most codes during training. However, during inference, only a small subset of codes is utilized for quantization [Zhang_2023_CVPR]. Some methods design complex optimization strategies to improve codebook utilization, such as stochastic quantization [pmlr-v162-takida22a], distribution penalty [VQWasserstein; @Xiao2023SCVAESC] and codebook reset [zheng2023online]. @pmlr-v202-huh23a proposes rescaling the vectors in the codebook during training to match the distributions in the latent space. VQGAN-FC [yu2022vectorquantized] introduces a method to map latent vectors into a lower-dimensional space followed by $l_2$ normalization to alleviate representation collapse. FSQ [mentzer2024finite] extends this idea by projecting representations into a reduced-dimensional space, where they are quantized into a small set of fixed values. LFQ [yu2024language], a variant of FSQ, uses binary values for quantized representations, thereby simplifying the encoding process. While these methods improve the codebook utilization, they do so at the cost of model capacity by significantly reducing the dimensionality of latent space (often to as low as 8), leading to worse performance compared to vanilla VQ models when the codebook size is small and representation collapse is not severe. Additionally, VQGAN-LC [Zhu2024ScalingTC] proposes to initialize the codebook using features extracted from the pre-trained CLIP model to avoid representation collapse. However, the reliance on the pre-trained model limits the VQ model's ability to generalize to diverse datasets and results in a performance plateau as the codebook size increases. In contrast, our method, SimVQ, effectively addresses the representation collapse problem with a simple linear layer, without sacrificing model capacity or relying on external pre-trained models.

# Representation Collapse in VQ Models

## Preliminaries

A vector quantized model is typically a reconstructive encoder-decoder architecture that includes a vector quantization layer to convert continuous representations into discrete codes. For simplicity, we represent an image with a single random variable $x$. Formally, the encoder $f_{\theta}$ maps the input image into a latent space, producing a continuous representation $z_{e}=f_{\theta}(x) \in \mathbb{R}^d$. This representation is then quantized using a learnable codebook $\boldsymbol{C}=[q_1,\ldots,q_K]\in \mathbb{R}^{K\times d}$, where $q_i$ is a codebook vector. We define $\delta_{k}\in \{0,1\}^{1\times K}$ as a characteristic (one-hot) vector where only the $k$-th element is $1$, such that $q_k = \delta_{k}\boldsymbol{C}\in \mathbb{R}^{1\times d}$. The quantization layer selects the nearest codebook vector $q_k$ by minimizing the Euclidean distance between $z_e$ and the codebook entries [NIPS2017_7a98af17]: 
$$
\begin{aligned}
    k = \arg\min_{j} \|z_{e}-q_j\|^2_2 = \arg\min_{j} \|z_{e}-\delta_{j}\boldsymbol{C}\|^2_2.
\end{aligned}
$$
 The selected vector $q_k$ is then passed to the decoder $g_{\phi}$ to reconstruct the input image.

To enable gradient propagation through the non-differentiable characteristic vector $\delta_{k}$, the straight-through estimator (STE) [bengio2013estimating] is applied. During the backward pass, the gradient of $z_q=\delta_k \boldsymbol{C}$ is copied to $z_e$ as follows, 
$$
\begin{aligned}
    z_q = \text{sg}(\delta_{k}\boldsymbol{C} - z_e) + z_e,\quad \Rightarrow \frac{\partial z_q}{\partial z_e}=1
\end{aligned}
$$
 where `sg` is the stop gradient operator, ensuring the gradient for $\delta_k \boldsymbol{C}$ is discarded during the backward pass.

The learning objective is the combination of a reconstruction loss and commitment loss that ensures that the encoder commits to an embedding and the encoder's output does not drift: 
$$
\mathcal{L} = \log p(x|z_q) + \|\text{sg}(\delta_{k}\boldsymbol{C})-z_e\|^2_2 + \beta \|\delta_{k}\boldsymbol{C} - \text{sg}(z_e)\|^2_2,
$$
 where $\log p(x|z_q)$ is typically the mean squared error (MSE) loss $\|x-g_{\phi}(z_q)\|^2_2$ for image and audio data.

## Disjoint Optimization of Codebook

In VQ models, only the nearest code is selected and updated via gradient descent. Ideally, all codebook entries should be updated and utilized for decoding. However, experimental evidence shows that only a small fraction of the codebook gets updated and utilized, leading to what is known as the representation collapse problem [roy2018theory]. To investigate the root cause of this issue, we provide a theoretical analysis of the optimization dynamics in VQ models.

Due to the use of the straight-through estimator (STE) for gradient propagation, the codebook $\boldsymbol{C}$ can only be updated through the gradient of the commitment loss, which is defined as: 
$$
\mathcal{L}_{commit}(\boldsymbol{C})=\|z_e - \delta_k\boldsymbol{C}\|_2^2.
$$
 The codebook $\boldsymbol{C}$ is updated according to the following equation, where $\eta$ is the learning rate: 
$$
\begin{aligned}
    &\boldsymbol{C}^{(t+1)} = \boldsymbol{C}^{(t)} + \eta \mathbb{E}_{z_e} \left[\frac{\partial \mathcal{L}_{commit}(\boldsymbol{C}^{(t)})}{\partial \boldsymbol{C}^{(t)}}\right] \\
    &= \boldsymbol{C}^{(t)} - \eta \mathbb{E}_{z_e} \left[\delta_k^T\delta_k\boldsymbol{C}^{(t)}\right] + \eta \mathbb{E}_{z_e} \left[\delta_{k}^{T}z_e\right]
\end{aligned}
$$
 where $\delta_k^T\delta_k$ is the Kronecker delta matrix, defined as: 
$$
(\delta_k^T \delta_k)_{ij} =
\begin{cases}
1 & \text{if } i = j = k, \\
0 & \text{otherwise}.
\end{cases}
$$
 All vectors in $\boldsymbol{C}$ will be updated and utilized if and only if the expectation $\mathbb{E}_{z_e}\left[\delta_k^T\delta_k \right]$ converges to the identity matrix. Unlike variational autoencoders (VAEs) [Kingma2013AutoEncodingVB], which enforce a Gaussian distribution on the latent space via a KL-divergence penalty, VQ models optimize $z_e$ towards the selected codebook vectors $\mathbb{E}_{z_e} \left[\delta_k^T\delta_k\boldsymbol{C}\right]$. At the same time, the selected codebook vectors are optimized towards the distribution of $z_e$, resulting in the same selected subset of vectors moving closer to $z_e$, somewhat akin to a cocoon effect. However, this disjoint optimization of the codebook leads to part of the codebook, specifically $(\boldsymbol{I} - \mathbb{E}_{z_e}\left[\delta_k^T\delta_k \right])\boldsymbol{C}$, remaining un-updated and underutilized once the optimization process begins. This phenomenon occurs because the optimization focuses only on a subset of codebook vectors, leaving other vectors stagnant.

This analysis reveals the fundamental cause of representation collapse in VQ models: the disjoint optimization process that updates only a subset of codebook vectors. This insight forms the basis for our proposed solution, SimVQ, which aims to address this issue by optimizing the entire latent space spanned by the codebook, rather than individual code vectors.

# Addressing Collapse with Latent Linear Transformation

## Reparameterize Codes with Latent Basis

Let $\boldsymbol{W}=\{\boldsymbol{w}_1,\ldots ,\boldsymbol{w}_n\}$ be a basis of a linear space. Any vector $\boldsymbol{v}$ in the space can be uniquely expressed as a linear combination of the basis vectors with coefficients $c_1,\ldots,c_n \in \mathbb{R}$: 
$$
\boldsymbol{v} = c_1\boldsymbol{w}_1+\cdots+c_n\boldsymbol{w}_n = \boldsymbol{c}\boldsymbol{W}.
$$
 Given the equivalence between $\boldsymbol{v}$ and $\boldsymbol{c}\boldsymbol{W}$ in the linear space, we can reparameterize each vector in the codebook of VQ models with a new basis matrix $\boldsymbol{W}\in \mathbb{R}^{d\times d}$. Specifically, the codebook $\boldsymbol{C}=\{\boldsymbol{c}_1,\ldots,\boldsymbol{c}_K\}$ can be reparameterized as: 
$$
\{\boldsymbol{\hat{c}}_1\boldsymbol{W},\ldots,\boldsymbol{\hat{c}}_N\boldsymbol{W}\}=\boldsymbol{\hat{C}}\boldsymbol{W}\in \mathbb{R}^{K\times d}.
$$
 This reparameterization introduces two components: the basis matrix $\boldsymbol{W}$ and the coefficient matrix $\boldsymbol{\hat{C}}$. In the following, we will discuss the optimization of both the basis matrix $\boldsymbol{W}$ and the coefficient matrix $\boldsymbol{\hat{C}}$. For simplicity, we slightly abuse $\boldsymbol{C}$ and $\boldsymbol{\hat{C}}$ below.

## Asymmetric Optimization Dynamics

While it is commonly accepted that multiplying two linear matrices is equivalent to a single linear layer, we argue that the disjoint optimization problem of the codebook in VQ models can be addressed by linear transformation. In vanilla VQ models, only the codebook $\boldsymbol{C}$ is responsible for minimizing commitment loss, leading to the disjoint optimization problem where only the selected codes will be updated.

In contrast, when the codebook is reparameterized as $\boldsymbol{C}\boldsymbol{W}$, both the basis $\boldsymbol{W}$ and the coefficient matrix $\boldsymbol{C}$ contribute to minimizing the commitment loss. The gradients $\frac{\partial \mathcal{L}}{\partial \boldsymbol{W}}$ and $\frac{\partial \mathcal{L}}{\partial \boldsymbol{C}}$ can simultaneously reduce the loss. As a result, the optimization of the reparameterized codebook can be divided into three scenarios:

- Updating $\boldsymbol{C}$ with $\boldsymbol{W}$ frozen: Only the **selected** codes adapt to the latent distribution of $z_e$, as depicted on Fig. [1](#fig:intro){reference-type="ref" reference="fig:intro"}(a). The vanilla VQ is a special case with $\boldsymbol{W}=\boldsymbol{I}$.

- Updating $\boldsymbol{W}$ with $\boldsymbol{C}$ frozen: The **entire** codebook $\boldsymbol{C}\boldsymbol{W}$ adjusts to the latent distribution of $z_e$. The basis matrix $\boldsymbol{W}$ rotates and stretches the space as shown in Fig. [1](#fig:intro){reference-type="ref" reference="fig:intro"}(b).

- Updating both $\boldsymbol{C}$ and $\boldsymbol{W}$: The selected subset of codes moves towards $z_e$ while the space spanned by $\boldsymbol{W}$ undergoes simultaneous rotation and stretching.

To highlight the difference in optimization between $\boldsymbol{C}$ and $\boldsymbol{CW}$, we conduct a toy experiment in a two-dimensional setting and visualize the optimization process in Fig. [2](#fig:optim1){reference-type="ref" reference="fig:optim1"} and Fig. [3](#fig:optim2){reference-type="ref" reference="fig:optim2"}.

### Toy Examples

<figure id="fig:optim1" data-latex-placement="t">
<div class="minipage">
<embed src="material/dynamic3.pdf" />
</div>
<div class="minipage">
<embed src="material/dynamic2.pdf" />
</div>
<figcaption>(a): (left) The optimization trajectory of the objective <span class="math inline">\(\|\boldsymbol{x}-\boldsymbol{q}\|^2_2\)</span>, which is the same as vanilla VQ. Only a small fraction of points are updated while others remain inactive. (b): (right) The optimization trajectory of the objective <span class="math inline">\(\|\boldsymbol{x}-\boldsymbol{q}\boldsymbol{w}\|^2_2\)</span> with <span class="math inline">\(\boldsymbol{q}\)</span> frozen, which is the same as SimVQ. All the points are updated towards targets <span class="math inline">\(x\)</span>.</figcaption>
</figure>

<figure id="fig:optim2" data-latex-placement="t">
<div class="minipage">
<embed src="material/dynamic1.pdf" />
</div>
<div class="minipage">
<embed src="material/dynamic11.pdf" />
</div>
<figcaption>(a): (left) The optimization trajectory of the optimization objective: <span class="math inline">\(\|\boldsymbol{x}-\boldsymbol{q}\boldsymbol{w}\|^2_2\)</span> with both <span class="math inline">\(\boldsymbol{q}\)</span> and <span class="math inline">\(\boldsymbol{w}\)</span> unfrozen. (b): (right) The Frobenius norm of the projection matrix <span class="math inline">\(\boldsymbol{w}\)</span> and loss curves. The loss quickly converges to 0 with <span class="math inline">\(\boldsymbol{w}\)</span> almost unchanged.</figcaption>
</figure>

**Input:** Encoder $f_{\theta}$, Decoder $g_{\phi}$, Codebook $\boldsymbol{C}\in \mathbb{R}^{K\times d}$, Linear projector matrix $\boldsymbol{W}_{\psi}$, commitment weight $\beta$. **Output:** Model parameters $\theta, \phi, \psi$ and Codebook $\boldsymbol{C}$. Initialize Codebook with Gaussian distribution and **freeze** the parameter of Codebook $\boldsymbol{C}$; Draw $x\sim p_{data}(\boldsymbol{x})$; $z_e=f_{\theta}(x)$; [/\* Replace $q_j$ in vanilla VQ with proposed $q_j\boldsymbol{W}_{\psi}$.]{style="color: blue"} Nearest code search: $k = {\arg\min}_{j} \|z_e - \textcolor{blue}{q_j\boldsymbol{W}_{\psi}}\|^2_2$, where $q_j\in \boldsymbol{C}$; Straight Through Estimation: $z_q=\text{sg}(\textcolor{blue}{q_k\boldsymbol{W}_{\psi}} - z_e)+z_e$; $\hat{x}=g_{\phi}(z_q)$; Minimize $\mathcal{L}(\theta,\phi,\psi)$=$\text{MSE}(x,\hat{x})+\beta \|z_e-\text{sg}(\textcolor{blue}{q_k\boldsymbol{W}_{\psi}})\|^2_2+\|\text{sg}(z_e)-\textcolor{blue}{q_k\boldsymbol{W}_{\psi}}\|^2_2$;

We randomly sample two target points $\boldsymbol{x}$ from Gaussian distribution as follows: 
$$
\boldsymbol{x}_1 \sim \mathcal{N}(
    \left(
    \begin{matrix}
    2\\
    2
    \end{matrix}
    \right), 
    \left(
    \begin{matrix}
    1 & 0\\
    0 & 1
    \end{matrix}
    \right)
    ),\quad \boldsymbol{x}_2 \sim \mathcal{N}(
    \left(
    \begin{matrix}
    -2\\
    -2
    \end{matrix}
    \right), 
    \left(
    \begin{matrix}
    1 & 0\\
    0 & 1
    \end{matrix}
    \right)
    ).
$$
 Then we initialize $10$ learnable vectors $\boldsymbol{q}$ from a Gaussian distribution: 
$$
\{\boldsymbol{q}_i\}_{i=1}^{10} \sim \mathcal{N}(
    \left(
    \begin{matrix}
    0\\
    0
    \end{matrix}
    \right), 
    \left(
    \begin{matrix}
    1 & 0\\
    0 & 1
    \end{matrix}
    \right)
    ),
$$
 During training with gradient descent, we introduce perturbation noise $\mathcal{N}(0,0.01)$ to the targets. In Fig. [2](#fig:optim1){reference-type="ref" reference="fig:optim1"}(a), the optimization objective is similar to vanilla VQ: $\|\boldsymbol{x}-\boldsymbol{q}\|^2_2$. Only the nearest points $\boldsymbol{q}_4$ and $\boldsymbol{q}_{10}$ are updated. In contrast, in Fig. [2](#fig:optim1){reference-type="ref" reference="fig:optim1"}(b), the optimization objective $\|\boldsymbol{x}-\boldsymbol{q}\boldsymbol{w}\|^2_2$ is similar to SimVQ with the points reparameterized by a learnable latent basis $\boldsymbol{w}$ and $\boldsymbol{q}$ frozen, resulting in the entire codebook $\{\boldsymbol{q}\}_{i=1}^{10}$ being *jointly* updated.

**Remark 1**. *The simultaneous optimization of the latent basis $\boldsymbol{w}$ and the coefficient matrix $\boldsymbol{q}$ **may** lead to the collapse.*

We provide an example in Fig. [3](#fig:optim2){reference-type="ref" reference="fig:optim2"}(a) where the optimization objective is $\|\boldsymbol{x}-\boldsymbol{q}\boldsymbol{w}\|^2_2$ with $\boldsymbol{q}$ unfrozen this time. In the training process, only the nearest point $\boldsymbol{q}_1$ and point $\boldsymbol{q}_{10}$ move towards the target point, while other points remain almost unchanged. We also visualize the loss curve in Fig. [3](#fig:optim2){reference-type="ref" reference="fig:optim2"}(b). The optimization objective with both $\boldsymbol{q}$ and $\boldsymbol{w}$ unfrozen converges quickly, where the norm of basis $\boldsymbol{w}$ is much smaller than the objective with $\boldsymbol{q}$ frozen. This indicates that the disjoint optimization of the codebook persists: $\boldsymbol{q}$ can directly commit to the loss and dominate the optimization process, with $\boldsymbol{w}$ being ignored, leading to the collapse quickly.

## Joint Optimization of the Codebook

We propose SimVQ by simply using a learnable basis $\boldsymbol{W}\in \mathbb{R}^{d\times d}$ to reparameterize the codebook such that the codebook is transformed into $\boldsymbol{C}\boldsymbol{W}$. The pseudo-code for this approach is provided in Algorithm [\[alg:code\]](#alg:code){reference-type="ref" reference="alg:code"}. During training, we optimize only the latent basis matrix $\boldsymbol{W}$, while keeping the coefficient matrix $\boldsymbol{C}$ frozen. The commitment loss for SimVQ is defined as: 
$$
\mathcal{L}_{commit}(z_e,q_k)=\|z_e-\delta_k\boldsymbol{C}\boldsymbol{W}\|^2_2.
$$
 The vanilla VQ model is a special case of SimVQ, where the linear basis matrix $\boldsymbol{W}$ is fixed as the identity matrix $\boldsymbol{I}$. The update for $\boldsymbol{W}$ with learning rate $\eta$ is: 
$$
\begin{aligned}
    &\boldsymbol{W}^{(t+1)} = \boldsymbol{W}^{(t)} - \eta \frac{\partial \mathcal{L}_{commit}(z_e,\boldsymbol{q}_k)}{\partial \boldsymbol{W}^{(t)}}\\ &= (\boldsymbol{I}-\eta \mathbb{E}_{z_e} \left[ \boldsymbol{C}^T\delta_k^T\delta_k\boldsymbol{C}\right])\boldsymbol{W}^{(t)} + \eta \mathbb{E}_{z_e} \left[ \boldsymbol{C}^T\delta_k^{T}z_e\right].
\end{aligned}
$$
 The term $\mathbb{E} \left[\boldsymbol{C}^T \delta_k^T \delta_k \boldsymbol{C}\right]$ represents the expectation of the quadratic form, and simplifies to $\mathbb{E}[\boldsymbol{q}_k^T \boldsymbol{q}_k]$. Since the codes are randomly sampled from a Gaussian distribution, we have: 
$$
\mathbb{E}\left[\boldsymbol{q}_k^T\boldsymbol{q}_k\right]=\boldsymbol{I}, \text{where}~\boldsymbol{q}\sim \mathcal{N}(0,1),
$$
 which ensures that all elements of $\boldsymbol{W}$ are updated. As training progresses, the latent basis $\boldsymbol{W}$ converges to: 
$$
\lim_{t\rightarrow \infty}\boldsymbol{W}^{(t)} = \mathbb{E}_{z_e} \left[\boldsymbol{q}_k^T z_e\right]
$$
 Thus, in the limit: 
$$
\lim_{t\rightarrow \infty} \boldsymbol{q}_k \boldsymbol{W}^{(t)}=\mathbb{E}\left[\boldsymbol{q}_k\boldsymbol{q}_k^T\boldsymbol{e}\right]=\mathbb{E}\left[\boldsymbol{e}\right]
$$
 At convergence, the product $\boldsymbol{q}_k \boldsymbol{W}$ equals the nearest feature.

## Efficiency Analysis

SimVQ demonstrates greater efficiency than vanilla VQ due to its asymmetric training strategy, wherein the codebook $\boldsymbol{C}$ remains static and only the linear projection $\boldsymbol{W}$ is optimized. This approach results in a significant reduction in memory usage during the gradient backpropagation process. In vanilla VQ, the memory cost for codebook optimization is $O(Kd)$, where $K$ is the number of vectors in the codebook, and $d$ is the dimension of each vector. In our experiments, $K=65,536$ is much larger than $d=128$. As the vocabulary size increases, the memory required for backpropagation grows proportionally, significantly impacting resource consumption. In contrast, SimVQ's memory cost for backpropagation is only $O(d^2)$ because the codebook $\boldsymbol{C}$ is fixed, and only the linear layer $\boldsymbol{W}$ is updated. This results in a constant memory requirement in backpropagation, independent of the vocabulary size. The $d \times d$ scaling becomes particularly advantageous as $K$ increases in practical applications. This structural design minimizes the computational overhead and improves training efficiency, especially when dealing with large vocabularies.

# Experiments

To assess the efficacy and versatility of the proposed SimVQ, we conduct experiments across both image and audio modalities. Subsequently, we analyze the learned linear layer to investigate the latent basis. The experimental configurations are listed in Appendix [8.1](#appendix:config){reference-type="ref" reference="appendix:config"}.

## Vision Modality

### Baselines

Our baseline selection focuses on methods that enhance codebook utilization through architectural designs. We include VQGAN-FC [yu2022vectorquantized], FSQ [mentzer2024finite], LFQ [yu2024language] and VQGAN-LC-CLIP [Zhu2024ScalingTC] as our primary baselines, as they represent the current state-of-the-art in improving reconstruction performance through codebook architecture innovations. Traditional VQ variants such as RVQ [Lee2022AutoregressiveIG] and MoVQ [Zheng2022HighQualityPI] address fundamentally different technical challenges - they focus on training better discrete representations, rather than enhancing codebook utilization to improve reconstruction performance like our work. Another important research direction explores optimization-based solutions, where methods like stochastic quantization [pmlr-v162-takida22a], distribution penalty [VQWasserstein; @Xiao2023SCVAESC], and codebook reset [zheng2023online] tackle codebook utilization through sophisticated training strategies. Given our focus on architectural innovations in codebook design, we evaluate SimVQ against methods that share this technical foundation for a meaningful assessment of our contributions.

### Implementation Details

To rigorously evaluate the proposed SimVQ, we reproduce all the VQ models listed in Tab. [\[tab:image_fid\]](#tab:image_fid){reference-type="ref" reference="tab:image_fid"} using the same architecture of VQGAN [Esser_2021_CVPR] with the quantization layer different only. Among the baselines, for VQGAN-FC [yu2022vectorquantized], we follow the original setting to reduce the dimension of the latent space to $8$ followed by $l_2$ normalization to improve codebook utilization. For FSQ [mentzer2024finite], we adopt a codebook size of $[8,8,8,5,5,5,]$ as recommended, to approximately match the default codebook size. For VQGAN-LC [Zhu2024ScalingTC], we follow them and leverage an external pre-trained CLIP model to extract features of the training dataset in advance for a well-defined latent space. All models are trained on the ImageNet [5206848] dataset for 50 epochs with a batch size of 256. Input images are processed at a resolution of $128\times 128$ pixels and downsampled by a factor of $8$, yielding a feature map of $16\times 16 \times 128$, where $128$ is the dimension of the latent space. We set the default codebook size to a large number of $2^{16}=65536$ rather than the traditional number $8192$ to highlight the representation collapse problem. Performance is evaluated using rFID, LPIPS, PSNR, and SSIM metrics on the ImageNet validation set.

### Main Results

Tab. [\[tab:image_fid\]](#tab:image_fid){reference-type="ref" reference="tab:image_fid"} presents the reconstruction performance of various VQ models on image data. We make three key observations: 1) Traditional VQGAN models utilize only a very small subset of the codebook, with a utilization rate of just $1.4\%$. Although VQGAN-EMA is proposed to improve codebook utilization, especially when the codebook size scales up to $65k$, it still suffers from severe representation collapse. 2) Recently proposed methods, such as LFQ, FSQ, and VQGAN-FC, effectively improve codebook utilization to $100\%$. However, these methods require reducing the latent space to a very low dimension. For example, applying VQGAN-FC to the standard latent dimension of $128$ results in severe representation collapse and degraded reconstruction performance. Additionally, these models face limitations in model capacity due to the low-dimensional latent space. While they achieve full codebook utilization, their reconstruction quality on rFID score lags significantly behind SimVQ. 3) VQGAN-LC-CLIP leverages an external pre-trained CLIP model to provide a well-defined latent space. However, VQGAN-LC relies on CLIP features pre-trained on much larger datasets than ImageNet, which introduces generalization issues and a lower performance ceiling (degradation issue in Tab. [\[tab:ablation_codebook\]](#tab:ablation_codebook){reference-type="ref" reference="tab:ablation_codebook"}). In contrast, SimVQ can be applied to a wide range of data types and achieves superior performance (rFID $2.40$ vs. $2.24$) without the limitations imposed by a pre-trained feature extraction model.

### Ablation Study

#### On the Codebook Size

In Tab. [\[tab:ablation_codebook\]](#tab:ablation_codebook){reference-type="ref" reference="tab:ablation_codebook"}, we explore the impact of different codebook sizes, ranging from $1k$ to $262k$, which is typically the level of LLM's vocabulary size. SimVQ consistently improves performance as the codebook size increases. For instance, the rFID score decreases to $1.99$, and SSIM surpasses $80.0$. In contrast, while VQGAN-LC-CLIP can keep high codebook utilization as increasing codebook size, it encounters performance degradation, with the rFID score worsening from $2.62$ to $2.66$ when the codebook size is increased from $100,000$ to $200,000$.

#### On the Codebook Optimization Strategy

We investigate codebook initialization and the training of the linear layer in Tab. [\[tab:ablation_optim\]](#tab:ablation_optim){reference-type="ref" reference="tab:ablation_optim"}. Our findings are as follows: 1) The codebook is robust to different initialization strategies, yielding similar results with both Gaussian and uniform initialization. 2) When the codebook is updated during training, SimVQ continues to address the representation collapse issue, though with a slight degradation in performance.

## Audio Modality

### Baselines and Implementation Details

We use the LibriTTS dataset [zen2019libritts] for audio-based VQ model training. The baselines such as Encodec [efossez2023high], Vocos [siuzdak2024vocos], and SpeechTokenizer [zhang2024speechtokenizer] are based on residual vector quantization method. Our SimVQ model adopts the same architecture as WavTokenizer [ji2024wavtokenizer] with the only modification being the replacement of their EMA codebook with our one linear layer reparameterization method. We train SimVQ on LibriTTS-580h for 50 epochs with a batch size of 64. Note that WavTokenizer is trained with a 3-second window size for optimal performance, we train SimVQ using a 1-second window to accelerate training. For objective evaluation of the reconstructed audio, we follow Vocos [siuzdak2024vocos] and employ metrics such as UTMOS [Saeki2022UTMOSUS], PESQ [941023], STOI, and the F1 score for voiced/unvoiced classification (V/UV F1). UTMOS is particularly valuable as it produces scores highly correlated with human evaluations.

### Main Results

Tab. [\[tab:audio_utmos\]](#tab:audio_utmos){reference-type="ref" reference="tab:audio_utmos"} presents the reconstruction performance of various VQ models on audio data. Baseline models using residual vector quantization perform significantly worse than SimVQ, even when utilizing much larger bandwidths. Despite using the same architecture as WavTokenizer, our model, which replaces the quantization layer with SimVQ, achieves superior performance with a 1-second window size and maintains nearly $100\%$ codebook utilization when scaling up to a size of 262,144. The consistent performance of the SimVQ model across both image and audio data demonstrates that SimVQ is a general method for addressing the representation collapse problem in VQ models and can be effectively applied across multiple modalities.

## Analysis

In Fig. [4](#fig:rank_norm){reference-type="ref" reference="fig:rank_norm"}(a), we plot the rank of the latent basis matrix over training epochs. Notably, SimVQ demonstrates the ability to adaptively adjust the rank of the latent space. Specifically, when the codebook size increases from $65k$ to $262k$, the rank of the latent basis matrix decreases more rapidly and converges to a lower value. This observation suggests that a larger codebook can effectively alleviate the pressure on the latent space dimensionality, allowing the model to learn to represent data more efficiently. Additionally, despite the rank decreasing to a lower-rank space, SimVQ maintains $100\%$ codebook utilization, highlighting its superiority over VQGAN-FC, which struggles when increasing the latent dimension from 8 to 128. We also calculate the Frobenius norm of the latent basis matrix, as shown in Fig. [4](#fig:rank_norm){reference-type="ref" reference="fig:rank_norm"}. The norm of a codebook size of $262k$ is slightly larger than for $65k$, indicating that a larger codebook can span a broader area in the linear space. For a comprehensive evaluation, we also provide the reconstruction loss curve on the ImageNet validation dataset in Appendix [8.2](#appendix:loss){reference-type="ref" reference="appendix:loss"}. The results consistently show that SimVQ achieves improved performance, further validating the effectiveness of our approach.

<figure id="fig:rank_norm" data-latex-placement="t">
<div class="minipage">
<embed src="material/w_rank_65k_262k.pdf" />
</div>
<div class="minipage">
<embed src="material/w_norm_65k_262k.pdf" />
</div>
<figcaption>(a):(left) The rank of latent basis matrix <span class="math inline">\(\boldsymbol{W}\)</span> over training epochs. (b):(right) The Frobenius norm of latent basis matrix <span class="math inline">\(\boldsymbol{W}\)</span> over training epochs.</figcaption>
</figure>

<figure id="fig:visualization" data-latex-placement="t">
<embed src="material/combined_vq_visualization_part_codebook.pdf" />
<figcaption>Visualization of the divergence between the encoder features and codebook embeddings on a random subset of ImageNet validation dataset. The left figure is vanilla VQ model and the right one is SimVQ.</figcaption>
</figure>

## Qualitative Evaluation

We visualize the distribution of encoder features and codebook embeddings in Fig. [5](#fig:visualization){reference-type="ref" reference="fig:visualization"} and the frequency in Appendix [8.3](#appendix:freq){reference-type="ref" reference="appendix:freq"}. Compared to vanilla VQ models that most codebook vectors are not unused, SimVQ can update the whole codebook and distribute the features evenly in the whole space. We qualitatively compare the reconstruction quality of both images and audio in Appendix [8.4](#appendix:cases){reference-type="ref" reference="appendix:cases"}. SimVQ can presreve more details with an enlarged codebook size, such as "eyes" and "text", which are challenging for vanilla VQ models.

# Discussion

#### VQ Performance and Generative Models

Many generative models [Rombach_2022_CVPR; @yu2022scaling; @sun2024autoregressive; @team2024chameleon] utilize VQ models as a "tokenizer" to obtain discrete tokens. While it is intuitive that VQ reconstruction quality should impact generation performance, recent studies [zhu2024stabilize; @yu2024language] have revealed that the relationship is more nuanced: improved VQ reconstruction metrics do not necessarily translate to better generative outcomes. This complex relationship suggests that evaluating VQ models primarily through downstream generation tasks may not provide the most insightful assessment of their fundamental properties. Therefore, we focus on addressing the critical issue of representation collapse in VQ models, aiming to advance our understanding of their core representation learning mechanisms.

# Conclusion

In this paper, we explore the representation collapse problem in VQ models. We conduct a theoretical analysis of the optimization process in VQ models and propose a simple yet effective method, SimVQ, to address this issue. Our method addresses the representation collapse by jointly optimizing the latent space through a linear transformation with one linear layer. Experimental results demonstrate that SimVQ outperforms previous approaches on both image and audio datasets, highlighting its broad applicability across diverse machine learning tasks.

# Acknowledgement {#acknowledgement .unnumbered}

This research was supported by the National Natural Science Foundation of China (Grant No.62276245).

# Appendix

## Experimental Configurations {#appendix:config}

Tab. [1](#tab:config){reference-type="ref" reference="tab:config"} provides the experimental configurations for both image and audio modalities utilized in this study. For the image modality, the input size is specified as $128 \times 128 \times 3$. The batch size for images is set at 256. The model is trained for a total of 50 epochs. Each image is represented with a quantized sequence length of $16 \times 16$, dividing the input data into a grid of tokens. In terms of optimization, the AdamW optimizer is employed with a constant learning rate of $1e-4$, and no warmup epochs are implemented. The commitment coefficient for images is set to $1.0$. The adversarial coefficient for this modality is established at $0.1$, affecting the training dynamics in the context of adversarial methodologies. Regarding data augmentation, a random horizontal flip is applied to the image inputs, enhancing the robustness of the model.

The audio input size is defined as $24,000 \times 1$, reflecting a one-dimensional audio signal sampled at a rate of $24,000$ Hz (1 second). The batch size for audio data is set at $64$. The model undergoes a training duration of $50$ epochs. The optimization settings remain consistent, utilizing the AdamW optimizer and a constant learning rate of $1e-4$ with no warmup epochs. The commitment coefficient for audio is set to $1000.0$ and the adversarial coefficient is set at 1.0, which is the same as WavTokenizer.

  Config                      Image                         Audio
  --------------------------- ----------------------------- -------------------
  inputs                      pixels                        window size
  input size                  128 $\times$ 128 $\times$ 3   24,000 $\times$ 1
  batch size                  256                           64
  training epochs             50                            50
  quantized sequence length   16 $\times$ 16                75
  **optimization**                                          
  optimizer                   AdamW                         AdamW
  learning rate               1e-4                          1e-4
  learning rate schedule      constant                      constant
  warmup epochs               0                             0
  commitment coefficient      1.0                           1000.0
  adversarial coefficient     0.1                           1.0
  **data augmentations**                                    
  random horizontal flip      true                          false

  : Experimental configurations on image and audio. {#tab:config}

## Loss Curve {#appendix:loss}

<figure id="fig:loss" data-latex-placement="htb">
<embed src="material/loss.pdf" />
<figcaption>The loss curve over epochs of different models on the validation dataset.</figcaption>
</figure>

## Codebook Distribution {#appendix:freq}

<figure id="fig:freq" data-latex-placement="htb">
<img src="material/indices_frequency_comparison.png" />
<figcaption>The frequency of codebook on ImageNet validation set.</figcaption>
</figure>

## Qualitative Cases {#appendix:cases}

We provide image and audio cases of SimVQ with various codebook sizes below.

<figure data-latex-placement="h">
<p><span> </span></p>
<div class="minipage">
<img src="material/origin/2.png" />
</div>
<div class="minipage">
<img src="material/vq/2.png" />
</div>
<div class="minipage">
<img src="material/1k/2.png" />
</div>
<div class="minipage">
<img src="material/8k/2.png" />
</div>
<div class="minipage">
<img src="material/65k/2.png" />
</div>
<div class="minipage">
<img src="material/262k/2.png" />
</div>
<div class="minipage">
<img src="material/origin/40.png" />
</div>
<div class="minipage">
<img src="material/vq/40.png" />
</div>
<div class="minipage">
<img src="material/1k/40.png" />
</div>
<div class="minipage">
<img src="material/8k/40.png" />
</div>
<div class="minipage">
<img src="material/65k/40.png" />
</div>
<div class="minipage">
<img src="material/262k/40.png" />
</div>
<div class="minipage">
<img src="material/origin/66.png" />
</div>
<div class="minipage">
<img src="material/vq/66.png" />
</div>
<div class="minipage">
<img src="material/1k/66.png" />
</div>
<div class="minipage">
<img src="material/8k/66.png" />
</div>
<div class="minipage">
<img src="material/65k/66.png" />
</div>
<div class="minipage">
<img src="material/262k/66.png" />
</div>
<div class="minipage">
<img src="material/origin/118.png" />
</div>
<div class="minipage">
<img src="material/vq/118.png" />
</div>
<div class="minipage">
<img src="material/1k/118.png" />
</div>
<div class="minipage">
<img src="material/8k/118.png" />
</div>
<div class="minipage">
<img src="material/65k/118.png" />
</div>
<div class="minipage">
<img src="material/262k/118.png" />
</div>
<div class="minipage">
<img src="material/origin/224.png" />
</div>
<div class="minipage">
<img src="material/vq/224.png" />
</div>
<div class="minipage">
<img src="material/1k/224.png" />
</div>
<div class="minipage">
<img src="material/8k/224.png" />
</div>
<div class="minipage">
<img src="material/65k/224.png" />
</div>
<div class="minipage">
<img src="material/262k/224.png" />
</div>
<div class="minipage">
<img src="material/origin/281.png" />
</div>
<div class="minipage">
<img src="material/vq/281.png" />
</div>
<div class="minipage">
<img src="material/1k/281.png" />
</div>
<div class="minipage">
<img src="material/8k/281.png" />
</div>
<div class="minipage">
<img src="material/65k/281.png" />
</div>
<div class="minipage">
<img src="material/262k/281.png" />
</div>
<div class="minipage">
<img src="material/origin/328.png" />
</div>
<div class="minipage">
<img src="material/vq/328.png" />
</div>
<div class="minipage">
<img src="material/1k/328.png" />
</div>
<div class="minipage">
<img src="material/8k/328.png" />
</div>
<div class="minipage">
<img src="material/65k/328.png" />
</div>
<div class="minipage">
<img src="material/262k/328.png" />
</div>
<div class="minipage">
<img src="material/origin/374.png" />
</div>
<div class="minipage">
<img src="material/vq/374.png" />
</div>
<div class="minipage">
<img src="material/1k/374.png" />
</div>
<div class="minipage">
<img src="material/8k/374.png" />
</div>
<div class="minipage">
<img src="material/65k/374.png" />
</div>
<div class="minipage">
<img src="material/262k/374.png" />
</div>
<figcaption>Image reconstruction samples with different codebook sizes.</figcaption>
</figure>

<figure id="fig:spec" data-latex-placement="h">
<img src="material/spec.png" />
<figcaption>The spectrogram of audio reconstruction samples with different codebook sizes.</figcaption>
</figure>

<figure id="fig:waveform" data-latex-placement="h">
<img src="material/waveform.png" />
<figcaption>The waveform of audio reconstruction samples with different codebook sizes.</figcaption>
</figure>

[^1]: Corresponding author.
