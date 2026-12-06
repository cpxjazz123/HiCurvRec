
\<ccs2012\> \<concept\> \<concept_id\>10002951.10003317.10003347.10003350\</concept_id\> \<concept_desc\>Information systems Recommender systems\</concept_desc\> \<concept_significance\>500\</concept_significance\> \</concept\> \</ccs2012\>

# Introduction

![ Illustration of how SDQ forms residual cycles from low-energy to high-energy quantization, with RQ interpreted as a special case that operates only at the time point $t_0$. ](src/SDQ.pdf){#fig-SDQ width="47%"}

Generative recommendation [rajput2023tiger; @deng2025onerec] has emerged as a transformative paradigm in the recommendation community due to its natural compatibility with autoregressive and next-token prediction architectures [radford2019gpt], offering the promise of end-to-end modeling, improved scalability, and better explainability. A key component of generative recommendation is the construction of semantic IDs (SIDs) [hua2023index; @luo2025qarm], where items are compressed into discrete code sequences through vector quantization of their continuous semantic representations. Consequently, the extent to which SIDs faithfully preserve the intrinsic relationships among items is critical to downstream recommendation performance.

Residual Quantization (RQ) [lee2022rqvae] has become the *de facto* choice for item tokenization in generative recommendation, following the pioneering TIGER [rajput2023tiger] and OneRec [deng2025onerec; @zhou2025onerec] frameworks that adopt RQ-VAE [lee2022rqvae] and RQ-KMeans [luo2025qarm], respectively. RQ recursively encodes residual vectors to generate SIDs that preserve rich item information. However, RQ still suffers from critical limitations that may hinder further progress in this area. First, RQ is expected to produce SID sequences in a coarse-to-fine hierarchical manner. Nevertheless, existing RQ-based methods provide no explicit mechanism to guarantee or regulate such behavior. Second, RQ performs item-wise independent encoding, thereby ignoring the item--item relationships inherent in recommendation data. This design limits the ability of SIDs to capture underlying structural priors and results in inefficient and unstable codebook learning. Consequently, RQ-VAE and its variants are highly sensitive to codebook initialization and checkpoint cherry-picking. Follow-up studies typically introduce sophisticated training objectives to impose desirable properties on SIDs [wang2024letter; @zhu2024cost; @fu2026diger; @wan2026r3vae], such as auxiliary diversity losses for improved and more uniform alignment and contrastive losses for collaborative consistency. Nevertheless, these methods leave the key quantization mechanism unchanged and are often sensitive to carefully tuned hyperparameters.

Item--item graphs, particularly those capturing co-occurrence relationships induced by user interactions [wu2019session; @xu2024SEvo; @lin2025recommendation], provide a principled foundation for defining 'common' collaborative information. We therefore introduce Dirichlet energy [zhou2021dirichlet; @di2023energy] over item representations, where lower energy indicates that closely related items are represented more similarly in the corresponding vector space. This naturally gives rise to a coarse-to-fine hierarchical quantization criterion: **earlier codes should be encouraged to encode low-energy, common information, while later codes capture higher-energy, fine-grained distinctions**.

Structure Diffusion Quantization (SDQ) proposed in this paper further introduces graph diffusion [chamberlain2021grand; @choi2023gread] to model how Dirichlet energy is progressively diffused forward and recovered backward. This enables SDQ to perform quantization in the diffused space at a specific time step, ensuring that the diffused representations carry an appropriate level of common information. The quantized code vectors are then mapped back to the original space through backward recovery, allowing the already encoded information to be precisely subtracted. Notably, SDQ reduces to vanilla RQ in the absence of structural priors, thereby also maintaining compatibility with existing RQ variants.

Since the exact diffusion process is naturally formulated in an idealized continuous-time setting, we employ numerical discretization for practical implementation [chen2018neuralODE]. To minimize the mismatch between the forward and backward diffusion processes, we adopt the adaptive DOPRI5 solver [dormand1980rungekutta], which yields lower discretization errors than fixed-step alternatives. However, higher-order solvers introduce additional computational overhead due to repeated intermediate diffusion evaluations, and this cost grows rapidly with the size of the item--item graph. To this end, we employ training subgraph sampling, restricting each propagation step to a subset of nodes sampled directly from the user sequences in the current mini-batch. We develop SDQ-KMeans and SDQ-VAE by integrating SDQ into their respective codebook-learning paradigms. Like RQ-KMeans, SDQ-KMeans is a plug-and-play tokenization method that enables rapid deployment. SDQ-VAE is further trainable and therefore more flexible in incorporating additional SID constraints. We further show, both theoretically and empirically, that SDQ-VAE utilizes data more efficiently than RQ-VAE. This property may stabilize joint codebook optimization, as each code vector receives supervision from a larger number of training samples on average.

In summary, our contributions are as follows:

- We propose SDQ, a principled generalization of RQ that reinterprets residual quantization as a special case of forward--backward graph diffusion. Moreover, the SDQ framework provides theoretical tools for defining and analyzing hierarchical semantic IDs, a necessary step toward controllable item tokenization.

- We analyze the hierarchical and optimization properties of SDQ. Energy dissipation under graph diffusion and the derived gradients reveal improved data utilization and joint codebook optimization, thereby enhancing learning stability.

- We instantiate SDQ as SDQ-KMeans and SDQ-VAE, with numerical discretization and subgraph sampling for practical deployment. Extensive experiments verify its advantages in SID hierarchy, data utilization, optimization stability, and downstream recommendation performance.

# Preliminaries

**Generative Recommendation.** Unlike traditional dense-retrieval-based approaches, generative recommendation autoregressively predicts the next token conditioned on the user's interaction history, 
$$
\begin{aligned}
    \mathbb{P}\left(v| v_1, v_2, \ldots, v_L \right)
    =\prod_{k=1}^K \mathbb{P} \left(s_k^v| s_1^{v_1}, s_2^{v_1}, \ldots, s_K^{v_L}, s_1^{v}, s_2^v, \ldots, s_{k-1}^v \right),
\end{aligned}
$$
 where each item $v \in \mathcal{V}$ is first compressed into a semantic ID (SID) sequence $(s_1^v, s_2^v, \ldots, s_K^v)$ using vector quantization methods such as RQ-KMeans and RQ-VAE. Specifically, given an item representation $\boldsymbol{x}_v \in \mathbb{R}^d$, residual quantization starts from $\boldsymbol{r}_1=\boldsymbol{x}_v$ and recursively selects the nearest code vector from each codebook $\mathbf{C}_k \in \mathbb{R}^{M \times d}$: 
$$
\begin{aligned}
    \boldsymbol{r}_{k+1} = \boldsymbol{r}_k - \Pi(\boldsymbol{r}_k; \mathbf{C}_k), \quad
    \Pi(\boldsymbol{r}_k; \mathbf{C}_k) := \mathop{\mathrm{arg\,min}}_{\boldsymbol{c}_s \in \mathbf{C}_k} \| \boldsymbol{r}_k - \boldsymbol{c}_s \|.
\end{aligned}
$$
 Residual quantization is particularly appealing for generative recommendation because its potential hierarchical structure may facilitate coarse-to-fine next-token prediction. However, such naïve residual framework lacks a formal characterization of hierarchy, making it difficult to analyze or regulate hierarchical behavior in subsequent designs.

**Dirichlet energy.** Items in recommendation scenarios naturally exhibit non-Euclidean relational structures, such as co-occurrence relationships induced by user interactions. Formally, given an item set $\mathcal{V}$, these relationships can be represented by an adjacency matrix $\mathbf{A}= [w_{ij}] \in \mathbb{R}^{|\mathcal{V}| \times |\mathcal{V}|}$, where $w_{ij}$ measures the relational strength between items $i$ and $j$. For example, two items are expected to have high pairwise similarity if they are co-interacted with by the same user (see Appendix [7.2](#section-graph-construction){reference-type="ref" reference="section-graph-construction"} for construction details). In graph collaborative filtering, let $\mathbf{D}= \operatorname{diag}(d_1,\ldots,d_{|\mathcal{V}|})$ denote the diagonal degree matrix of $\mathbf{A}$. The adjacency matrix $\mathbf{A}$ is typically symmetrically normalized as $\tilde{\mathbf{A}}= \mathbf{D}^{-1/2} \mathbf{A}\mathbf{D}^{-1/2}$, and the corresponding graph Laplacian is defined as $\tilde{\mathbf{L}}= \mathbf{I}- \tilde{\mathbf{A}}$. For an item feature matrix $\mathbf{X}\in \mathbb{R}^{|\mathcal{V}| \times d}$, its Dirichlet energy over $\tilde{\mathbf{L}}$ is given as 
$$
\begin{aligned}
    \mathcal{E}(\mathbf{X})
    := \mathrm{Tr}\left(\mathbf{X}^\top \tilde{\mathbf{L}}\mathbf{X}\right)
    = \frac{1}{2} \sum_{i,j \in \mathcal{V}} w_{ij}
    \left\|
        \frac{\boldsymbol{x}_i}{\sqrt{d_i}}
        - \frac{\boldsymbol{x}_j}{\sqrt{d_j}}
    \right\|_2^2 .
\end{aligned}
$$
 The Dirichlet energy induced by $\tilde{\mathbf{L}}$ quantifies the local discrepancy between each item representation and those of its neighbors. A lower value of $\mathcal{E}(\mathbf{X})$ indicates that the feature matrix varies more smoothly over the graph. The normalized Dirichlet energy, $\mathcal{E}_{\mathrm{norm}}(\mathbf{X}) = \mathcal{E}(\mathbf{X})/\|\mathbf{X}\|_F^2$, is also widely used as a scale-invariant measure that eliminates the influence of the overall magnitude.

# Structure Diffusion Quantization

This section first formulates Structure Diffusion Quantization (SDQ) under continuous graph diffusion equations, establishing a theoretical basis for how node features are diffused (smoothed) forward and recovered (sharpened) backward in residual cycles. It then presents practical SDQ implementations based on classical discretization schemes, followed by a theoretical analysis of SDQ's hierarchical property and learning stability.

## SDQ: Continuous Perspective

![ Energy dynamics of $\Phi_{t_0 \rightarrow t_1}(\mathbf{X})$ as $t_1$ increases. Left: Dirichlet energy. Right: normalized Dirichlet energy. ](src/energy_flow.pdf){#fig-energy-flow width="47%"}

The naïve residual quantization adopted by RQ-KMeans and RQ-VAE performs greedy encoding independently for each item, and thus lacks a principled guarantee on the amount of Dirichlet energy captured at each stage. Given the adjacency matrix $\tilde{\mathbf{A}}$ that characterizes item relational structures, highly related items are expected to be encoded jointly at the early quantization stages.

Graph diffusion generalizes the heat diffusion equation to non-Euclidean structures. It describes a continuous smoothing process in which the Dirichlet energy is progressively dissipated over the graph until the system reaches an equilibrium state. Compared with layer-by-layer graph convolution [kipf2017gcn], the differential-equation perspective further provides a reversible continuous-time formulation for recovering earlier states from later ones; that is 
$$
\begin{aligned}
\textbf{Forward:} & \:
\mathbf{X}(t_1) = \Phi_{t_0 \rightarrow t_1}(\mathbf{X}(t_0)) 
:= \mathbf{X}(t_0) - \int_{t_0}^{t_1} \tilde{\mathbf{L}}\mathbf{X}(\tau) \, \mathrm{d}\tau, \\
\textbf{Backward:} & \:
\mathbf{X}(t_0) = \Phi_{t_1 \rightarrow t_0}(\mathbf{X}(t_1)) 
:= \mathbf{X}(t_1) + \int_{t_0}^{t_1} \tilde{\mathbf{L}}\mathbf{X}(\tau) \, \mathrm{d}\tau .
\end{aligned}
$$
 Here, $-\tilde{\mathbf{L}}$ serves as the infinitesimal generator of graph diffusion, smoothing local feature discrepancies over time. Consequently, the Dirichlet energy $\mathcal{E}(\mathbf{X}(t))$ monotonically decreases along the forward diffusion trajectory (as shown in Figure [2](#fig-energy-flow){reference-type="ref" reference="fig-energy-flow"}). Conversely, the reverse-time equation recovers earlier, less-smoothed states by reversing the diffusion dynamics, thereby sharpening the feature matrix and progressively restoring the Dirichlet energy.

While previous approaches essentially apply vector quantization at the original time $t_0=0$, SDQ performs quantization in a diffused space at time $t_1$ (as illustrated in Figure [1](#fig-SDQ){reference-type="ref" reference="fig-SDQ"}). Specifically, $t_1$ is set larger at earlier stages to impose stronger smoothing and is gradually reduced to $0$ at the final stage. At stage $k=1,2,\ldots,K$, SDQ first smooths the residual matrix $\mathbf{R}_k$ via $\Phi_{t_0 \rightarrow t_1}$, selects the nearest code vector for each item in the diffused space, and maps the selected code vectors back to the original space through $\Phi_{t_1 \rightarrow t_0}$. The resulting sharpened code vectors can then be subtracted from $\mathbf{R}_k$, producing the residuals for the next quantization stage: 
$$
\begin{aligned}
    \mathbf{R}_{k+1}
    =
    \mathbf{R}_k
    -
    \Phi_{t_1 \rightarrow t_0}
    \circ
    \Pi
    \circ
    \Phi_{t_0 \rightarrow t_1}
    \left(\mathbf{R}_k\right),
    \quad
    t_0 = 0,\: t_1 = K-k .
\end{aligned}
$$
 The stage-wise setting $t_1 = K-k$ here is an empirical choice motivated by graph convolution used in collaborative filtering. This choice preserves the simplicity and usability of SDQ in this study.

## SDQ: Discretization

![ Illustration of discretization errors and computation times across uniformly sampled $\mathbf{A}$ and $\mathbf{X}$. ](src/scheme.pdf){#fig-scheme width="47%"}

The forward smoothing and backward sharpening dynamics induced by $\Phi$ are formulated in an idealized continuous-time setting, where the evolution is governed by infinitesimal steps. The discretization schemes introduced below bridge this gap and yield practical implementations of SDQ:

- **Euler discretization.** The Euler scheme provides the simplest first-order approximation to the continuous diffusion dynamics. The forward transition from $t$ to $t+\Delta t$ is approximated by 
$$
\hat{\Phi}_{t \rightarrow t+\Delta t}(\mathbf{X}(t))
  = \mathbf{X}(t) - \Delta t \tilde{\mathbf{L}}\mathbf{X}(t)
  = (\mathbf{I}- \Delta t \tilde{\mathbf{L}})\mathbf{X}(t).
$$
 Analogously, the backward transition can be discretized by reversing the integration direction. Euler discretization is known for its computational efficiency, but it may introduce relatively large discretization errors, especially when the step size $\Delta t$ is not sufficiently small.

- **Fourth-order Runge--Kutta (RK4).** RK4 substantially reduces approximation errors to $\mathcal{O}(\Delta t^4)$ by using a weighted combination of four staged increments. Compared with Euler discretization, RK4 provides a higher-order approximation to the continuous trajectory while maintaining a moderate computational cost relative to adaptive methods.

- **Dormand--Prince 5(4) method (DOPRI5).** DOPRI5 is an adaptive Runge--Kutta method that adjusts the step size according to the estimated numerical error between embedded fourth- and fifth-order accurate solutions. It therefore yields a more accurate approximation due to adaptive step sizes, but incurs a non-negligible cost due to additional function evaluations.

We defer the specific forward and backward discretization formulas to Appendix [8](#app-discretization){reference-type="ref" reference="app-discretization"}. As illustrated in Figure [3](#fig-scheme){reference-type="ref" reference="fig-scheme"}, we adopt the DOPRI5 scheme to minimize the forward--backward mismatch. Although DOPRI5 incurs additional computational overhead due to its adaptive stepsize control, the overall cost remains manageable owing to the efficiency of SDQ and the modifications introduced below.

## Application: SDQ-KMeans & SDQ-VAE

![ Illustration of SDQ-KMeans (w/o ![image](src/EnDecoder.pdf){width="20pt"} modules) and SDQ-VAE. SDQ-KMeans serves as a nearly plug-and-play tokenizer, while SDQ-VAE introduces learnable components for greater flexibility and extensibility. ](src/SDQX.pdf){#fig-SDQX width="49%"}

**SDQ-KMeans** is implemented by combining the classical KMeans algorithm with SDQ. Here, the item feature matrix $\mathbf{X}= \mathbf{H}\in \mathbb{R}^{|\mathcal{V}| \times p}$ is directly obtained from a pretrained text encoder, *e.g.*, sentence-t5-xl, applied to item text descriptions. At each stage $k$, KMeans is independently performed on the smoothed residuals $\hat{\Phi}_{t_0 \rightarrow t_1}(\mathbf{R}_k)$ to generate the $k$-th codebook $\mathbf{C}_k$, after which nearest-neighbor search is performed. Since SDQ-KMeans invokes DOPRI5 only $2K$ times, the additional computational cost remains acceptable.

**SDQ-VAE** is a learnable encoder--SDQ--decoder architecture. As shown in Figure [4](#fig-SDQX){reference-type="ref" reference="fig-SDQX"}, the encoder--SDQ module serves as the tokenizer at the recommendation stage. In this case, the input matrix $\mathbf{H}$ is first transformed by an MLP $f(\cdot)$ to obtain the latent representations $\mathbf{X}= f(\mathbf{H})$ for quantization. Then, SDQ is applied to $\mathbf{X}$ to produce SIDs and the corresponding quantized latent representations for subsequent reconstruction: 
$$
\begin{aligned}
  \hat{\mathbf{H}} = g\left(\mathbf{X}+ \mathrm{sg}(\hat{\mathbf{X}}_K - \mathbf{X})\right), \quad
  \hat{\mathbf{X}}_k = \sum_{k'=1}^k 
  \hat{\Phi}_{t_1 \rightarrow t_0} \circ \Pi\circ \hat{\Phi}_{t_0 \rightarrow t_1} \left(\mathbf{R}_{k'}\right).
\end{aligned}
$$
 Here, $\mathrm{sg}(\cdot)$ denotes the stop-gradient operation, which redirects gradients to the encoder through the straight-through estimator. The training objective is defined as 
$$
\begin{aligned}
  \mathcal{L}_{\mathrm{SDQ}}=
  \|\hat{\mathbf{H}} - \mathbf{H}\|_F^2
  + \sum_{k=1}^K \|\hat{\mathbf{X}}_k - \mathrm{sg}(\mathbf{X}) \|_F^2
  + \beta \sum_{k=1}^K \|\mathbf{X}- \mathrm{sg}(\hat{\mathbf{X}}_k) \|_F^2.
\end{aligned}
$$
 Here, $\beta$ is the commitment weight, and $\beta=1$ works well empirically. Note that the quantization loss differs slightly from that of RQ-VAE. Instead of independently pulling residuals and selected code vectors together, SDQ-VAE enforces the closeness between $\mathbf{X}$ and each partial quantized estimate $\hat{\mathbf{X}}_k$. This design empirically improves training stability and convergence speed compared with vanilla RQ-VAE, and is further supported by the theoretical analysis below.

Directly applying DOPRI5 to SDQ-VAE during training is computationally prohibitive, as each function evaluation has a complexity of $\mathcal{O}(|\mathbf{A}|d)$, where $|\mathbf{A}|$ denotes the number of edges in the item graph and $d$ represents the feature dimension. For real-world recommendation systems with massive item sets, full-graph diffusion becomes infeasible due to the resulting graph scale. To address this challenge, we employ subgraph sampling during training. Since SDQ-VAE learns a tokenizer for downstream *sequential* recommendation, each iteration samples a mini-batch of users and performs SDQ on the induced subgraph constructed from their historical interactions. Notably, SDQ-VAE typically converges within approximately $1\%$ of the training iterations required by RQ-VAE. Therefore, despite the additional cost of DOPRI5, the practical computational overhead remains modest.

## Theoretical Analysis

**Energy dissipation under graph diffusion.** Under the graph diffusion dynamics $\dot{\mathbf{X}}(t)=-\tilde{\mathbf{L}}\mathbf{X}(t)$, the Dirichlet energy $\mathcal{E}(\mathbf{X}(t))$ is non-increasing over time. Since $\tilde{\mathbf{L}}$ is symmetric, we have 
$$
\begin{aligned}
\frac{\mathrm{d}}{\mathrm{d}t}\mathcal{E}(\mathbf{X}(t))
&=
\frac{\mathrm{d}}{\mathrm{d}t}
\operatorname{Tr}\left(\mathbf{X}^\top(t)\tilde{\mathbf{L}}\mathbf{X}(t)\right)
=
2\operatorname{Tr}\left(\mathbf{X}^\top(t)\tilde{\mathbf{L}}\dot{\mathbf{X}}(t)\right) \\
&=
-2\operatorname{Tr}\left(\mathbf{X}^\top(t)\tilde{\mathbf{L}}^2\mathbf{X}(t)\right)
= -2\|\tilde{\mathbf{L}}\mathbf{X}(t)\|_F^2
\le 0 .
\end{aligned}
$$
 Therefore, graph diffusion monotonically dissipates Dirichlet energy (as shown in Figure [2](#fig-energy-flow){reference-type="ref" reference="fig-energy-flow"}) while progressively smoothing the feature matrix over the item--item graph. By applying longer diffusion times at earlier quantization stages, SDQ is theoretically justified to exhibit coarse-to-fine hierarchical behavior.

**Connection to residual quantization.** When the normalized adjacency matrix $\tilde{\mathbf{A}}$ reduces to the identity matrix $\mathbf{I}$, no structural prior is incorporated and the corresponding graph Laplacian becomes $\tilde{\mathbf{L}}=\mathbf{I}-\tilde{\mathbf{A}}=\mathbf{0}$. Consequently, both $\Phi_{t_0 \rightarrow t_1}$ and $\Phi_{t_1 \rightarrow t_0}$ reduce to the identity mapping. In this case, SDQ yields 
$$
\begin{aligned}
    \mathbf{R}_{k+1} = \mathbf{R}_k - \Pi(\mathbf{R}_k),
\end{aligned}
$$
 which is exactly the matrix formulation of residual quantization. Therefore, RQ can be viewed as a special case of SDQ in the absence of structural priors.

**Data efficiency and stability.** Fix the nearest-neighbor assignments and solver steps. Let $\mathbf{P}_k\in\{0,1\}^{|\mathcal{V}|\times M}$ denote the one-hot assignment matrix and $\mathbf{B}_k$ the backward recovery matrix, so that the recovered code vectors are $\mathbf{B}_k\mathbf{P}_k\mathbf{C}_k$. The forms of $\mathbf{B}_k$ and the proofs are given in Appendices [8](#app-discretization){reference-type="ref" reference="app-discretization"} and [9](#app-codebook-proof){reference-type="ref" reference="app-codebook-proof"}, respectively.

**Proposition 1** (Codebook gradient of SDQ-VAE). *At a given training step, the gradient of $\mathcal{L}_{\mathrm{SDQ}}$ *w.r.t.* the $k$-th codebook is 
$$
\begin{aligned}
    \nabla_{\mathbf{C}_k}\mathcal{L}_{\mathrm{SDQ}}
    &=2\sum_{j=1}^{K}\left(K-\max\{k,j\}+1\right)
    \textcolor{highlightgreen}{\mathbf{P}_k^\top\mathbf{B}_k^\top\mathbf{B}_j\mathbf{P}_j}\mathbf{C}_j \\
    &\quad-2(K-k+1)\textcolor{highlightgreen}{\mathbf{P}_k^\top\mathbf{B}_k^\top}\mathbf{X}.
\end{aligned}
$$
*

+--------------:+:-----------------------------------+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-----------------------------------------------------------:+:-------------:+
|               |                                    | Beauty                                                                                                                                                                                                                                                | Toys                                                                                                                                                                                                                                                  | Sports                                                                                                                                                                                                                                                |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               |                                    | HR@5                                                        | HR@10                                                       | NDCG@5                                                      | NDCG@10                                                     | HR@5                                                        | HR@10                                                       | NDCG@5                                                      | NDCG@10                                                     | HR@5                                                        | HR@10                                                       | NDCG@5                                                      | NDCG@10                                                     |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
| *Conventional recommendation methods (stability: high overall)*                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | MF [rendle2009bpr]                | $2.70_{\scriptscriptstyle(0.04)}$                           | $4.47_{\scriptscriptstyle(0.04)}$                           | $1.70_{\scriptscriptstyle(0.02)}$                           | $2.27_{\scriptscriptstyle(0.03)}$                           | $2.60_{\scriptscriptstyle(0.07)}$                           | $4.26_{\scriptscriptstyle(0.09)}$                           | $1.72_{\scriptscriptstyle(0.03)}$                           | $2.25_{\scriptscriptstyle(0.03)}$                           | $1.77_{\scriptscriptstyle(0.02)}$                           | $2.98_{\scriptscriptstyle(0.07)}$                           | $1.13_{\scriptscriptstyle(0.02)}$                           | $1.52_{\scriptscriptstyle(0.03)}$                           |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | LightGCN [he2020lightgcn]         | $2.89_{\scriptscriptstyle(0.05)}$                           | $4.80_{\scriptscriptstyle(0.09)}$                           | $1.80_{\scriptscriptstyle(0.03)}$                           | $2.42_{\scriptscriptstyle(0.04)}$                           | $2.95_{\scriptscriptstyle(0.04)}$                           | $4.69_{\scriptscriptstyle(0.06)}$                           | $1.92_{\scriptscriptstyle(0.02)}$                           | $2.47_{\scriptscriptstyle(0.02)}$                           | $1.93_{\scriptscriptstyle(0.03)}$                           | $3.18_{\scriptscriptstyle(0.06)}$                           | $1.24_{\scriptscriptstyle(0.02)}$                           | $1.64_{\scriptscriptstyle(0.02)}$                           |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | Caser [tang2018personalized]      | $2.62_{\scriptscriptstyle(0.12)}$                           | $4.27_{\scriptscriptstyle(0.13)}$                           | $1.68_{\scriptscriptstyle(0.08)}$                           | $2.21_{\scriptscriptstyle(0.08)}$                           | $1.82_{\scriptscriptstyle(\textcolor{highlightred}{0.14})}$ | $2.86_{\scriptscriptstyle(\textcolor{highlightred}{0.16})}$ | $1.20_{\scriptscriptstyle(\textcolor{highlightred}{0.07})}$ | $1.54_{\scriptscriptstyle(\textcolor{highlightred}{0.08})}$ | $1.36_{\scriptscriptstyle(\textcolor{highlightred}{0.10})}$ | $2.25_{\scriptscriptstyle(0.10)}$                           | $0.85_{\scriptscriptstyle(\textcolor{highlightred}{0.08})}$ | $1.13_{\scriptscriptstyle(\textcolor{highlightred}{0.07})}$ |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | GRU4Rec [hidasi2016gru4rec]       | $2.43_{\scriptscriptstyle(0.11)}$                           | $4.05_{\scriptscriptstyle(0.15)}$                           | $1.54_{\scriptscriptstyle(0.06)}$                           | $2.06_{\scriptscriptstyle(0.08)}$                           | $2.67_{\scriptscriptstyle(0.11)}$                           | $4.09_{\scriptscriptstyle(0.13)}$                           | $1.81_{\scriptscriptstyle(0.08)}$                           | $2.27_{\scriptscriptstyle(0.08)}$                           | $1.19_{\scriptscriptstyle(\textcolor{highlightred}{0.07})}$ | $1.97_{\scriptscriptstyle(0.07)}$                           | $0.76_{\scriptscriptstyle(\textcolor{highlightred}{0.07})}$ | $1.02_{\scriptscriptstyle(\textcolor{highlightred}{0.07})}$ |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | SASRec [kang2018self]             | $4.26_{\scriptscriptstyle(0.17)}$                           | $6.63_{\scriptscriptstyle(0.21)}$                           | $2.75_{\scriptscriptstyle(0.12)}$                           | $3.51_{\scriptscriptstyle(0.13)}$                           | $5.08_{\scriptscriptstyle(0.11)}$                           | $7.48_{\scriptscriptstyle(0.18)}$                           | $3.45_{\scriptscriptstyle(0.08)}$                           | $4.22_{\scriptscriptstyle(0.09)}$                           | $2.25_{\scriptscriptstyle(0.05)}$                           | $3.57_{\scriptscriptstyle(0.07)}$                           | $1.47_{\scriptscriptstyle(0.03)}$                           | $1.89_{\scriptscriptstyle(0.02)}$                           |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | BERT4Rec [sun2019bert4rec]        | $4.89_{\scriptscriptstyle(0.10)}$                           | $7.17_{\scriptscriptstyle(0.16)}$                           | $3.31_{\scriptscriptstyle(0.08)}$                           | $4.05_{\scriptscriptstyle(0.09)}$                           | $4.65_{\scriptscriptstyle(0.13)}$                           | $6.73_{\scriptscriptstyle(0.25)}$                           | $3.24_{\scriptscriptstyle(0.10)}$                           | $3.91_{\scriptscriptstyle(0.13)}$                           | $2.50_{\scriptscriptstyle(0.09)}$                           | $3.94_{\scriptscriptstyle(0.09)}$                           | $1.65_{\scriptscriptstyle(0.06)}$                           | $2.11_{\scriptscriptstyle(0.07)}$                           |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
| *Constraint-guided generative recommendation methods (stability: moderate overall)*                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | ETEGRec [liu2025etegrec]          | $3.88_{\scriptscriptstyle(0.11)}$                           | $6.01_{\scriptscriptstyle(0.21)}$                           | $2.57_{\scriptscriptstyle(0.09)}$                           | $3.25_{\scriptscriptstyle(0.12)}$                           | $3.38_{\scriptscriptstyle(0.14)}$                           | $5.07_{\scriptscriptstyle(\textcolor{highlightred}{0.27})}$ | $2.29_{\scriptscriptstyle(0.11)}$                           | $2.84_{\scriptscriptstyle(\textcolor{highlightred}{0.14})}$ | $2.57_{\scriptscriptstyle(0.13)}$                           | $3.95_{\scriptscriptstyle(0.19)}$                           | $1.70_{\scriptscriptstyle(0.08)}$                           | $2.14_{\scriptscriptstyle(0.10)}$                           |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | LETTER [wang2024letter]           | $4.39_{\scriptscriptstyle(0.16)}$                           | $6.74_{\scriptscriptstyle(0.13)}$                           | $2.86_{\scriptscriptstyle(0.11)}$                           | $3.61_{\scriptscriptstyle(0.08)}$                           | $3.88_{\scriptscriptstyle(0.12)}$                           | $6.09_{\scriptscriptstyle(0.21)}$                           | $2.57_{\scriptscriptstyle(0.06)}$                           | $3.28_{\scriptscriptstyle(0.08)}$                           | $2.93_{\scriptscriptstyle(0.13)}$                           | $4.62_{\scriptscriptstyle(\textcolor{highlightred}{0.32})}$ | $1.88_{\scriptscriptstyle(0.09)}$                           | $2.43_{\scriptscriptstyle(\textcolor{highlightred}{0.15})}$ |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | DIGER [fu2026diger]               | $4.37_{\scriptscriptstyle(\textcolor{highlightred}{0.36})}$ | $6.64_{\scriptscriptstyle(\textcolor{highlightred}{0.62})}$ | $2.92_{\scriptscriptstyle(\textcolor{highlightred}{0.24})}$ | $3.65_{\scriptscriptstyle(\textcolor{highlightred}{0.32})}$ | $3.88_{\scriptscriptstyle(\textcolor{highlightred}{0.29})}$ | $5.87_{\scriptscriptstyle(\textcolor{highlightred}{0.47})}$ | $2.62_{\scriptscriptstyle(\textcolor{highlightred}{0.19})}$ | $3.26_{\scriptscriptstyle(\textcolor{highlightred}{0.24})}$ | $2.49_{\scriptscriptstyle(\textcolor{highlightred}{0.14})}$ | $3.78_{\scriptscriptstyle(0.16)}$                           | $1.65_{\scriptscriptstyle(\textcolor{highlightred}{0.11})}$ | $2.07_{\scriptscriptstyle(\textcolor{highlightred}{0.11})}$ |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | R3-VAE [wan2026r3vae]             | $4.72_{\scriptscriptstyle(\textcolor{highlightred}{0.24})}$ | $7.10_{\scriptscriptstyle(0.32)}$                           | $3.13_{\scriptscriptstyle(\textcolor{highlightred}{0.16})}$ | $3.89_{\scriptscriptstyle(0.19)}$                           | $4.47_{\scriptscriptstyle(0.17)}$                           | $6.61_{\scriptscriptstyle(0.22)}$                           | $3.06_{\scriptscriptstyle(0.13)}$                           | $3.74_{\scriptscriptstyle(0.13)}$                           | $2.76_{\scriptscriptstyle(0.12)}$                           | $4.30_{\scriptscriptstyle(0.16)}$                           | $1.80_{\scriptscriptstyle(0.08)}$                           | $2.29_{\scriptscriptstyle(0.09)}$                           |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
| *TIGER-framework quantization variants (stability: poor overall)*                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | PQ-KMeans [jegou2010product]      | $4.48_{\scriptscriptstyle(0.15)}$                           | $6.88_{\scriptscriptstyle(0.12)}$                           | $2.99_{\scriptscriptstyle(0.07)}$                           | $3.76_{\scriptscriptstyle(0.06)}$                           | $4.36_{\scriptscriptstyle(0.21)}$                           | $6.68_{\scriptscriptstyle(0.24)}$                           | $2.90_{\scriptscriptstyle(0.14)}$                           | $3.65_{\scriptscriptstyle(0.15)}$                           | $2.58_{\scriptscriptstyle(0.05)}$                           | $4.01_{\scriptscriptstyle(0.12)}$                           | $1.69_{\scriptscriptstyle(0.04)}$                           | $2.15_{\scriptscriptstyle(0.06)}$                           |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | RQ-KMeans [luo2025qarm]           | $4.48_{\scriptscriptstyle(\textcolor{highlightred}{0.27})}$ | $6.83_{\scriptscriptstyle(\textcolor{highlightred}{0.38})}$ | $2.98_{\scriptscriptstyle(\textcolor{highlightred}{0.21})}$ | $3.74_{\scriptscriptstyle(\textcolor{highlightred}{0.25})}$ | $3.94_{\scriptscriptstyle(\textcolor{highlightred}{0.36})}$ | $6.09_{\scriptscriptstyle(\textcolor{highlightred}{0.43})}$ | $2.65_{\scriptscriptstyle(\textcolor{highlightred}{0.27})}$ | $3.35_{\scriptscriptstyle(\textcolor{highlightred}{0.29})}$ | $1.82_{\scriptscriptstyle(\textcolor{highlightred}{0.13})}$ | $3.01_{\scriptscriptstyle(\textcolor{highlightred}{0.20})}$ | $1.17_{\scriptscriptstyle(\textcolor{highlightred}{0.08})}$ | $1.56_{\scriptscriptstyle(\textcolor{highlightred}{0.10})}$ |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | PQ-VAE [van2017neural]            | $4.51_{\scriptscriptstyle(0.18)}$                           | $6.84_{\scriptscriptstyle(0.17)}$                           | $3.02_{\scriptscriptstyle(0.14)}$                           | $3.77_{\scriptscriptstyle(0.14)}$                           | $4.23_{\scriptscriptstyle(0.12)}$                           | $6.39_{\scriptscriptstyle(0.21)}$                           | $2.85_{\scriptscriptstyle(0.11)}$                           | $3.54_{\scriptscriptstyle(0.12)}$                           | $1.76_{\scriptscriptstyle(\textcolor{highlightred}{0.13})}$ | $2.85_{\scriptscriptstyle(\textcolor{highlightred}{0.21})}$ | $1.13_{\scriptscriptstyle(\textcolor{highlightred}{0.09})}$ | $1.48_{\scriptscriptstyle(\textcolor{highlightred}{0.11})}$ |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | STE [rajput2023tiger]             | $4.42_{\scriptscriptstyle(0.07)}$                           | $6.68_{\scriptscriptstyle(0.21)}$                           | $2.98_{\scriptscriptstyle(0.05)}$                           | $3.71_{\scriptscriptstyle(0.09)}$                           | $4.05_{\scriptscriptstyle(\textcolor{highlightred}{0.26})}$ | $6.11_{\scriptscriptstyle(\textcolor{highlightred}{0.31})}$ | $2.74_{\scriptscriptstyle(\textcolor{highlightred}{0.21})}$ | $3.40_{\scriptscriptstyle(\textcolor{highlightred}{0.21})}$ | $2.26_{\scriptscriptstyle(\textcolor{highlightred}{0.34})}$ | $3.57_{\scriptscriptstyle(\textcolor{highlightred}{0.53})}$ | $1.47_{\scriptscriptstyle(\textcolor{highlightred}{0.24})}$ | $1.89_{\scriptscriptstyle(\textcolor{highlightred}{0.30})}$ |               |
|               +------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | Gumbel [jang2017gumbel]           | $2.21_{\scriptscriptstyle(\textcolor{highlightred}{0.40})}$ | $3.40_{\scriptscriptstyle(\textcolor{highlightred}{0.50})}$ | $1.46_{\scriptscriptstyle(\textcolor{highlightred}{0.30})}$ | $1.85_{\scriptscriptstyle(\textcolor{highlightred}{0.33})}$ | $0.62_{\scriptscriptstyle(\textcolor{highlightred}{0.13})}$ | $0.98_{\scriptscriptstyle(\textcolor{highlightred}{0.12})}$ | $0.41_{\scriptscriptstyle(\textcolor{highlightred}{0.10})}$ | $0.52_{\scriptscriptstyle(\textcolor{highlightred}{0.10})}$ | $0.78_{\scriptscriptstyle(\textcolor{highlightred}{0.54})}$ | $1.36_{\scriptscriptstyle(\textcolor{highlightred}{0.84})}$ | $0.52_{\scriptscriptstyle(\textcolor{highlightred}{0.33})}$ | $0.71_{\scriptscriptstyle(\textcolor{highlightred}{0.42})}$ |               |
|               +------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | Rotation [fifty2025restructuring] | $4.22_{\scriptscriptstyle(0.18)}$                           | $6.33_{\scriptscriptstyle(0.24)}$                           | $2.83_{\scriptscriptstyle(\textcolor{highlightred}{0.15})}$ | $3.51_{\scriptscriptstyle(0.17)}$                           | $3.78_{\scriptscriptstyle(0.17)}$                           | $5.75_{\scriptscriptstyle(0.21)}$                           | $2.58_{\scriptscriptstyle(0.12)}$                           | $3.22_{\scriptscriptstyle(0.13)}$                           | $2.41_{\scriptscriptstyle(0.07)}$                           | $3.79_{\scriptscriptstyle(0.05)}$                           | $1.57_{\scriptscriptstyle(0.06)}$                           | $2.01_{\scriptscriptstyle(0.06)}$                           |               |
|               +------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | SimVQ [zhu2025addressing]         | $4.45_{\scriptscriptstyle(0.07)}$                           | $6.79_{\scriptscriptstyle(0.08)}$                           | $2.98_{\scriptscriptstyle(0.07)}$                           | $3.73_{\scriptscriptstyle(0.07)}$                           | $4.15_{\scriptscriptstyle(0.13)}$                           | $6.26_{\scriptscriptstyle(0.06)}$                           | $2.83_{\scriptscriptstyle(0.08)}$                           | $3.50_{\scriptscriptstyle(0.04)}$                           | $2.37_{\scriptscriptstyle(\textcolor{highlightred}{0.49})}$ | $3.75_{\scriptscriptstyle(\textcolor{highlightred}{0.71})}$ | $1.54_{\scriptscriptstyle(\textcolor{highlightred}{0.36})}$ | $1.99_{\scriptscriptstyle(\textcolor{highlightred}{0.42})}$ |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | **SDQ-KMeans**                     | $5.01_{\scriptscriptstyle(0.08)}$                           | $7.61_{\scriptscriptstyle(0.13)}$                           | $3.39_{\scriptscriptstyle(0.07)}$                           | $4.22_{\scriptscriptstyle(0.08)}$                           | $4.47_{\scriptscriptstyle(0.20)}$                           | $6.83_{\scriptscriptstyle(0.24)}$                           | $3.05_{\scriptscriptstyle(\textcolor{highlightred}{0.16})}$ | $3.80_{\scriptscriptstyle(0.17)}$                           | $2.75_{\scriptscriptstyle(0.07)}$                           | $4.35_{\scriptscriptstyle(0.17)}$                           | $1.79_{\scriptscriptstyle(0.06)}$                           | $2.31_{\scriptscriptstyle(0.09)}$                           |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | +11.9%                             | +10.7%                                                      | +13.5%                                                      | +12.4%                                                      | +2.4%                                                       | +2.2%                                                       | +4.9%                                                       | +4.2%                                                       | +6.6%                                                       | +8.4%                                                       | +6.0%                                                       | +7.2%                                                       |                                                             |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | **SDQ-VAE**                        | $4.99_{\scriptscriptstyle(0.17)}$                           | $7.54_{\scriptscriptstyle(0.26)}$                           | $3.37_{\scriptscriptstyle(0.14)}$                           | $4.19_{\scriptscriptstyle(0.15)}$                           | $4.73_{\scriptscriptstyle(0.07)}$                           | $7.18_{\scriptscriptstyle(0.16)}$                           | $3.19_{\scriptscriptstyle(0.07)}$                           | $3.98_{\scriptscriptstyle(0.07)}$                           | $3.03_{\scriptscriptstyle(0.12)}$                           | $4.58_{\scriptscriptstyle(0.12)}$                           | $2.00_{\scriptscriptstyle(0.08)}$                           | $2.50_{\scriptscriptstyle(0.08)}$                           |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+
|               | +10.5%                             | +10.2%                                                      | +11.5%                                                      | +11.1%                                                      | +11.8%                                                      | +12.5%                                                      | +12.0%                                                      | +12.3%                                                      | +25.8%                                                      | +21.0%                                                      | +27.8%                                                      | +24.1%                                                      |                                                             |               |
+---------------+------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+-------------------------------------------------------------+---------------+

The first term in Eq. [\[eq-sdq-codebook-gradient\]](#eq-sdq-codebook-gradient){reference-type="eqref" reference="eq-sdq-codebook-gradient"} accounts for the intra- and inter-codebook dependencies during training. In particular, the matrix $\mathbf{P}_k^\top\mathbf{B}_k^\top\mathbf{B}_k\mathbf{P}_k$ characterizes the interactions among vectors within the same codebook. Because the backward recovery matrix $\mathbf{B}_k$ integrates multi-hop item--item structures, it is typically not highly sparse. This property facilitates joint codebook learning.

The second term in Eq. [\[eq-sdq-codebook-gradient\]](#eq-sdq-codebook-gradient){reference-type="eqref" reference="eq-sdq-codebook-gradient"} isolates the direct dependence on the item representations $\mathbf{X}$ and motivates the following definition.

**Definition 2** (Codebook data utilization ratio). For codebook $\mathbf{C}_k \in \mathbb{R}^{M \times d}$, its data utilization ratio is defined as 
$$
\begin{aligned}
    \operatorname{DUR}(\mathbf{C}_k)
    :=\frac{\left\|\mathbf{P}_k^\top\mathbf{B}_k^\top\right\|_0}{M |\mathcal{V}|},
    \qquad k=1,2,\ldots,K.
\end{aligned}
$$
 Since $\|\cdot\|_0$ counts nonzero entries, $\operatorname{DUR}(\mathbf{C}_k)$ is the fraction of code-item pairs with nonzero supervision coefficients.

**Corollary 3** (Codebook gradient of RQ). *When no structural prior is used, $\tilde{\mathbf{L}}=\mathbf{0}$ and $\mathbf{B}_j=\mathbf{I}$ at every stage $j$. Proposition [1](#prop-sdq-codebook-gradient){reference-type="ref" reference="prop-sdq-codebook-gradient"} then reduces to 
$$
\begin{aligned}
    \nabla_{\mathbf{C}_k}\mathcal{L}_{\mathrm{SDQ}}
    &=2\sum_{j=1}^{K}
    \left(K-\max\{k,j\}+1\right)
    \textcolor{highlightgreen}{\mathbf{P}_k^\top\mathbf{P}_j}\mathbf{C}_j
    -2(K-k+1)\textcolor{highlightgreen}{\mathbf{P}_k^\top}\mathbf{X},
\end{aligned}
$$
 where $\mathbf{P}_k^\top\mathbf{P}_k$ is diagonal and $\operatorname{DUR}(\mathbf{C}_k)=\frac{\|\mathbf{P}_k^\top\|_0}{M |\mathcal{V}|} \equiv \frac{1}{M}$.*

The two coefficient matrices highlight the fundamental distinction between SDQ and RQ. For codebook learning, the RQ coefficient matrix, $\mathbf{P}_k^\top\mathbf{P}_k$, is diagonal because the assignment columns have disjoint supports. In contrast, backward diffusion in SDQ generally causes these columns to overlap after multiplication by $\mathbf{B}_k$, making $\mathbf{P}_k^\top\mathbf{B}_k^\top\mathbf{B}_k\mathbf{P}_k$ non-diagonal. Consequently, each nonzero off-diagonal entry introduces coupling between the optimization of the corresponding code vectors. Regarding the data utilization ratio, RQ exploits only directly assigned code vector--item pairs, whereas the additional factor $\mathbf{B}_k^\top$ in SDQ enables structurally related items to contribute nonzero coefficients in [\[eq-data-utilization\]](#eq-data-utilization){reference-type="eqref" reference="eq-data-utilization"}. Accordingly, SDQ has a data utilization ratio no lower than that of RQ whenever backward recovery retains the directly assigned coefficients; it is strictly higher whenever structurally related items introduce additional nonzero coefficients in $\mathbf{P}_k^\top\mathbf{B}_k^\top$. Moreover, when this additional supervision is reasonably balanced across code vectors, it is expected to reduce the variance of sample-level gradient estimates. This offers one possible explanation for the improved training stability and convergence observed in SDQ-VAE.

# Experiments

We conduct extensive experiments to investigate the following research questions: **RQ1:** How does SDQ compare with existing quantization strategies in downstream generative recommendation? **RQ2:** Does SDQ effectively induce the desired coarse-to-fine SID hierarchy while improving data utilization? **RQ3:** How do diffusion discretization and quantization loss influence the performance of SDQ?

## Experimental Setup

**Datasets.** We evaluate on Beauty, Toys, and Sports, three widely adopted public datasets [kang2018self; @rajput2023tiger] from the Amazon Reviews. For each dataset, we apply a 5-core filtering strategy, retaining only users and items with at least five interactions. Following the leave-one-out evaluation protocol, we use each user's most recent interaction for testing and the second most recent interaction for validation. To construct semantic item representations, we encode the title, category, and brand fields using sentence-t5-xl [rajput2023tiger]. Detailed dataset statistics are provided in Table [1](#table-dataset){reference-type="ref" reference="table-dataset"}.

**Evaluation Metrics.** We evaluate recommendation performance using two widely adopted ranking metrics: HR@$N$ (Hit Rate) and NDCG@$N$ (Normalized Discounted Cumulative Gain). HR@$N$ measures whether the ground-truth item appears among the top-$N$ recommendations, whereas NDCG@$N$ additionally accounts for its ranking position by assigning larger gains to correctly predicted items ranked closer to the top. For generative recommenders, we employ constrained beam search with a beam size of 20 to generate candidate semantic IDs.

**Baselines.** We organize the baselines into three groups. The first comprises conventional recommenders: MF [rendle2009bpr], LightGCN [he2020lightgcn], Caser [tang2018personalized], GRU4Rec [hidasi2016gru4rec], SASRec [kang2018self], and BERT4Rec [sun2019bert4rec], covering matrix factorization, GNN, CNN, RNN, and Transformer architectures. The second consists of generative recommendation methods that improve semantic IDs through elaborate training objectives or auxiliary constraints: ETEGRec [liu2025etegrec], LETTER [wang2024letter], DIGER [fu2026diger], and R3-VAE [wan2026r3vae]. The third directly modifies the quantization strategy or its discrete optimization: PQ-KMeans [jegou2010product], RQ-KMeans [luo2025qarm], PQ-VAE [van2017neural], and RQ-VAE variants based on STE [rajput2023tiger], Gumbel [jang2017gumbel], Rotation [fifty2025restructuring], and SimVQ [zhu2025addressing].

**Implementation Details.** For each baseline, we independently tune the hyperparameters on each dataset to obtain optimal performance. Because SDQ is designed to improve training stability and robustness across datasets, we use a largely shared hyperparameter configuration for SDQ whenever possible; the complete settings are provided in Appendix [7](#app-implementation-details){reference-type="ref" reference="app-implementation-details"}. For both RQ-VAE and SDQ-VAE, we apply the commonly used Sinkhorn regularization [zheng2024adapting] at the final quantization stage. For downstream recommendation, all generative recommenders employ the same T5 architecture with six layers and four attention heads. We report the mean and standard deviation over five independent runs with random seeds ${0,1,2,3,4}$.

## Overall Recommendation Performance {#sec:overall-performance}

![ Hierarchy. SDQ exhibits a clear low-to-high energy hierarchy, whereas RQ does not. ](src/energy_layer.pdf){#fig-energy-stage width="47%"}

![Data utilization. SDQ achieves a substantially higher Data Utilization Ratio (DUR), accompanied by a denser $\mathbf{P}^{\top}\mathbf{B}^{\top}\mathbf{B}\mathbf{P}$ (![image](src/pbbp.pdf){width="25pt"}), whereas RQ exhibits low DUR. ](src/dur_beauty.pdf){#fig-dur width="47%"}

Table [\[table:overall\]](#table:overall){reference-type="ref" reference="table:overall"} compares SDQ with conventional recommenders, constraint-guided generative methods, and TIGER-framework quantization variants. We analyze the results from the complementary perspectives of stability and recommendation accuracy.

**Stability.** The results reveal a pronounced stability gap between conventional and generative recommendation methods. For conventional recommenders, run-to-run variation primarily arises from stochastic model optimization. Generative recommenders, however, must additionally learn semantic IDs before downstream training; randomness in codebook optimization and discrete code assignment therefore introduces a second source of variation. The third block isolates this quantization-level instability more directly. RQ-KMeans exceeds the relative-standard-deviation threshold in all 12 result cells. Rotation Trick and SimVQ partially alleviate the associated optimization difficulty by modifying or replacing the straight-through estimator used for discrete assignments, improving stability at the cost of recommendation accuracy in some settings. Constraint-guided methods provide a more indirect remedy by encouraging semantic IDs to satisfy predefined properties. Although such objectives may reduce fluctuations in the learned representations, they do not fundamentally alter the assignment and update mechanisms that give rise to quantization uncertainty. Their repeatedly highlighted deviations and additional hyperparameter requirements reflect this limitation. By contrast, SDQ directly redesigns the quantization mechanism. Its broader supervision over code vectors and coupled update scheme improve the quality of gradient estimation during codebook learning. Consequently, SDQ-VAE produces no highlighted deviations and achieves stability comparable to that of conventional baselines, in agreement with our theoretical analysis.

![ Convergence. Compared with SDQ-VAE, RQ-VAE requires more training epochs to converge and exhibits significantly higher optimization variance. The wall-clock training times are reported in Table [4](#table-times){reference-type="ref" reference="table-times"}. ](src/epochs.pdf){#fig-stability width="90%"}

**Accuracy.** Within the TIGER framework, SDQ-KMeans outperforms both PQ-KMeans and RQ-KMeans across all 12 dataset--metric combinations, yielding relative gains of $2.2\%$--$13.5\%$ over the strongest KMeans counterpart in each setting. SDQ-VAE likewise surpasses PQ-VAE and every RQ-VAE variant in all 12 settings, with larger relative gains of $10.2\%$--$27.8\%$ over the strongest VAE counterpart. These consistent improvements under both KMeans- and VAE-based implementations indicate that replacing independent residual quantization with graph diffusion is effective across different underlying quantizers. Despite not relying on elaborate constraint-based objectives, SDQ-VAE achieves higher mean performance than ETEGRec, LETTER, DIGER, R3-VAE, and the RQ-VAE variants in 11 of the 12 settings. The only exception is HR@10 on Sports, where LETTER performs marginally better. This result demonstrates the effectiveness of incorporating collaborative information directly into the quantization process through graph diffusion. It is worth noting that SASRec outperforms all generative methods on Toys, but the two represent fundamentally different recommendation paradigms and are not intended as the primary basis for judging the effectiveness of generative recommendation. For consistency with prior work, we employ a standard T5 architecture, whereas a more capable recommender may further improve recommendation accuracy and potentially surpass SASRec [wang2024letter].

## Empirical Analysis

**Hierarchy.** Figure [5](#fig-energy-stage){reference-type="ref" reference="fig-energy-stage"} shows that SDQ exhibits the intended coarse-to-fine hierarchical behavior: low-energy components associated with common interaction patterns are quantized first, followed by high-energy components that capture fine-grained distinctions. This ordering follows from the longer forward diffusion applied at earlier quantization stages, which progressively suppresses high-energy graph components before residual quantization. In contrast, RQ performs all residual assignments at the same time point $t_0$ and consequently provides no mechanism for organizing information according to (normalized) Dirichlet energy.

**Data utilization.** Figure [6](#fig-dur){reference-type="ref" reference="fig-dur"} shows that SDQ achieves a substantially higher codebook Data Utilization Ratio (DUR) than RQ. By Definition [2](#def-data-utilization){reference-type="ref" reference="def-data-utilization"}, the higher DUR means that a larger proportion of code--item pairs receive nonzero supervision through $\mathbf{P}_k^\top\mathbf{B}_k^\top$. The gradual increase of DUR in both Stage 1 and Stage 2 is consistent with the initially non-uniform code assignments: early in training, supervision is concentrated on a limited subset of code vectors and becomes more broadly distributed as optimization proceeds. In addition, the denser $\mathbf{P}^{\top}\mathbf{B}^{\top}\mathbf{B}\mathbf{P}$ reveals non-diagonal dependencies among code vectors, unlike the diagonal structure induced by RQ assignments. These dependencies enable joint learning within and across codebooks. Thus, backward diffusion broadens the effective supervision of individual code vectors while coupling their updates through structurally related items.

**Convergence.** Figure [7](#fig-stability){reference-type="ref" reference="fig-stability"} shows that SDQ-VAE converges within a substantially shorter training horizon, whereas RQ-VAE requires more epochs and exhibits considerably greater optimization variance. This observation highlights the optimization challenges inherent in RQ-based SID learning. It also supports the qualitative explanation presented in Section [4.2](#sec:overall-performance){reference-type="ref" reference="sec:overall-performance"}: broader supervision and coupled codebook updates may reduce the variance of sample-level gradient estimates, thereby stabilizing codebook optimization. Unfortunately, the gains in convergence efficiency are partially offset by the computationally more expensive forward--backward DOPRI5 discretization, which incurs additional overhead at each training iteration. Nevertheless, as reported in Table [4](#table-times){reference-type="ref" reference="table-times"}, SDQ-VAE still achieves competitive overall training efficiency and retains substantial potential for further acceleration.

## Ablation Study

**Discretization.** Table [\[table-discretization\]](#table-discretization){reference-type="ref" reference="table-discretization"} shows that DOPRI5 achieves the best HR@10 and NDCG@10 across all 12 settings. For SDQ-KMeans, performance consistently improves from Euler to RK4 and further to DOPRI5, while SDQ-VAE also benefits from the higher-order solver. These results demonstrate that reducing the numerical discrepancy between forward diffusion and backward recovery is important for SDQ. The adaptive error control of DOPRI5 therefore justifies its additional computational cost, as reported in Table [4](#table-times){reference-type="ref" reference="table-times"}.

**Backward recovery.** Since forward graph diffusion maps the original representations into a smoothed space, we introduce backward recovery to map the quantized representations back to the original vector space. Table [\[table-backward\]](#table-backward){reference-type="ref" reference="table-backward"} demonstrates the importance of this operation: removing backward recovery degrades the performance of SDQ-VAE.

**Quantization loss.** We further ablate in Table [\[table-loss-ablation\]](#table-loss-ablation){reference-type="ref" reference="table-loss-ablation"} the quantization objective while keeping the SDQ architecture unchanged. Keeping $\mathcal{L}_{\mathrm{RQ}}$ fixed (see Appendix [10.1](#app-loss-ablation){reference-type="ref" reference="app-loss-ablation"} for definition), replacing RQ-VAE with SDQ-VAE improves NDCG@10 by 9.2%, 14.0%, and 22.3% on Beauty, Toys, and Sports, respectively, demonstrating the benefit of diffusion-based quantization itself. Replacing $\mathcal{L}_{\mathrm{RQ}}$ with $\mathcal{L}_{\mathrm{SDQ}}$ then yields a further 3.4%, 2.7%, and 8.2% improvement in NDCG@10. These consistent improvements show that the SDQ objective provides a complementary advantage beyond diffusion.

![ Effect of inference subgraph sampling. ](src/sampling.pdf){#fig-sampling width="47%"}

**Inference subgraph sampling.** Figure [8](#fig-sampling){reference-type="ref" reference="fig-sampling"} examines whether subgraph sampling should also be applied at inference for consistency. Random subgraph sampling noticeably degrades recommendation performance, suggesting that arbitrary node subsets discard structural priors essential for graph diffusion. In contrast, Leiden community sampling [traag2019leiden] performs substantially better by preserving densely connected local structures and retaining more of the graph information used by SDQ. Since SID generation requires only a limited number of propagation steps, full-graph inference remains the most reliable default in our experiments. For large-scale settings where full-graph propagation is costly, Leiden sampling provides a practical alternative that reduces inference overhead while maintaining structural coherence.

# Related Work

**Generative recommendation** formulates item prediction as autoregressive generation [zhai2024hstu; @tan2024idgenrec], providing next-token prediction as a unified interface for retrieval and ranking. P5 [geng2022recommendation] casts recommendation into the natural-language space, whereas TIGER [rajput2023tiger] represents items with semantic IDs drawn from a dedicated discrete vocabulary. This reformulation has since driven generative recommendation toward unified, end-to-end architectures. The OneRec series [deng2025onerec; @zhou2025onerec] exemplifies this trend by integrating retrieval and ranking in industrial recommendation. Unlike natural language, however, where subword units are grounded in textual corpora [kudo2018subword], recommendation has no canonical way to tokenize items [hua2023index]. Tokenizer quality therefore becomes a key determinant of downstream performance, making vector quantization central to learning effective item tokenizers.

**Vector quantization** enables the compression of continuous representations containing mixed item semantics into discrete code vectors. VQ-VAE [van2017neural] and RQ-VAE [lee2022rqvae] facilitate discrete representation learning within encoder-decoder architectures by employing the straight-through estimator to circumvent the non-differentiability of nearest-neighbor assignments. However, codebook optimization remains challenging due to gradient approximation errors, sparse codebook updates [huh2023straightening], and sensitivity to initialization and hyperparameter choices [lancucki2020robust]. To address these issues, recent approaches improve gradient propagation via the rotation trick [fifty2025restructuring], couple code-vector updates through a shared transformation in SimVQ [zhu2025addressing], or eliminate codebook learning altogether with FSQ [mentzer2024finite]. Beyond stable codebook optimization, recommendation tokenization must also preserve collaborative relationships among items [liang2026resid]. Subsequent studies refine SIDs through semantic and collaborative regularization in LETTER [wang2024letter], differentiable tokenization in DIGER [fu2026diger], and semantic cohesion and preference discrimination regularization in R3-VAE [wan2026r3vae]. Overall, existing approaches continue to rely heavily on carefully designed training objectives to enforce desirable properties of SIDs, while overlooking how the quantization strategy itself affects hierarchical structure and learning stability.

**Structural information**, particularly that derived from interaction data [wu2019session], has been extensively studied in recommendation [GuoZTZL25]. In collaborative filtering [wang2019ngcf; @he2020lightgcn; @shen2021gfcf], graph-based propagation has proven particularly effective for smoothing user and item representations. Beyond discrete graph convolutions, graph diffusion [chamberlain2021grand; @choi2023gread] offers a continuous-time perspective on message propagation. GRAND [chamberlain2021grand] and GRAND++ [{thorpe2022grand++}] formulate GNNs as discretizations of underlying diffusion PDEs, thereby enabling continuous-depth propagation while alleviating the oversmoothing induced by repeated graph convolutions. This perspective has also been introduced into recommendation: LT-OCF [choi2021ltocf] learns the integration time for ODE-based collaborative filtering, whereas BSPM [choi2023blurring] directly processes the interaction matrix through continuous-time blurring and sharpening. However, these methods operate on continuous embeddings or prediction scores rather than on the quantization process itself. In contrast, SDQ incorporates forward--backward graph diffusion into residual quantization, enabling structural information to directly govern SID hierarchy formation and codebook learning.

# Conclusion

This work revisits residual quantization for generative recommendation from a graph-diffusion perspective. We propose Structure Diffusion Quantization (SDQ), a principled extension of RQ that applies a forward--backward diffusion cycle at each quantization stage. Using Dirichlet energy to characterize shared information, SDQ defines a coarse-to-fine SID hierarchy and incorporates structural priors into quantization. Our analysis shows that backward recovery expands codebook supervision and couples code-vector updates, improving optimization stability. SDQ-KMeans and SDQ-VAE consistently outperform RQ-based alternatives in hierarchy quality, data utilization, training stability, and recommendation performance.

We would like to thank Ant Group for supporting this work. This research was funded by CAAI-Ant Group Research Fund and, in part, by the National Natural Science Foundation of China (Grant No. 62572198).

# Implementation Details {#app-implementation-details}

## Experimental Details

We use the 5-core filtered Amazon Beauty, Toys, and Sports datasets and follow the leave-one-out protocol [kang2018self; @rajput2023tiger]: the last and penultimate interactions of each user are reserved for test and validation, respectively. For each item, we concatenate its title, categories, and brand fields and encode the resulting text with sentence-t5-xl [rajput2023tiger]. Dataset statistics are reported in Table [1](#table-dataset){reference-type="ref" reference="table-dataset"}.

Conventional recommenders are evaluated by ranking all items, and we report HR@5, HR@10, NDCG@5, and NDCG@10. Generative recommenders use constrained beam search with a beam size of 20. All results are averaged over five runs with seeds $\{0,1,2,3,4\}$. We tune each baseline independently on each dataset. For SDQ-VAE and RQ-VAE, Sinkhorn regularization [zheng2024adapting] is applied only at the final quantization stage. SDQ-VAE and SDQ-KMeans use DOPRI5 for graph diffusion, while all generative recommenders use the same six-layer, four-head T5 decoder. The remaining SDQ-VAE and T5 settings are listed in Tables [2](#tab:sdq-vae-settings){reference-type="ref" reference="tab:sdq-vae-settings"} and [3](#tab:t5-settings){reference-type="ref" reference="tab:t5-settings"}. Note that the provided implementation defines each epoch based on the number of users rather than items. Consequently, applying SDQ-VAE to a large-scale dataset with more users typically requires far fewer epochs.

For the VAE-based quantizers in the TIGER framework, including PQ-VAE and all RQ-VAE variants, the tokenizer employs $K=3$ codebooks, each containing $M=256$ codewords, together with an additional verification code to prevent SID collisions. RQ-VAE variants are trained for 10,000 epochs by default, and the learning rate (\[1e-4, 5e-4, 1e-3\]), weight decay (\[0, 1e-4, 1e-3, 1e-2\]), Sinkhorn epsilon (\[0.003, 0.03, 0.3\]), and commitment weight (\[0, 0.1, 0.25, 0.5, 1\]) are tuned separately for each dataset.

  Dataset     #Users   #Items   #Interactions   Avg. Len.
  --------- -------- -------- --------------- -----------
  Beauty      22,363   12,101         198,502        8.88
  Toys        19,412   11,924         167,597        8.63
  Sports      35,598   18,357         296,337        8.32

  : Dataset statistics. {#table-dataset}

  Hyperparameter                        Beauty                Toys                Sports
  ------------------------------ -------------------- -------------------- --------------------
  Codewords per codebook ($M$)           256                  256                  256
  Codebooks ($K$)                         3                    3                    3
  Codebook dimension ($d$)               128                  128                  128
  Encoder dimensions                  $512,128$            $512,128$            $512,128$
  Sinkhorn epsilon                     $0.003$              $0.003$              $0.003$
  Learning rate                   $5 \times 10^{-4}$   $5 \times 10^{-4}$   $1 \times 10^{-4}$
  Weight decay                           $0$                  $0$                  $0$
  Dropout rate                           $0$                  $0$                  $0$
  Batch size                             256                  256                  256
  Epochs                                 100                  100                  100

  : Hyperparameter settings for SDQ-VAE. {#tab:sdq-vae-settings}

  Hyperparameter                   Value
  ------------------------- --------------------
  Maximum sequence length            20
  Embedding dimension               128
  Attention dimension                64
  Intermediate dimension            256
  Transformer layers                 6
  Attention heads                    4
  Dropout                           0.1
  Optimizer                        AdamW
  Learning rate              $5 \times 10^{-4}$
  Weight decay                   $10^{-3}$
  Batch size                        512
  Epochs                            200

  : Shared hyperparameter settings for T5. {#tab:t5-settings}

## Graph Construction {#section-graph-construction}

As downstream generative recommendation is inherently a sequential recommendation task, collaborative information from user--item interactions is particularly important. This motivates previous studies to develop various training objectives for injecting collaborative signals during item tokenization. In contrast, we show that SDQ can serve as an implicit structure prior injector through graph diffusion. All experiments use the co-occurrence graph constructed by Algorithm [\[alg:cooccurrence-graph\]](#alg:cooccurrence-graph){reference-type="ref" reference="alg:cooccurrence-graph"}. We extract adjacent item pairs from the training sequences, retain both directed edges with unit weights [wu2019session; @xu2024SEvo], and add a self-loop to every item.

$\mathcal{E} \leftarrow \varnothing$ $\mathcal{E} \leftarrow \mathcal{E}\cup\{(i,i):i\in\mathcal{V}\}$

## Training Subgraph Construction

For SDQ-VAE training, diffusion is performed on the normalized induced subgraph of the items appearing in the current mini-batch rather than on the full graph. Algorithm [\[alg:training-subgraph\]](#alg:training-subgraph){reference-type="ref" reference="alg:training-subgraph"} describes this procedure. SDQ-KMeans and SID generation use the full item graph; in particular, all reported SDQ-VAE results use full-graph inference.

$\mathcal{V}_{\mathcal{B}} \leftarrow \bigcup_{s\in\mathcal{B}}\{i:i\in s\}$ $\mathcal{E}_{\mathcal{B}} \leftarrow \{(i,j)\in\mathcal{E}:i,j\in\mathcal{V}_{\mathcal{B}}\}$ $\mathbf{A}_{\mathcal{B}} \leftarrow \operatorname{Adjacency}(\mathcal{V}_{\mathcal{B}},\mathcal{E}_{\mathcal{B}})$ $\mathbf{D}_{\mathcal{B}} \leftarrow \operatorname{diag}(\mathbf{A}_{\mathcal{B}}\mathbf{1})$ $\tilde{\mathbf{A}}_{\mathcal{B}} \leftarrow \mathbf{D}_{\mathcal{B}}^{-1/2}\mathbf{A}_{\mathcal{B}}\mathbf{D}_{\mathcal{B}}^{-1/2}$

# Discrete Forward and Backward Diffusion {#app-discretization}

For the linear system $\dot{\mathbf{X}}(t)=-\tilde{\mathbf{L}}\mathbf{X}(t)$, forward discretization from $t_0$ to $t_1$ with step size $\Delta t$ is equivalent to evaluating a matrix polynomial at $-\Delta t \tilde{\mathbf{L}}$. In contrast, backward integration uses a step size of $-\Delta t$ and therefore evaluates the same polynomial at $\Delta t \tilde{\mathbf{L}}$. Specifically, the corresponding polynomials for the Euler, RK4, and DOPRI5 schemes are given by 
$$
\begin{aligned}
    p_{\mathrm{Euler}}(\mathbf{Z})
    &=\mathbf{I}+\mathbf{Z}, \\
    p_{\mathrm{RK4}}(\mathbf{Z})
    &=\mathbf{I}+\mathbf{Z}+\frac{\mathbf{Z}^2}{2}
      +\frac{\mathbf{Z}^3}{6}+\frac{\mathbf{Z}^4}{24}, \\
    p_{\mathrm{DOPRI5}}(\mathbf{Z})
    &=\mathbf{I}+\mathbf{Z}+\frac{\mathbf{Z}^2}{2} +\frac{\mathbf{Z}^3}{6} + \frac{\mathbf{Z}^4}{24}
      +\frac{\mathbf{Z}^5}{120}+\frac{\mathbf{Z}^6}{600}.
\end{aligned}
$$
 We then obtain the following discretization formulas:

- **Exact flow.** The continuous forward and backward solutions are 
$$
\begin{aligned}
        \Phi_{t_0\rightarrow t_1}(\mathbf{X})
        &=\exp(-(t_1-t_0)\tilde{\mathbf{L}})\mathbf{X}, \\
        \Phi_{t_1\rightarrow t_0}(\mathbf{X})
        &=\exp((t_1-t_0)\tilde{\mathbf{L}})\mathbf{X}
        =\mathbf{B}_{t_1\rightarrow t_0}^{\mathrm{Exact}}\mathbf{X}.
  \end{aligned}
$$

- **Euler discretization.** For $N$ uniform steps with $\Delta t=(t_1-t_0)/N$, 
$$
\begin{aligned}
        \hat{\Phi}_{t_0\rightarrow t_1}^{\mathrm{Euler}}(\mathbf{X})
        &=p_{\mathrm{Euler}}(-\Delta t\tilde{\mathbf{L}})^N\mathbf{X}
          =(\mathbf{I}-\Delta t\tilde{\mathbf{L}})^N\mathbf{X}, \\
        \hat{\Phi}_{t_1\rightarrow t_0}^{\mathrm{Euler}}(\mathbf{X})
        &=p_{\mathrm{Euler}}(\Delta t\tilde{\mathbf{L}})^N\mathbf{X}
          =(\mathbf{I}+\Delta t\tilde{\mathbf{L}})^N\mathbf{X}
          =\mathbf{B}_{t_1\rightarrow t_0}^{\mathrm{Euler}}\mathbf{X}.
  \end{aligned}
$$

- **RK4 discretization.** Under the same uniform partition, 
$$
\begin{aligned}
        \hat{\Phi}_{t_0\rightarrow t_1}^{\mathrm{RK4}}(\mathbf{X})
        &=p_{\mathrm{RK4}}(-\Delta t\tilde{\mathbf{L}})^N\mathbf{X}, \\
        \hat{\Phi}_{t_1\rightarrow t_0}^{\mathrm{RK4}}(\mathbf{X})
        &=p_{\mathrm{RK4}}(\Delta t\tilde{\mathbf{L}})^N\mathbf{X}
          =\mathbf{B}_{t_1\rightarrow t_0}^{\mathrm{RK4}}\mathbf{X}.
  \end{aligned}
$$

- **DOPRI5 discretization.** The adaptive forward and backward integrations may accept different step sequences. Let $\Delta t_s^{\mathrm{f}}$ and $\Delta t_s^{\mathrm{b}}$ denote their respective step sizes, each summing to $t_1-t_0$ over the corresponding accepted steps. We have, 
$$
\begin{aligned}
        \hat{\Phi}_{t_0\rightarrow t_1}^{\mathrm{DOPRI5}}(\mathbf{X})
        &=\prod_{s=1}^{N^{\mathrm{f}}}
          p_{\mathrm{DOPRI5}}(-\Delta t_s^{\mathrm{f}}\tilde{\mathbf{L}})\mathbf{X}, \\
        \hat{\Phi}_{t_1\rightarrow t_0}^{\mathrm{DOPRI5}}(\mathbf{X})
        &=\prod_{s=1}^{N^{\mathrm{b}}}
          p_{\mathrm{DOPRI5}}(\Delta t_s^{\mathrm{b}}\tilde{\mathbf{L}})\mathbf{X}
          =\mathbf{B}_{t_1\rightarrow t_0}^{\mathrm{DOPRI5}}\mathbf{X}.
  \end{aligned}
$$

For notational simplicity, we explicitly denote the backward matrix polynomial by $\mathbf{B}$ in the following.

# Proofs of Codebook Analysis {#app-codebook-proof}

*Proof of Proposition [1](#prop-sdq-codebook-gradient){reference-type="ref" reference="prop-sdq-codebook-gradient"}.* Under fixed assignments and solver steps, $\mathbf{P}_k$ and $\mathbf{B}_k$ are constant with respect to $\mathbf{C}_k$. The stop-gradient operations in the first and third terms of $\mathcal{L}_{\mathrm{SDQ}}$ block their codebook gradients. Using the existing identity $\mathbf{R}_{\ell+1}=\mathbf{X}-\hat{\mathbf{X}}_\ell$, the codebook-dependent term of the unified objective is therefore $\sum_{\ell=1}^K\|\mathbf{R}_{\ell+1}\|_F^2$.

For $\ell\geq k$, the contribution recovered from $\mathbf{C}_k$ is $\mathbf{B}_k\mathbf{P}_k\mathbf{C}_k$, and hence 
$$
\begin{aligned}
    \mathrm{d}\mathbf{R}_{\ell+1}
    =-\mathbf{B}_k\mathbf{P}_k\,\mathrm{d}\mathbf{C}_k.
\end{aligned}
$$
 For $\ell<k$, this differential is zero. It follows that 
$$
\begin{aligned}
    \mathrm{d}\mathcal{L}_{\mathrm{SDQ}}
    &=-2\sum_{\ell=k}^K
    \operatorname{Tr}\!\left[
        \left(\mathbf{P}_k^\top\mathbf{B}_k^\top\mathbf{R}_{\ell+1}\right)^\top
        \mathrm{d}\mathbf{C}_k
    \right],
\end{aligned}
$$
 and hence 
$$
\begin{aligned}
    \nabla_{\mathbf{C}_k}\mathcal{L}_{\mathrm{SDQ}}
    =-2\sum_{\ell=k}^K
    \mathbf{P}_k^\top\mathbf{B}_k^\top\mathbf{R}_{\ell+1}.
\end{aligned}
$$
 Moreover, 
$$
\begin{aligned}
    \mathbf{R}_{\ell+1}
    =\mathbf{X}-\sum_{j=1}^{\ell}\mathbf{B}_j\mathbf{P}_j\mathbf{C}_j.
\end{aligned}
$$
 Substituting this expression into [\[eq-sdq-codebook-gradient-residual\]](#eq-sdq-codebook-gradient-residual){reference-type="eqref" reference="eq-sdq-codebook-gradient-residual"} yields 
$$
\begin{aligned}
    \nabla_{\mathbf{C}_k}\mathcal{L}_{\mathrm{SDQ}}
    &=2\sum_{\ell=k}^K\sum_{j=1}^{\ell}
      \mathbf{P}_k^\top\mathbf{B}_k^\top\mathbf{B}_j\mathbf{P}_j\mathbf{C}_j 
    -2(K-k+1)\mathbf{P}_k^\top\mathbf{B}_k^\top\mathbf{X}.
\end{aligned}
$$
 For a fixed $j$, the corresponding codebook term appears for every $\ell\in\{\max\{k,j\},\ldots,K\}$, namely $K-\max\{k,j\}+1$ times. Collecting these terms proves [\[eq-sdq-codebook-gradient\]](#eq-sdq-codebook-gradient){reference-type="eqref" reference="eq-sdq-codebook-gradient"}. ◻

*Proof of Corollary [3](#cor-rq-codebook-gradient){reference-type="ref" reference="cor-rq-codebook-gradient"}.* When $\tilde{\mathbf{L}}=\mathbf{0}$, all backward operators in Appendix [8](#app-discretization){reference-type="ref" reference="app-discretization"} reduce to $\mathbf{I}$. Substituting $\mathbf{B}_j=\mathbf{I}$ for every $j$ into [\[eq-sdq-codebook-gradient\]](#eq-sdq-codebook-gradient){reference-type="eqref" reference="eq-sdq-codebook-gradient"} gives 
$$
\begin{aligned}
    \nabla_{\mathbf{C}_k}\mathcal{L}_{\mathrm{SDQ}}
    &=2\sum_{j=1}^{K}
    \left(K-\max\{k,j\}+1\right)
    \textcolor{highlightgreen}{\mathbf{P}_k^\top\mathbf{P}_j}\mathbf{C}_j
    -2(K-k+1)\textcolor{highlightgreen}{\mathbf{P}_k^\top}\mathbf{X}.
\end{aligned}
$$
 Since each row of the one-hot matrix $\mathbf{P}_k$ contains exactly one nonzero entry, its columns have disjoint supports, $\mathbf{P}_k^\top\mathbf{P}_k$ is diagonal, and $\|\mathbf{P}_k^\top\|_0=|\mathcal{V}|$. Setting $\mathbf{B}_k=\mathbf{I}$ in Definition [2](#def-data-utilization){reference-type="ref" reference="def-data-utilization"} therefore gives $\operatorname{DUR}(\mathbf{C}_k)=1/M$. ◻

# Additional Empirical Analysis {#app-additional-empirical-analysis}

## Effect of the Quantization Loss {#app-loss-ablation}

We investigate the effect of the quantization objective. When training SDQ-VAE with the conventional RQ-VAE objective [van2017neural; @ju2025grid], we replace $\mathcal{L}_{\mathrm{SDQ}}$ with the stage-wise loss 
$$
\begin{aligned}
    \mathcal{L}_{\mathrm{RQ}}
    ={}& \|\hat{\mathbf{H}}-\mathbf{H}\|_F^2 \\
    &+\sum_{k=1}^{K}\left[
    \left\|\mathbf{P}_k\mathbf{C}_k-
    \mathrm{sg}\!\left(\hat{\Phi}_{t_0\rightarrow t_1}(\mathbf{R}_k)\right)\right\|_F^2\right. \\
    &\hspace{42pt}\left.{}+\beta\left\|
    \hat{\Phi}_{t_0\rightarrow t_1}(\mathbf{R}_k)-
    \mathrm{sg}(\mathbf{P}_k\mathbf{C}_k)\right\|_F^2
    \right].
\end{aligned}
$$
 The RQ objective matches the $k$-th codebook only to its own forward-diffused residual. Consequently, under fixed assignments and solver steps, its effective codebook supervision operator is $\mathbf{P}_k^\top$, and the corresponding coefficient $\mathbf{P}_k^\top\mathbf{P}_k$ is diagonal because $\mathbf{P}_k$ is one-hot. Each code vector therefore receives direct supervision only from its assigned items, yielding the direct-assignment DUR of $1/M$ and no joint learning. In contrast, $\mathcal{L}_{\mathrm{SDQ}}$ supervises every partial recovered estimate $\hat{\mathbf{X}}_k$ against the original representation $\mathbf{X}$. Its codebook gradient consequently contains $\mathbf{P}_k^\top\mathbf{B}_k^\top$ and the non-diagonal coefficient matrix $\mathbf{P}^\top\mathbf{B}^\top\mathbf{B}\mathbf{P}$ (Proposition [1](#prop-sdq-codebook-gradient){reference-type="ref" reference="prop-sdq-codebook-gradient"}). Backward recovery therefore propagates the supervision of structurally related items to earlier code vectors, increasing their effective data utilization while jointly optimizing the codebooks.

## Wall-Clock Efficiency

+---+--------------------------+--------+--------+--------+
|   |                          | Beauty | Toys   | Sports |
+:==+:=========================+=======:+=======:+=======:+
|   | PQ-KMeans                | 3.1    | 2.9    | 3.5    |
+---+--------------------------+--------+--------+--------+
|   | RQ-KMeans                | 5.8    | 5.4    | 8.5    |
+---+--------------------------+--------+--------+--------+
|   | SDQ-KMeans               | 9.2    | 9.2    | 12.9   |
+---+--------------------------+--------+--------+--------+
|   | PQ-VAE                   | 2017.9 | 2012.3 | 3042.0 |
+---+--------------------------+--------+--------+--------+
|   | STE                      | 1960.6 | 1952.6 | 2952.5 |
|   +--------------------------+--------+--------+--------+
|   | Gumbel                   | 2020.4 | 2020.5 | 3050.1 |
|   +--------------------------+--------+--------+--------+
|   | Rotation                 | 2054.7 | 2042.6 | 3028.2 |
|   +--------------------------+--------+--------+--------+
|   | SimVQ                    | 1985.0 | 1954.0 | 2963.6 |
+---+--------------------------+--------+--------+--------+
|   | SDQ-VAE                  | 1333.3 | 1110.5 | 2172.9 |
+---+--------------------------+--------+--------+--------+
|   | Generative Training (T5) | 4432.7 | 3670.9 | 6629.6 |
+---+--------------------------+--------+--------+--------+

:  Wall-clock training time (s) for quantization and downstream generative-model training {#table-times}

Table [4](#table-times){reference-type="ref" reference="table-times"} shows that SDQ-KMeans incurs a small additional cost over RQ-KMeans because of numerical diffusion, while remaining inexpensive in absolute time. For VAE quantization, SDQ-VAE is consistently faster than all RQ-VAE variants, as its markedly shorter convergence horizon outweighs part of the per-iteration discretization cost. Nevertheless, this improvement is not proportional to the reduction in training epochs, and downstream T5 training remains the dominant cost under the fixed 200-epoch budget.

## MicroLens

We further evaluate SDQ on MicroLens datasets of increasing scale in Table [\[table-microlens\]](#table-microlens){reference-type="ref" reference="table-microlens"}. All experiments use the same basic settings as those on Beauty, except that the batch size and number of epochs are adjusted for faster convergence.

# Limitations

SDQ can be further improved in several aspects. First, its current diffusion schedule follows a manually specified stage-wise rule. Although this design is simple and robust across our experiments, it may be suboptimal for datasets with substantially different graph densities, spectral properties, or desired levels of hierarchy granularity. Learning data-adaptive or stage-adaptive diffusion times could enable more flexible hierarchy formation [choi2021ltocf].

Second, SDQ relies on accurate forward--backward numerical integration. Higher-order or adaptive solvers can reduce discretization errors but incur additional propagation costs, particularly when combined with mini-batch graph convolution. Although SDQ remains highly efficient during training, its practical scalability could be further enhanced by developing more suitable solvers that better balance numerical accuracy and computational efficiency.
