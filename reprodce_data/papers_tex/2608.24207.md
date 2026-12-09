# Introduction

Semantic identifiers (SIDs) replace atomic entity identifiers with short token sequences for generative retrieval [tay2022dsi; @wang2022nci; @sun2023genret] and recommendation [rajput2023tiger; @singh2023semanticids]. Hierarchical SIDs organize these tokens from coarse to fine: related entities can share early tokens, while later tokens distinguish entities that remain under the same prefix. Constructing such an identifier involves two coupled decisions at each level: which token represents the entity at the current position, and what representation is passed forward to construct the next token.

Residual quantization provides a common framework for making these decisions. At each level, it selects a codeword for the current token, subtracts that codeword from the current representation, and passes the resulting residual to the next level. Two major tokenizer paradigms use this recursion. VAE-based methods [lee2022rqvae; @rajput2023tiger; @wan2026r3vae] learn hierarchical SIDs through a residual-quantization autoencoder. Post-hoc methods (e.g., RQ-KMeans and RQ-GMM) [luo2024qarm; @deng2025onerec; @tong2026rqgmm] instead fit hierarchical codebooks directly over existing embeddings. In both paradigms, the residual becomes the representation processed at the next level. We refer to the component that remains along the selected-codeword direction after subtraction as residual carryover.

<figure id="fig:residual-orthogonality" data-latex-placement="t">
<embed src="figure1_final.pdf" />
<figcaption>Full-centroid subtraction and projection residuals. Full-centroid subtraction may leave positive or negative residual carryover along the selected-centroid direction, whereas projection removes this component and yields a residual orthogonal to that centroid.</figcaption>
</figure>

Since each later token uses the preceding residual, residual construction determines what information passes across levels. We therefore view residual quantization as **progressive commonality removal**: the selected codeword represents a component shared within the current group, while the residual should retain the differences that remain for later tokens. This view reveals three challenges. **First**, commonality can exist before any cluster-level token is formed. A component shared across the embedding collection may dominate the initial representations. Because it is broadly shared, this component contributes little to distinguishing entities, yet the first codebook may spend part of its capacity modeling this global background rather than coarse differences among entities. **Second**, hard assignment limits how accurately a codeword can summarize its group. Each representation updates only its selected codeword, even when it is also similar to nearby candidates, discarding graded similarity around assignment boundaries. **Third**, full-codeword subtraction does not generally remove the selected-codeword component accurately from every representation. As Figure [1](#fig:residual-orthogonality){reference-type="ref" reference="fig:residual-orthogonality"} illustrates, representations assigned to the same codeword may contain different amounts of this component, although the same codeword is subtracted from all of them. This mismatch can leave a positive or negative component along the selected direction, causing the next codebook to revisit variation already represented by the current token. Our preliminary study finds this component measurable in industrial RQ-KMeans residuals and shows that retaining more of it monotonically reduces next-level SID-prefix utilization (Section [3](#sec:preliminaries){reference-type="ref" reference="sec:preliminaries"}).

VAE-based tokenizers can reshape their latent representations and codebooks through reconstruction and auxiliary SID objectives [wang2024letter; @zhu2024cost; @wan2026r3vae]. Their residuals, however, are constrained by additive reconstruction: everything left after subtracting the current codeword is passed to later codewords, even a component along the same direction. Discarding that component independently would alter the codeword sum used for reconstruction. Post-hoc tokenizers instead operate on existing embeddings without requiring the codewords to reconstruct the input, allowing the residual to preserve only the differences needed by later SID levels. We develop our solution in this post-hoc setting using RQ-KMeans.

To address these challenges, we propose **PRQ-KMeans**, a post-hoc hierarchical SID tokenizer built around projection residuals. To keep the corpus-wide component from consuming first-level capacity, PRQ-KMeans removes each input representation's projection onto the global mean before fitting the first codebook. To better estimate the component shared within each cluster, Top-$k$ soft refinement lets every representation contribute to several nearby centroids in proportion to their cosine similarities, rather than updating only its most similar centroid. To prevent the selected-centroid component from being passed to the next level, PRQ-KMeans removes each representation's own projection onto its selected centroid after hard assignment, rather than subtracting the full centroid vector. The resulting residual is orthogonal to that centroid and is passed forward to fit the next codebook. Together, these operations implement progressive commonality removal from global to local.

Our main contributions are threefold. (1) We introduce the view of hierarchical SID construction as progressive commonality removal and identify three challenges in determining what is passed between successive token levels. (2) We propose PRQ-KMeans, which combines global component removal and Top-$k$ soft centroid refinement with a projection residual that removes this component separately for each representation. (3) We demonstrate the effectiveness of PRQ-KMeans through extensive evaluation on industrial search and four public recommendation benchmarks.

# Related Work

## Semantic IDs in Generative Retrieval and Recommendation

Semantic IDs represent entities as short sequences of discrete tokens. For generative retrieval, DSI [tay2022dsi] establishes the paradigm of directly generating document identifiers, and NCI [wang2022nci] extends this paradigm with hierarchical semantic identifiers. GenRet [sun2023genret], GLEN [lee2023glen], and MERGE [zhang2025merge] incorporate semantic, lexical, or relevance signals into identifier construction. OneSearch [chen2025onesearch] applies hierarchical SIDs to large-scale generative e-commerce search. For generative recommendation and ranking, TIGER [rajput2023tiger], Semantic IDs for Ranking [singh2023semanticids], and OneRec [deng2025onerec] use hierarchical SIDs to organize the output space. LETTER [wang2024letter], CoST [zhu2024cost], ETEGRec [liu2025etegrec], DIGER [fu2026diger], and UniSID [jiang2026unisid] further incorporate collaborative, contrastive, differentiable, or end-to-end supervision into SID learning. For embedding-derived SIDs, the tokenizer determines how continuous entity representations are mapped to discrete token sequences.

## Quantization Methods for Hierarchical SIDs

Residual quantization constructs a hierarchical SID by successively quantizing the residual passed from one level to the next. RQ-VAE [lee2022rqvae; @rajput2023tiger] and R3-VAE [wan2026r3vae] use autoencoders and recursive residual quantization to learn hierarchical SIDs. Post-hoc methods fit the hierarchy over existing embeddings: QARM [luo2024qarm] and OneRec [deng2025onerec] use RQ-KMeans, while RQ-GMM [tong2026rqgmm] uses probabilistic mixture components. Beyond residual quantization, parallel methods generate multiple codes from separate vector subspaces or token branches, including PQ [jegou2011pq], OPQ [ge2013opq], LLaDA-Rec [shi2025lladarec], and ACERec [xia2026acerec]. Moreover, hybrid tokenizers, including OneSearch [chen2025onesearch], QARM V2 [xia2026qarmv2], and Quantizing Intent [choi2026quantizing], combine residual and non-residual quantizers to capture hierarchical commonality and finer distinctions. Recently, methods such as DOS [yin2026dos], ReSID [liang2026resid], and HHQ [wang2026hhq] reshape the quantization space through orthogonal or hyperspherical structures. However, these methods leave the cross-level residual unexplored. Under full-centroid subtraction, the residual can still carry a selected-centroid component into the next codebook, making later levels revisit variation represented earlier. PRQ-KMeans addresses this gap by modeling this carryover and removing it through per-representation projection.

# Preliminaries and Motivation {#sec:preliminaries}

## RQ-KMeans for Hierarchical SIDs

In RQ-KMeans, each codeword is a K-Means centroid. Let $\mathcal{X}=\{\mathbf{x}_i\}_{i=1}^{N}\subset\mathbb{R}^{d}$ be the embeddings used to fit the tokenizer. A depth-$L$ RQ-KMeans tokenizer learns one codebook $\mathcal{C}^{(\ell)}=\{\mathbf{c}_j^{(\ell)}\}_{j=1}^{K_\ell}$ at each level and maps entity $i$ to the SID $(z_i^{(1)},\ldots,z_i^{(L)})$. Starting from $\mathbf{r}_i^{(1)}=\mathbf{x}_i$, Euclidean K-Means alternates between nearest-centroid assignment and centroid update: 
$$
\begin{aligned}
z_i^{(\ell)}
&=\arg\min_j \left\lVert \mathbf{r}_i^{(\ell)}-\mathbf{c}_j^{(\ell)} \right\rVert_2^2,\\
\mathbf{c}_j^{(\ell)}
&\leftarrow
\frac{1}{|\mathcal{I}_j^{(\ell)}|}
\sum_{i\in\mathcal{I}_j^{(\ell)}}\mathbf{r}_i^{(\ell)}.
\end{aligned}
$$
 where $\mathcal{I}_j^{(\ell)}=\{i:z_i^{(\ell)}=j\}$. After fitting, $z_i^{(\ell)}$ becomes the token at level $\ell$, and RQ-KMeans constructs the next-level representation by subtracting the selected centroid: 
$$
\mathbf{r}_i^{(\ell+1)}
=\mathbf{r}_i^{(\ell)}-\mathbf{c}_{z_i^{(\ell)}}^{(\ell)}.
$$
 Some implementations additionally apply the in-place update $\mathbf{r}_i^{(\ell+1)}\leftarrow\operatorname{norm}\!\left(\mathbf{r}_i^{(\ell+1)}\right)$ before the next level. Following previous work [chen2025onesearch; @chen2026onesearchv2], the industrial analysis below uses this normalized variant. Here, $\operatorname{norm}\!\left(\mathbf{v}\right)=\mathbf{v}/\left\lVert \mathbf{v} \right\rVert_2$ for nonzero $\mathbf{v}$. In reconstruction-oriented quantization, the residual is the approximation error left after selecting a centroid; in hierarchical SID tokenization, it also determines the representation available to the next level. Under *progressive commonality removal*, the selected centroid summarizes information shared within its cluster, while the residual should preserve the remaining differences. We next examine whether full-centroid subtraction achieves this goal for each representation.

## Residual Carryover after Centroid Subtraction

A centroid is shared by all representations assigned to its cluster, although these representations may contain different amounts of its directional component. Consider one representation--centroid pair and abbreviate it as $\mathbf{r}$ and $\mathbf{c}\neq\mathbf{0}$. Write $\mathbf{c}=\rho\hat{\mathbf{c}}$, where $\hat{\mathbf{c}}=\mathbf{c}/\left\lVert \mathbf{c} \right\rVert_2$ and $\rho=\left\lVert \mathbf{c} \right\rVert_2$. Let $\alpha=\mathbf{r}^\top\hat{\mathbf{c}}$ and $\mathbf{u}=\mathbf{r}-\alpha\hat{\mathbf{c}}$, so that $\mathbf{u}\perp\hat{\mathbf{c}}$. Then 
$$
\begin{aligned}
\mathbf{r}&= \alpha\hat{\mathbf{c}}+\mathbf{u}, \\
\mathbf{r}-\mathbf{c}&= (\alpha-\rho)\hat{\mathbf{c}}+\mathbf{u}.
\end{aligned}
$$
 Full-centroid subtraction applies the shared coefficient $\rho$, whereas representation $\mathbf{r}$ contains the instance-specific coefficient $\alpha$. When $\alpha\neq\rho$, the residual retains $(\alpha-\rho)\hat{\mathbf{c}}$ along the selected centroid direction; we call this component *residual carryover*. Figure [1](#fig:residual-orthogonality){reference-type="ref" reference="fig:residual-orthogonality"} illustrates the positive- and negative-carryover cases. An arithmetic-mean centroid matches the average coefficient within its assigned cluster, but not necessarily the coefficient of every representation. Appendix [7](#app:proofs){reference-type="ref" reference="app:proofs"} provides the corresponding identity and derivation.

## Empirical Motivation

We first measure residual carryover using a three-level RQ-KMeans tokenizer fitted to representations from the industrial dataset, with codebook sizes $1024$, $512$, and $128$. Section [5.1](#sec:experimental-setup){reference-type="ref" reference="sec:experimental-setup"} and Appendix [9](#app:experimental-config){reference-type="ref" reference="app:experimental-config"} provide the setup. For representation $i$, define the relative carryover magnitude at level $\ell$ as 
$$
m_i^{(\ell)}
=
\frac{
\left|\alpha_i^{(\ell)}-\rho_i^{(\ell)}\right|
}{
\left\lVert 
\mathbf{r}_i^{(\ell)}
-
\mathbf{c}_{z_i^{(\ell)}}^{(\ell)}
 \right\rVert_2
}.
$$
 Figure [2](#fig:carryover-retention-utilization){reference-type="ref" reference="fig:carryover-retention-utilization"}(a) reports mean ratios of 9.89%, 10.17%, and 7.44% at L1, L2, and L3, respectively. For scale, two independent isotropic directions in 128 dimensions have an expected absolute cosine of 7.07%; Appendix [10.1](#app:residual-geometry){reference-type="ref" reference="app:residual-geometry"} provides the derivation. The L1 and L2 means, corresponding to residuals passed to subsequent codebooks, exceed this reference by 2.82 and 3.10 percentage points, respectively, whereas the terminal L3 value is close to it.

We next test how this component affects the immediately following SID level. Keeping the L1 assignments fixed, we retain a fraction $\eta\in[0,1]$ of the L1 carryover: 
$$
\mathbf{r}_i^{(2)}(\eta)
=
\operatorname{norm}\!\left(
\eta\left(\alpha_i^{(1)}-\rho_i^{(1)}\right)
\hat{\mathbf{c}}_i^{(1)}+\mathbf{u}_i^{(1)}
\right).
$$
 Here, $\hat{\mathbf{c}}_i^{(1)}$ is the direction of the selected L1 centroid. The endpoints $\eta=1$ and $\eta=0$ retain the full RQ-KMeans carryover and remove it completely, respectively. For each $\eta$, we refit L2 with the same Euclidean K-Means configuration and measure the fraction of the $K_1K_2$ possible two-token item prefixes assigned to at least one item. Appendix [10.1](#app:residual-geometry){reference-type="ref" reference="app:residual-geometry"} provides the equivalent operational update and implementation details.

<figure id="fig:carryover-retention-utilization" data-latex-placement="t">
<figure>
<embed src="figure2_carryover_mean.pdf" />
<figcaption>Residual carryover</figcaption>
</figure>
<figure>
<embed src="figure2_carryover_retention.pdf" />
<figcaption>Controlled L2 utilization</figcaption>
</figure>
<figcaption>Empirical motivation on the industrial dataset. (a) Mean residual carryover ratio at each RQ-KMeans level. The dashed line marks the expected absolute cosine between two independent isotropic directions in 128 dimensions. (b) L2 prefix utilization after retaining a fraction <span class="math inline">\(\eta\)</span> of the L1 carryover. L1 assignments stay fixed; L2 is refit for every <span class="math inline">\(\eta\)</span>.</figcaption>
</figure>

<figure id="fig:dark-overview" data-latex-placement="!t">
<embed src="figure_prq_framework_ppt_v19.pdf" />
<figcaption>Overview of PRQ-KMeans. PRQ-KMeans initializes the first-level residual by removing the global-mean component. At level <span class="math inline">\(\ell\)</span>, Top-<span class="math inline">\(k\)</span> soft centroid refinement fits the codebook from the current residuals. Hard cosine assignment then selects a centroid and emits token <span class="math inline">\(z_i^{(\ell)}\)</span>; projection removes the selected-centroid component before the residual proceeds to level <span class="math inline">\(\ell+1\)</span>. SID encoding repeats the same hard-assignment and projection recursion using the learned codebooks.</figcaption>
</figure>

Figure [2](#fig:carryover-retention-utilization){reference-type="ref" reference="fig:carryover-retention-utilization"}(b) shows that L2 prefix utilization increases monotonically from $47.88\%$ at $\eta=1$ to $48.46\%$ at $\eta=0$. Under this controlled protocol, reducing selected-centroid carryover allows the immediately following level to use a broader set of prefixes. This observation motivates constructing the next-level representation by removing the selected-centroid component through projection.

# Methodology {#sec:dark}

## Overview

Figure [3](#fig:dark-overview){reference-type="ref" reference="fig:dark-overview"} gives an overview of PRQ-KMeans. It first removes the global component from the input embeddings. It then learns the codebooks sequentially: at each level, Top-$k$ soft weights refine the current centroids, hard cosine assignment emits a token, and the projection residual becomes the input used to fit the next codebook. Once the hierarchy is trained, SID encoding repeats the hard assignment and residual update using the learned global mean and codebooks during inference. Projection defines the cross-level update, while global removal and soft refinement prepare its input representations and centroids. Appendix [8](#app:algorithm){reference-type="ref" reference="app:algorithm"} gives the complete algorithm.

## Projection Residual Construction

PRQ-KMeans removes the selected-centroid component by requiring the next residual $\mathbf{v}$ to be orthogonal to the selected centroid $\mathbf{c}$. Orthogonality alone, however, does not determine a useful residual; even the zero vector satisfies this constraint. We therefore choose the orthogonal residual that changes the current representation $\mathbf{r}$ as little as possible: 
$$
\mathbf{v}^\star
=\underset{\mathbf{v}}{\arg\min}\;\left\lVert \mathbf{v}-\mathbf{r} \right\rVert_2^{2}
\quad\text{s.t.}\quad
\mathbf{v}^\top\mathbf{c}=0.
$$
 Solving this problem gives 
$$
\mathbf{v}^\star
=\mathbf{r}-\frac{\mathbf{r}^\top\mathbf{c}}{\left\lVert \mathbf{c} \right\rVert_2^{2}}\mathbf{c}.
$$

This solution directly removes the carryover identified in Eq. [\[eq:centroid-decomp\]](#eq:centroid-decomp){reference-type="eqref" reference="eq:centroid-decomp"}. Recall that $\mathbf{c}=\rho\hat{\mathbf{c}}$, $\alpha=\mathbf{r}^\top\hat{\mathbf{c}}$, and $\mathbf{r}=\alpha\hat{\mathbf{c}}+\mathbf{u}$. The component subtracted in Eq. [\[eq:general-projection-residual\]](#eq:general-projection-residual){reference-type="eqref" reference="eq:general-projection-residual"} is 
$$
\frac{\mathbf{r}^\top\mathbf{c}}{\left\lVert \mathbf{c} \right\rVert_2^{2}}\mathbf{c}
=
\alpha\hat{\mathbf{c}}.
$$
 Consequently, $\mathbf{v}^\star=\mathbf{r}-\alpha\hat{\mathbf{c}}=\mathbf{u}$. Unlike the RQ-KMeans residual $(\alpha-\rho)\hat{\mathbf{c}}+\mathbf{u}$, the projection residual contains no remaining component along the selected centroid.

Proposition [1](#prop:projection-properties){reference-type="ref" reference="prop:projection-properties"} formalizes these guarantees.

**Proposition 1** (Minimum-change orthogonal residual). *For any $\mathbf{r}\in\mathbb{R}^{d}$ and nonzero $\mathbf{c}$, the projection residual $\mathbf{v}^\star$ in Eq. [\[eq:general-projection-residual\]](#eq:general-projection-residual){reference-type="eqref" reference="eq:general-projection-residual"} is the unique solution to Eq. [\[eq:orthogonal-residual-opt\]](#eq:orthogonal-residual-opt){reference-type="eqref" reference="eq:orthogonal-residual-opt"}. It satisfies $\mathbf{c}^\top\mathbf{v}^\star=0$ and has the smallest Euclidean distance to $\mathbf{r}$ among all vectors orthogonal to $\mathbf{c}$.*

Centroid magnitude does not affect the component removed by Eq. [\[eq:general-projection-residual\]](#eq:general-projection-residual){reference-type="eqref" reference="eq:general-projection-residual"}. PRQ-KMeans therefore compares representations and centroids using cosine similarity, which is likewise unaffected by centroid magnitude. The same cosine scores are used for Top-$k$ soft refinement and hard assignment. The complete proofs are provided in Appendix [7](#app:proofs){reference-type="ref" reference="app:proofs"}.

## Global Component Removal

A component shared across the entire embedding collection can dominate the first partition. Standard K-Means uses the mean of each cluster as its centroid, summarizing information shared by the representations in that cluster. PRQ-KMeans applies the same idea before the first SID level: it uses the mean of all input representations to summarize information shared across the collection. We write $\bar{\mathbf{x}}_i=\operatorname{norm}\!\left(\mathbf{x}_i\right)$ for the L2-normalized input embedding. Their global mean is 
$$
\boldsymbol{\mu}=\frac{1}{N}\sum_{i=1}^{N}\bar{\mathbf{x}}_i.
$$
 Before emitting any token, PRQ-KMeans removes the component along this mean and obtains the first-level representation: 
$$
\mathbf{r}_i^{(1)}
=
\operatorname{norm}\!\left(
\bar{\mathbf{x}}_i-
\frac{\bar{\mathbf{x}}_i^\top\boldsymbol{\mu}}{\left\lVert \boldsymbol{\mu} \right\rVert_2^{2}}\boldsymbol{\mu}
\right).
$$
 The global mean is learned once during tokenizer fitting and reused during encoding. Equation [\[eq:global-removal\]](#eq:global-removal){reference-type="eqref" reference="eq:global-removal"} produces the representations used to fit the first codebook; subsequent levels apply the same residual construction to the selected centroid.

## Top-$k$ Soft Centroid Refinement

Because the residual update depends on the selected centroid, reliable centroid estimation matters. Hard K-Means uses each representation to update only its assigned centroid, ignoring its similarity to nearby centroids around a cluster boundary. During each fitting iteration, PRQ-KMeans computes the cosine scores and selects the Top-$k$ candidate centroids: 
$$
\begin{aligned}
s_{ij}^{(\ell)}
&=
\operatorname{cos}
\left(\mathbf{r}_i^{(\ell)},\mathbf{c}_j^{(\ell)}\right),\\
\mathcal{N}_k(\mathbf{r}_i^{(\ell)})
&=
\operatorname{TopK}_{j\in\{1,\ldots,K_\ell\}}s_{ij}^{(\ell)}.
\end{aligned}
$$
 Within this candidate set, the soft weight is 
$$
w_{ij}^{(\ell)}=
\frac{\exp\!\left(\beta s_{ij}^{(\ell)}\right)}
{\sum_{t\in\mathcal{N}_k(\mathbf{r}_i^{(\ell)})}
\exp\!\left(\beta s_{it}^{(\ell)}\right)}
$$
 for $j\in\mathcal{N}_k(\mathbf{r}_i^{(\ell)})$, and zero otherwise, where $\beta>0$ is the softmax concentration (inverse-temperature) parameter; larger $\beta$ produces sharper weights.

Each centroid is updated using the representations for which it is a candidate: 
$$
\mathbf{c}_j^{(\ell)}\leftarrow
\frac{\sum_i w_{ij}^{(\ell)}\mathbf{r}_i^{(\ell)}}
{\sum_i w_{ij}^{(\ell)}}.
$$
 Restricting the weights to the $k$ nearest centroids keeps each update local while allowing a boundary representation to contribute to nearby candidates. The score, weight, and centroid-update steps are repeated for a fixed number of fitting iterations. Soft weights are used only while refining the current codebook. After refinement, hard assignment emits the token and constructs the residual passed to the next level.

## Sequential Codebook Fitting and SID Encoding

In the recursion, Eq. [\[eq:general-projection-residual\]](#eq:general-projection-residual){reference-type="eqref" reference="eq:general-projection-residual"} is applied with $\mathbf{r}=\mathbf{r}_i^{(\ell)}$ and $\mathbf{c}=\mathbf{c}_{z_i^{(\ell)}}^{(\ell)}$. After fitting $\mathcal{C}^{(\ell)}$, PRQ-KMeans assigns each fitting representation to one centroid using hard cosine assignment: 
$$
z_i^{(\ell)}=
\arg\max_j
\operatorname{cos}
\left(\mathbf{r}_i^{(\ell)},\mathbf{c}_j^{(\ell)}\right).
$$
 The selected index $z_i^{(\ell)}$ gives the current token. Writing the selected centroid as $\mathbf{c}_i^{(\ell)}=\mathbf{c}_{z_i^{(\ell)}}^{(\ell)}$, PRQ-KMeans removes its component and normalizes the result in one update: 
$$
\mathbf{r}_i^{(\ell+1)}
=
\operatorname{norm}\!\left(
\mathbf{r}_i^{(\ell)}
-
\frac{
\mathbf{r}_i^{(\ell)\top}
\mathbf{c}_i^{(\ell)}
}{
\left\lVert \mathbf{c}_i^{(\ell)} \right\rVert_2^{2}
}
\mathbf{c}_i^{(\ell)}
\right).
$$
 For a nonzero projection residual, the normalization in Eq. [\[eq:local-projection-recursion\]](#eq:local-projection-recursion){reference-type="eqref" reference="eq:local-projection-recursion"} is well defined; vector $\mathbf{r}_i^{(\ell+1)}$ is used to fit $\mathcal{C}^{(\ell+1)}$. Repeating this process learns the hierarchy level by level.

Once fitting is complete, SID encoding reuses the learned global mean and codebooks, repeating the same hard assignment, token emission, projection, and normalization steps without further updates.

# Experiments {#sec:experiments}

## Experimental Setup {#sec:experimental-setup}

#### Datasets.

We primarily evaluate PRQ-KMeans on a publicly released industrial e-commerce search dataset from prior work [li2026kuaisearch]. It contains approximately 7.8 million items and 9.0 million training-query records for tokenizer fitting. Following OneSearch [chen2025onesearch], these data form three training stages of approximately 36 million, 54 million, and 46 million examples, with separate Order and Click test sets from logged purchases and clicks. We also evaluate on the Amazon Sports, Toys, and Clothing benchmarks [he2016ups] and LastFM [cantador2011hetrec], following prior work [rajput2023tiger; @wan2026r3vae]. Appendix [9](#app:experimental-config){reference-type="ref" reference="app:experimental-config"} provides the dataset details.

+----------------------------------+-------------------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------+
|                                  | Downstream Evaluation                                                                     | Codebook Quality                                                                                                                                |
+:=================================+:====================:+:====================:+:====================:+:====================:+:===================:+:============:+:===================:+:==================:+:===================:+:===================:+:===================:+
| 2-5(l)6-12 Method                | Order                                       | Click                                       | Full SID            | Utilization (%)                                         | Gini                                                            |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| 2-3(lr)4-5(lr)6-6(lr)7-9(l)10-12 | HitRate              | MRR                  | HitRate              | MRR                  | ICR (%)             | L1           | L2                  | L3                 | L1                  | L2                  | L3                  |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| *Codebook: 1024--512--128*                                                                                                                                                                                                                                                     |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| 1-12 RQ-VAE                      | 0.2474               | 0.0501               | 0.2921               | 0.0446               | 54.24               | **100.00**   | 47.55               | 3.22               | 0.407               | 0.795               | 0.601               |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| R3-VAE                           | 0.2289               | 0.0449               | 0.2788               | 0.0402               | 54.96               | 99.41        | [51.04]{.underline} | 3.34               | 0.427               | 0.783               | 0.592               |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| RQ-KMeans                        | [0.2913]{.underline} | [0.0644]{.underline} | [0.3279]{.underline} | [0.0540]{.underline} | [55.52]{.underline} | **100.00**   | 47.88               | [3.61]{.underline} | 0.413               | [0.774]{.underline} | [0.569]{.underline} |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| RQ-GMM                           | 0.2687               | 0.0594               | 0.3071               | 0.0483               | 50.66               | 99.90        | 38.57               | 3.06               | 0.412               | 0.783               | 0.598               |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| PQ-KMeans                        | 0.0400               | 0.0061               | 0.0521               | 0.0054               | 50.45               | **100.00**   | 22.52               | 0.67               | 0.351               | 0.934               | 0.891               |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| OPQ-KMeans                       | 0.1242               | 0.0225               | 0.1393               | 0.0164               | 47.35               | **100.00**   | 21.85               | 1.15               | **0.276**           | 0.916               | 0.804               |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| PRQ-KMeans                       | **0.3128**           | **0.0720**           | **0.3488**           | **0.0588**           | **58.45**           | **100.00**   | **57.78**           | **3.99**           | [0.298]{.underline} | **0.758**           | **0.546**           |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| *Codebook: 1024--512--128--64--64*                                                                                                                                                                                                                                             |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| 1-12 ResKmeansFSQ                | 0.4038               | 0.1194               | 0.4364               | 0.0969               | 89.19               | **100.00**   | [47.88]{.underline} | 3.61               | [0.413]{.underline} | [0.774]{.underline} | 0.569               |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| RQ-OPQ                           | [0.4276]{.underline} | [0.1340]{.underline} | [0.4650]{.underline} | [0.1083]{.underline} | **98.99**           | **100.00**   | [47.88]{.underline} | [8.00]{.underline} | [0.413]{.underline} | [0.774]{.underline} | [0.266]{.underline} |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+
| PRQ-OPQ                          | **0.4359**           | **0.1364**           | **0.4713**           | **0.1089**           | [98.74]{.underline} | **100.00**   | **57.78**           | **8.42**           | **0.298**           | **0.758**           | **0.241**           |
+----------------------------------+----------------------+----------------------+----------------------+----------------------+---------------------+--------------+---------------------+--------------------+---------------------+---------------------+---------------------+

+--------------------------------+---------------------------------------------+---------------------------------------------+---------------------------------------------+---------------------------------------------+
|                                | Sports                                      | Toys                                        | Clothing                                    | LastFM                                      |
+:===============================+=====================:+=====================:+=====================:+=====================:+=====================:+=====================:+=====================:+=====================:+
| 2-3(lr)4-5(lr)6-7(l)8-9 Method | Recall               | NDCG                 | Recall               | NDCG                 | Recall               | NDCG                 | Recall               | NDCG                 |
+--------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| RQ-VAE                         | 0.0522               | **0.0219**           | 0.0751               | 0.0321               | 0.0357               | 0.0141               | 0.0082               | 0.0033               |
+--------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| R3-VAE                         | 0.0514               | 0.0211               | 0.0812               | [0.0354]{.underline} | [0.0361]{.underline} | [0.0147]{.underline} | 0.0074               | 0.0029               |
+--------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| RQ-KMeans                      | [0.0528]{.underline} | [0.0215]{.underline} | [0.0824]{.underline} | 0.0346               | 0.0330               | 0.0132               | [0.0115]{.underline} | [0.0042]{.underline} |
+--------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| RQ-GMM                         | 0.0506               | 0.0209               | 0.0711               | 0.0287               | 0.0341               | 0.0133               | 0.0082               | 0.0024               |
+--------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| PQ-KMeans                      | 0.0087               | 0.0033               | 0.0177               | 0.0080               | 0.0082               | 0.0034               | 0.0016               | 0.0007               |
+--------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| OPQ-KMeans                     | 0.0379               | 0.0151               | 0.0403               | 0.0171               | 0.0233               | 0.0087               | 0.0033               | 0.0014               |
+--------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| PRQ-KMeans                     | **0.0531**           | **0.0219**           | **0.0851**           | **0.0361**           | **0.0382**           | **0.0151**           | **0.0179**           | **0.0076**           |
+--------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+

: Performance evaluation on the public benchmarks. {#tab:public-main}

#### Baselines.

We compare PRQ-KMeans with learned residual tokenizers RQ-VAE [lee2022rqvae] and R3-VAE [wan2026r3vae], post-hoc tokenizers RQ-KMeans [luo2024qarm] and RQ-GMM [tong2026rqgmm], and parallel quantizers PQ-KMeans [jegou2011pq] and OPQ-KMeans [ge2013opq]. For the five-level industrial setting, we also evaluate hybrid tokenizers that combine a hierarchical residual prefix with suffix tokens [chen2025onesearch; @xia2026qarmv2]. RQ-OPQ [chen2025onesearch] uses two RQ-KMeans levels, a balanced K-Means third level, and two OPQ suffix tokens. ResKmeansFSQ [xia2026qarmv2] uses three RQ-KMeans levels followed by two FSQ suffix tokens. PRQ-OPQ replaces the first two RQ-KMeans levels of RQ-OPQ with PRQ-KMeans, while retaining its balanced third-level K-Means and two OPQ suffix tokens. This construction evaluates the compatibility of PRQ-KMeans with the balanced third level and OPQ suffix used in RQ-OPQ. Appendix [9](#app:experimental-config){reference-type="ref" reference="app:experimental-config"} provides the reproduction and alignment details.

#### Implementation and Evaluation.

For the industrial dataset, we follow OneSearch [chen2025onesearch], using its 128-dimensional distilled-BGE query and item representations and BART-Base retriever [lewis2020bart]. All tokenizers share the three-stage training, decoding, and evaluation pipeline. The three-level setting uses a 1024-512-128 codebook; the five-level setting uses the same three-level prefix followed by two 64-way suffix tokens. For the public benchmarks, we use 768-dimensional Sentence-T5-Base item embeddings [ni2022sentencet5], a 256-256-256 codebook, and the TIGER pipeline [rajput2023tiger; @wan2026r3vae]. PRQ-KMeans uses $k=2$ on the public benchmarks and $k=5$ on the industrial dataset due to their different codebook sizes, with $\beta=15$ in both settings. Following OneSearch, industrial evaluation reports HitRate@50 and MRR@50 for Order and Click, together with the independent-code ratio (ICR), prefix utilization, and used-prefix Gini for codebook quality. Public evaluation reports item-level Recall@20 and NDCG@20; Appendix [9](#app:experimental-config){reference-type="ref" reference="app:experimental-config"} provides evaluation details. The code will be released upon acceptance.

## Overall Performance

#### Industrial benchmark.

We compare three-level codebook quality (Table [\[tab:industry-main\]](#tab:industry-main){reference-type="ref" reference="tab:industry-main"}). Among all evaluated methods, PRQ-KMeans obtains the highest ICR and L2--L3 prefix utilization together with the lowest L2--L3 Gini. Relative to RQ-KMeans, ICR increases from 55.52% to 58.45%, L2--L3 utilization rises from 47.88%/3.61% to 57.78%/3.99%, and L2--L3 Gini decreases from 0.774/0.569 to 0.758/0.546.

PRQ-KMeans also improves downstream generative retrieval. RQ-KMeans is the strongest three-level baseline on all four metrics. Relative to RQ-KMeans, PRQ-KMeans improves Order HitRate and MRR by 7.4% and 11.8%, respectively, and Click HitRate and MRR by 6.4% and 8.9%. In the five-level hybrid setting, PRQ-OPQ achieves the best Order and Click results on all four downstream metrics among the three aligned tokenizers and improves over RQ-OPQ by 0.6%--1.9%. This result supports the compatibility of the PRQ-KMeans prefix with an OPQ suffix under the same industrial tokenizer interface.

#### Public benchmarks.

Across four benchmarks, PRQ-KMeans obtains the best or tied-best value on all eight metrics and exceeds RQ-KMeans in every comparison (Table [1](#tab:public-main){reference-type="ref" reference="tab:public-main"}). The gains are modest on Sports and Toys, larger on Clothing, and most pronounced on LastFM, where Recall increases from 0.0115 to 0.0179 and NDCG from 0.0042 to 0.0076 relative to RQ-KMeans. These results extend the evidence beyond the industrial setting to multiple public domains.

+----------------+---------------------------------------------+---------------------------------------------+
| Variant        | Order                                       | Click                                       |
+:===============+:====================:+:====================:+:====================:+:====================:+
| 2-3(l)4-5      | HitRate              | MRR                  | HitRate              | MRR                  |
+----------------+----------------------+----------------------+----------------------+----------------------+
| PRQ-KMeans     | **0.3128**           | **0.0720**           | **0.3488**           | **0.0588**           |
+----------------+----------------------+----------------------+----------------------+----------------------+
| $-$ Global     | 0.3017               | 0.0697               | 0.3379               | 0.0560               |
+----------------+----------------------+----------------------+----------------------+----------------------+
| $-$ Soft       | [0.3067]{.underline} | [0.0705]{.underline} | [0.3460]{.underline} | [0.0584]{.underline} |
+----------------+----------------------+----------------------+----------------------+----------------------+
| $-$ Projection | 0.2985               | 0.0687               | 0.3328               | 0.0548               |
+----------------+----------------------+----------------------+----------------------+----------------------+

: Ablation study on the industrial dataset. {#tab:ablation-kuaishou}

## Ablation Study {#sec:component-ablations}

Tables [2](#tab:ablation-kuaishou){reference-type="ref" reference="tab:ablation-kuaishou"} and [3](#tab:ablation-public){reference-type="ref" reference="tab:ablation-public"} (in Appendix) report the industrial and public ablations, respectively. We compare the complete model with three variants: *$-$ Global* omits global component removal; *$-$ Soft* replaces Top-$k$ soft refinement with hard centroid updates; and *$-$ Projection* retains Global and Top-$k$ refinement but replaces cosine fitting and assignment with Euclidean counterparts and projection residualization with full-centroid subtraction. The complete PRQ-KMeans model achieves the best result on every industrial metric and the best or tied-best result on all eight public metrics, tying *$-$ Global* on Clothing NDCG. On the industrial dataset, removing Projection produces the largest decrease on all four metrics, while removing Global or Soft also yields consistent drops. On the public benchmarks, removing Projection produces the largest decrease on all six Amazon metrics, while LastFM is most sensitive to Soft. Removing Global lowers seven of eight metrics and ties the complete model on Clothing NDCG.

## Sensitivity and Robustness

#### Hyperparameter sensitivity.

We study sensitivity to $k$, the number of nearby centroids receiving weighted updates, and $\beta$, which controls weight concentration. Figure [6](#fig:hyperparameter-sensitivity){reference-type="ref" reference="fig:hyperparameter-sensitivity"} shows that $k=2$ and $k=5$ perform better than $k=1$ and $k=10$. This suggests a trade-off: a small neighborhood limits sharing near cluster boundaries, while larger neighborhoods may weaken locality by updating less similar centroids. For $\beta$, $\beta=10$ performs worse, while results remain comparable across $\beta=15$--25. This suggests that diffuse weights may obscure similarity differences among the centroids, whereas sharper weights better prioritize the closest candidates. Appendix [10.3](#app:sensitivity){reference-type="ref" reference="app:sensitivity"} provides results on the public benchmarks.

<figure id="fig:hyperparameter-sensitivity" data-latex-placement="t">
<figure id="fig:topk-sensitivity">
<embed src="figure7_topk_sensitivity.pdf" />
<figcaption>Top-<span class="math inline">\(k\)</span></figcaption>
</figure>
<figure id="fig:beta-sensitivity">
<embed src="figure7_beta_sensitivity.pdf" />
<figcaption>Weight concentration</figcaption>
</figure>
<figcaption>Hyperparameter sensitivity on the industrial dataset.</figcaption>
</figure>

#### Embedding robustness.

To evaluate robustness across input embeddings, we replace the aligned BGE representations used in the main experiment with aligned Qwen3-Embedding-0.6B representations [zhang2025qwen3embedding]. We rerun five tokenizers using these 128-dimensional representations, with the alignment procedure, codebook sizes, and downstream protocol unchanged. Figure [7](#fig:embedding-robustness){reference-type="ref" reference="fig:embedding-robustness"} shows that PRQ-KMeans achieves the highest HitRate and MRR on both Order and Click under the alternative embedding, supporting its robustness to different input embeddings.

<figure id="fig:embedding-robustness" data-latex-placement="t">
<figure>
<embed src="embedding_robustness_hitrate.pdf" />
<figcaption>HitRate</figcaption>
</figure>
<figure>
<embed src="embedding_robustness_mrr.pdf" />
<figcaption>MRR</figcaption>
</figure>
<figcaption>Embedding robustness on the industrial dataset. The aligned BGE representations used in the main experiment are replaced with aligned Qwen3 representations, while the codebook sizes and downstream protocol remain unchanged. KM denotes K-Means.</figcaption>
</figure>

## Qualitative Analysis

#### Centroid visualization.

To visualize how residual construction shapes the learned codebooks, we use the L1--L3 centroids of RQ-KMeans and PRQ-KMeans and jointly embed them in two dimensions with t-SNE [vandermaaten2008visualizing]. In RQ-KMeans, L1 centroids span a broad region, whereas L2 and especially L3 centroids form a dense core. This pattern is consistent with residual carryover: when the selected-centroid component remains, later codebooks receive representations that still vary along earlier centroid directions and may revisit previously represented variation. In contrast, PRQ-KMeans removes this component before fitting the next codebook, and its L2 and L3 centroids cover a broader region. Together with the higher later-level utilization and lower Gini in Table [\[tab:industry-main\]](#tab:industry-main){reference-type="ref" reference="tab:industry-main"}, this visualization provides qualitative support for progressive commonality removal.

<figure id="fig:tsne-centroids" data-latex-placement="t">
<embed src="tsne_centroids_combined.pdf" />
<figcaption>Centroid visualization on the industrial dataset. L1–L3 centroids from RQ-KMeans and PRQ-KMeans are jointly embedded using one t-SNE fit; both panels share coordinates and axis limits, and colors and markers denote SID levels.</figcaption>
</figure>

#### Case study.

We trace 12 Kitty-themed slippers assigned to one RQ-KMeans full SID. Under PRQ-KMeans, these items retain one shared level-1 prefix, separate into two level-2 prefixes, and form three full SIDs containing four items each. In this group, the later tokens distinguish observed indoor soft-soled, outdoor/dormitory, and mixed-use variants while retaining the shared product theme. Appendix [10.4](#app:qualitative-prefix){reference-type="ref" reference="app:qualitative-prefix"} reports the exact collision-group statistics and selection procedure; it also presents a case study of the weak-intent query "hotel."

# Conclusion

This paper presents PRQ-KMeans, a post-hoc hierarchical SID tokenizer based on progressive commonality removal. It removes the global component before the first level and refines each codebook with Top-$k$ soft weights. After assignment, it removes the selected-centroid component through projection before fitting the next codebook. PRQ-KMeans achieves the best overall downstream retrieval performance on the industrial dataset and four public benchmarks. Component ablations support the complete design. Together, these results support explicitly controlling what is passed between successive SID levels.

# Theoretical Proofs {#app:proofs}

We first derive how representation-level carryover behaves within a cluster, including the case in which the centroid is the arithmetic mean of its assigned representations. We then prove the geometric properties of the projection residual used by PRQ-KMeans.

## Residual-Carryover Identity

Consider a nonzero centroid $\mathbf{c}$, let $\rho=\left\lVert \mathbf{c} \right\rVert_2$ and $\hat{\mathbf{c}}=\mathbf{c}/\rho$, and fix a nonempty assigned set $\mathcal{I}_j$. For each $i\in\mathcal{I}_j$, write $\mathbf{r}_i=\alpha_i\hat{\mathbf{c}}+\mathbf{u}_i$, where $\alpha_i=\mathbf{r}_i^\top\hat{\mathbf{c}}$ and $\mathbf{u}_i\perp\hat{\mathbf{c}}$, and let $\bar\alpha_j=|\mathcal{I}_j|^{-1}
\sum_{i\in\mathcal{I}_j}\alpha_i$. Because the carryover coefficient is $\alpha_i-\rho$, its mean squared magnitude satisfies 
$$
\frac{1}{|\mathcal{I}_j|}
\sum_{i\in\mathcal{I}_j}(\alpha_i-\rho)^2
=
\operatorname{Var}_{\mathcal{I}_j}(\alpha)
+(\bar\alpha_j-\rho)^2.
$$
 Here, $\operatorname{Var}_{\mathcal{I}_j}(\alpha)
=|\mathcal{I}_j|^{-1}
\sum_{i\in\mathcal{I}_j}(\alpha_i-\bar\alpha_j)^2$ denotes the population variance within the assigned cluster. When $\mathbf{c}$ is the arithmetic mean of the assigned representations, $\bar\alpha_j=\hat{\mathbf{c}}^{\top}\mathbf{c}=\rho$. The mean squared carryover then equals the within-cluster variance of $\alpha_i$ and becomes zero only when all assigned representations have the same coefficient along the centroid direction. For a non-mean centroid, the second term in Eq. [\[eq:cluster-coefficient-variance\]](#eq:cluster-coefficient-variance){reference-type="eqref" reference="eq:cluster-coefficient-variance"} captures the additional offset.

## Proof of Proposition [1](#prop:projection-properties){reference-type="ref" reference="prop:projection-properties"} {#proof-of-proposition-propprojection-properties}

The identity above characterizes why full-centroid subtraction can retain a component along the selected centroid. We now prove that the projection residual removes this component with the minimum Euclidean change, as stated in Proposition [1](#prop:projection-properties){reference-type="ref" reference="prop:projection-properties"}. Let $\mathbf{c}\in\mathbb{R}^{d}$ be nonzero and define 
$$
\mathbf{v}^\star
=\mathbf{r}-\frac{\mathbf{r}^\top\mathbf{c}}{\left\lVert \mathbf{c} \right\rVert_2^{2}}\mathbf{c}.
$$

#### Exact orthogonality.

By direct expansion, 
$$
\mathbf{c}^\top\mathbf{v}^\star
=
\mathbf{c}^\top\mathbf{r}-
\frac{\mathbf{r}^\top\mathbf{c}}{\left\lVert \mathbf{c} \right\rVert_2^{2}}\left\lVert \mathbf{c} \right\rVert_2^{2}
=0.
$$
 If $\mathbf{v}^\star\neq\mathbf{0}$, normalization multiplies it by a positive scalar and therefore preserves orthogonality.

#### Minimum Euclidean change.

The feasible set $\mathcal{S}=\{\mathbf{v}:\mathbf{v}^\top\mathbf{c}=0\}$ is a closed linear subspace. Because $\mathbf{v}^\star\in\mathcal{S}$ and $\mathbf{v}^\star-\mathbf{r}=-(\mathbf{r}^\top\mathbf{c}/\left\lVert \mathbf{c} \right\rVert_2^{2})\mathbf{c}
\in\operatorname{span}(\mathbf{c})=\mathcal{S}^{\perp}$, any feasible $\mathbf{v}\in\mathcal{S}$ satisfies 
$$
\left\lVert \mathbf{v}-\mathbf{r} \right\rVert_2^{2}
=
\left\lVert \mathbf{v}-\mathbf{v}^\star \right\rVert_2^{2}
+\left\lVert \mathbf{v}^\star-\mathbf{r} \right\rVert_2^{2}.
$$
 The second term is fixed and the first is nonnegative, with equality only when $\mathbf{v}=\mathbf{v}^\star$. Thus $\mathbf{v}^\star$ is the unique solution to Eq. [\[eq:orthogonal-residual-opt\]](#eq:orthogonal-residual-opt){reference-type="eqref" reference="eq:orthogonal-residual-opt"}. This minimum-change property applies to the projection residual before normalization.

# Algorithm Details {#app:algorithm}

Algorithm [\[alg:prq-kmeans\]](#alg:prq-kmeans){reference-type="ref" reference="alg:prq-kmeans"} presents the complete fitting and encoding procedure. The fitting stage learns the global mean and level-wise codebooks from the input embeddings. The encoding stage freezes these parameters and generates a hierarchical SID for each embedding.

**Input**: embeddings $\{\mathbf{x}_i\}_{i=1}^{N}$, depth $L$, codebook sizes $\{K_\ell\}_{\ell=1}^{L}$, neighborhood size $k$, concentration $\beta$, and the number of refinement iterations\
**Output**: global mean $\boldsymbol{\mu}$, codebooks $\{\mathcal{C}^{(\ell)}\}_{\ell=1}^{L}$, and hierarchical SIDs

**Tokenizer Fitting** *Global Component Removal* $\bar{\mathbf{x}}_i\leftarrow\operatorname{norm}\!\left(\mathbf{x}_i\right)$ for all $i$ $\boldsymbol{\mu}\leftarrow N^{-1}\sum_i\bar{\mathbf{x}}_i$ $\mathbf{r}_i^{(1)}\leftarrow
  \operatorname{norm}\!\left(\bar{\mathbf{x}}_i-
  (\bar{\mathbf{x}}_i^\top\boldsymbol{\mu}/\left\lVert \boldsymbol{\mu} \right\rVert_2^{2})\boldsymbol{\mu}\right)$ for all $i$ Sample $K_\ell$ current residuals to initialize the centroids *Top-$k$ Soft Centroid Refinement* $s_{ij}^{(\ell)}\leftarrow
      \operatorname{cos}(\mathbf{r}_i^{(\ell)},\mathbf{c}_j^{(\ell)})$ $\mathcal{N}_{k,i}^{(\ell)}\leftarrow
      \operatorname{TopK}_j s_{ij}^{(\ell)}$ $\displaystyle
      w_{ij}^{(\ell)}\leftarrow
      \frac{\exp(\beta s_{ij}^{(\ell)})}
      {\sum_{t\in\mathcal{N}_{k,i}^{(\ell)}}
      \exp(\beta s_{it}^{(\ell)})}$ for $j\in\mathcal{N}_{k,i}^{(\ell)}$; set it to zero otherwise $\displaystyle
      \mathbf{c}_j^{(\ell)}\leftarrow
      \frac{\sum_i w_{ij}^{(\ell)}\mathbf{r}_i^{(\ell)}}
      {\sum_i w_{ij}^{(\ell)}}$ *Hard Assignment* $z_i^{(\ell)}\leftarrow
    \arg\max_j\operatorname{cos}(\mathbf{r}_i^{(\ell)},\mathbf{c}_j^{(\ell)})$ $\mathbf{c}_i^{(\ell)}\leftarrow
    \mathbf{c}_{z_i^{(\ell)}}^{(\ell)}$ *Projection Residual* $\mathbf{r}_i^{(\ell+1)}\leftarrow
      \operatorname{norm}\!\left(\mathbf{r}_i^{(\ell)}
      -\frac{\mathbf{r}_i^{(\ell)\top}\mathbf{c}_i^{(\ell)}}
      {\left\lVert \mathbf{c}_i^{(\ell)} \right\rVert_2^{2}}\mathbf{c}_i^{(\ell)}\right)$ **SID Encoding** $\bar{\mathbf{x}}_i\leftarrow\operatorname{norm}\!\left(\mathbf{x}_i\right)$ $\mathbf{r}_i^{(1)}\leftarrow
    \operatorname{norm}\!\left(\bar{\mathbf{x}}_i-
    (\bar{\mathbf{x}}_i^\top\boldsymbol{\mu}/\left\lVert \boldsymbol{\mu} \right\rVert_2^{2})\boldsymbol{\mu}\right)$ $z_i^{(\ell)}\leftarrow
      \arg\max_j\operatorname{cos}(\mathbf{r}_i^{(\ell)},\mathbf{c}_j^{(\ell)})$ $\mathbf{c}_i^{(\ell)}\leftarrow
      \mathbf{c}_{z_i^{(\ell)}}^{(\ell)}$ $\mathbf{r}_i^{(\ell+1)}\leftarrow
        \operatorname{norm}\!\left(\mathbf{r}_i^{(\ell)}
        -\frac{\mathbf{r}_i^{(\ell)\top}\mathbf{c}_i^{(\ell)}}
        {\left\lVert \mathbf{c}_i^{(\ell)} \right\rVert_2^{2}}\mathbf{c}_i^{(\ell)}\right)$ Store $(z_i^{(1)},\ldots,z_i^{(L)})$ as the SID of $\mathbf{x}_i$ **return** $\boldsymbol{\mu}$, $\{\mathcal{C}^{(\ell)}\}_{\ell=1}^{L}$, and all stored SIDs

# Experimental Details {#app:experimental-config}

This section describes the public and industrial benchmark protocols, the baseline configurations, and the metrics and reproducibility settings used throughout the experiments.

## Public Benchmark Setup

The public evaluation uses the GenRec data processing and TIGER encoder--decoder pipeline [rajput2023tiger; @wan2026r3vae] on Sports, Toys, Clothing, and LastFM. Tokenizers are fitted on 768-dimensional Sentence-T5-Base item representations [ni2022sentencet5], and every tokenizer produces a three-level SID with a 256-256-256 codebook. PRQ-KMeans uses $k=2$ and $\beta=15$.

All SIDs are evaluated with the same TIGER encoder--decoder, which has four encoder layers, four decoder layers, model dimension 128, feed-forward dimension 1024, and six attention heads. Training runs for at most 200 epochs with learning rate $10^{-4}$, zero weight decay, training batch size 256, and inference batch size 96. The best validation checkpoint is selected with patience 10, and decoding uses beam size 30. The public results use item-level Recall and NDCG. While some previous work reports SID-level metrics, we use item-level Recall and NDCG to account for SID collisions [zhang2026reliable]. Specifically, for each predicted SID with multiple mapped items, the evaluator randomly selects one representative item with fixed seed 42; duplicate item predictions are removed before metric computation.

## Industrial Benchmark Setup

The industrial benchmark follows the OneSearch training and evaluation framework [chen2025onesearch]. Tokenizer fitting uses 7,797,542 items and 9,046,403 training-query records, for 16,843,945 representations in total. The 128-dimensional representations encode query text, item titles, prices, keywords, and OCR-derived text with a distilled BGE encoder aligned by query--query, item--item, and query--item objectives.

The three- and five-level settings use 1024-512-128 and 1024-512-128-64-64 SIDs, respectively. PRQ-KMeans uses $k=5$ and $\beta=15$. All tokenizers share BART-Base [lewis2020bart] and the same three training stages: semantic content alignment with 35,689,588 examples, co-occurrence synchronization with 54,459,755 examples, and user personalization modeling with 45,916,427 examples. Training uses batch size 512 and learning rate $5\times10^{-5}$; the three stages run for 4, 3, and 6 epochs, respectively.

Following OneSearch, we construct separate Click and Order test sets from search logs, each containing 30,000 query--item pairs with the corresponding observed behavior. Beam search returns 128 SIDs. For each SID, mapped items are ranked by availability and a composite score derived from historical click-through rate, conversion rate, click count, and order count, and the top five items are retained. The resulting item lists are expanded in beam order, stably deduplicated, and truncated to 50 items. We report HitRate and MRR under the cutoff defined in Section [5.1](#sec:experimental-setup){reference-type="ref" reference="sec:experimental-setup"}.

## Baseline Configurations

The public and three-level industrial comparisons include RQ-VAE, R3-VAE, RQ-KMeans, RQ-GMM, PQ-KMeans, and OPQ-KMeans. In the five-level industrial comparison, RQ-OPQ uses two RQ-KMeans levels, a balanced K-Means third level, and two OPQ suffix tokens. ResKmeansFSQ uses three RQ-KMeans levels and maps its L3 residual with a joint 12-bit FSQ code split into two 64-way suffix tokens. PRQ-OPQ replaces the first two RQ-KMeans levels of RQ-OPQ with PRQ-KMeans while retaining its balanced third-level K-Means and two OPQ suffix tokens.

For a fair comparison, each tokenizer uses its prescribed fitting or training schedule. RQ-VAE and R3-VAE are trained for 20 epochs with batch size 4,096 and learning rate $5\times10^{-4}$. RQ-KMeans and PQ-KMeans use 25 clustering iterations, OPQ-KMeans uses 25 alternating rotation and clustering iterations, and RQ-GMM uses at most 30 EM iterations with variance floor $10^{-6}$. PRQ-KMeans uses 25 soft centroid-refinement iterations.

## Metrics and Reproducibility {#app:implementation}

Let $\mathcal{S}$ be the set of distinct full SIDs assigned to items and let $n(s)$ be the number of items assigned to $s\in\mathcal{S}$. The independent-code ratio is 
$$
\operatorname{ICR}
=
\frac{|\{s\in\mathcal{S}:n(s)=1\}|}{|\mathcal{S}|}.
$$
 Its denominator is the number of distinct SIDs rather than the number of items. For level $\ell$, let $\mathcal{P}_\ell$ be the set of occupied length-$\ell$ SID prefixes. Cumulative prefix utilization is 
$$
\operatorname{Util}_{\ell}
=
\frac{|\mathcal{P}_\ell|}
{\prod_{t=1}^{\ell}K_t}.
$$
 Used-prefix Gini is computed from the item frequencies of prefixes in $\mathcal{P}_\ell$ only. If $M_\ell=|\mathcal{P}_\ell|$ and $f_{(1)}\le\cdots\le f_{(M_\ell)}$ are their sorted item frequencies, then 
$$
\operatorname{Gini}_\ell
=
\frac{2\sum_{q=1}^{M_\ell}qf_{(q)}}
{M_\ell\sum_{q=1}^{M_\ell}f_{(q)}}
-\frac{M_\ell+1}{M_\ell}.
$$
 Unused prefixes are excluded, and a lower value indicates a more even distribution among the occupied prefixes. Table [\[tab:industry-main\]](#tab:industry-main){reference-type="ref" reference="tab:industry-main"} reports ICR and utilization as percentages. In the three-level block of Table [\[tab:industry-main\]](#tab:industry-main){reference-type="ref" reference="tab:industry-main"}, ICR uses the complete three-token SID. In the five-level block, ICR uses the complete five-token SID, while utilization and Gini report each tokenizer's L1--L3 prefix.

SID tokenizer fitting, SID encoding, and codebook analyses are conducted on a CPU server with two AMD EPYC 9654 processors (96 cores per socket) and 2.2 TB RAM. Downstream generative-retrieval training and evaluation are conducted on a separate server with eight NVIDIA H800 GPUs (80 GB HBM3 each) and two Intel Xeon Platinum 8558 processors (48 cores per socket).

# Additional Experimental Results {#app:additional-experiments}

This section follows the order of the main analysis. It first provides the carryover measurement and controlled-update details used in the motivation, then reports the complete public ablations, public-benchmark sensitivity results, and two qualitative case studies.

## Residual Carryover Analysis {#app:residual-geometry}

For the industrial RQ-KMeans tokenizer, we average the carryover ratio in Eq. [\[eq:kuaishou-parallel-fraction\]](#eq:kuaishou-parallel-fraction){reference-type="eqref" reference="eq:kuaishou-parallel-fraction"} over the full tokenizer-fitting population. After L2 normalization, the carryover ratio equals the absolute cosine between the next-level representation and the selected centroid. For two independent isotropic unit directions, the expected absolute cosine is 
$$
\mathbb E\!\left[|\mathbf u^\top\mathbf v|\right]
=
\frac{\Gamma(d/2)}
{\sqrt{\pi}\Gamma((d+1)/2)},
\qquad
\mathbf u,\mathbf v
\overset{\mathrm{i.i.d.}}{\sim}
\operatorname{Unif}(\mathbb S^{d-1}).
$$
 For $d=128$, this expectation is 7.07%, providing a dimensional scale for the values in Figure [2](#fig:carryover-retention-utilization){reference-type="ref" reference="fig:carryover-retention-utilization"}(a). Figure [2](#fig:carryover-retention-utilization){reference-type="ref" reference="fig:carryover-retention-utilization"}(a) reports $\bar m^{(\ell)}$ for the three levels.

The controlled update on the industrial dataset used in the main text can be written directly in terms of centroid subtraction and projection: let $\mathbf{c}_i=\mathbf{c}_{z_i^{(1)}}^{(1)}$, $\rho_i=\left\lVert \mathbf{c}_i \right\rVert_2$, $\hat{\mathbf{c}}_i=\mathbf{c}_i/\rho_i$, $\alpha_i=\mathbf{r}_i^{(1)\top}\hat{\mathbf{c}}_i$, and $\mathbf{u}_i=\mathbf{r}_i^{(1)}-\alpha_i\hat{\mathbf{c}}_i$. 
$$
\begin{aligned}
\mathbf{r}_i^{(2)}(\eta)
&=
\operatorname{norm}\!\left(
\mathbf{r}_i^{(1)}-
\left[
\eta\mathbf{c}_i
+
(1-\eta)
\frac{\mathbf{r}_i^{(1)\top}\mathbf{c}_i}
{\left\lVert \mathbf{c}_i \right\rVert_2^{2}}\mathbf{c}_i
\right]
\right)\\
&=
\operatorname{norm}\!\left(
\eta(\alpha_i-\rho_i)\hat{\mathbf{c}}_i+\mathbf{u}_i
\right).
\end{aligned}
$$
 The second equality follows from Eq. [\[eq:centroid-decomp\]](#eq:centroid-decomp){reference-type="eqref" reference="eq:centroid-decomp"} and shows that the operational update scales only the original carryover term before applying normalization. The L1 codebook and assignments remain fixed, and L2 is refitted for every value of $\eta$.

## Public Benchmark Ablations

Table [3](#tab:ablation-public){reference-type="ref" reference="tab:ablation-public"} reports the complete public results for the three ablations, consistent with the main-text ablation findings.

+---------------------------------+---------------------------------------------+---------------------------------------------+---------------------------------------------+---------------------------------------------+
|                                 | Sports                                      | Toys                                        | Clothing                                    | LastFM                                      |
+:================================+=====================:+=====================:+=====================:+=====================:+=====================:+=====================:+=====================:+=====================:+
| 2-3(lr)4-5(lr)6-7(l)8-9 Variant | Recall               | NDCG                 | Recall               | NDCG                 | Recall               | NDCG                 | Recall               | NDCG                 |
+---------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| PRQ-KMeans                      | **0.0531**           | **0.0219**           | **0.0851**           | **0.0361**           | **0.0382**           | **0.0151**           | **0.0179**           | **0.0076**           |
+---------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| $-$ Global                      | 0.0505               | 0.0202               | [0.0830]{.underline} | [0.0359]{.underline} | 0.0370               | **0.0151**           | [0.0107]{.underline} | [0.0044]{.underline} |
+---------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| $-$ Soft                        | [0.0515]{.underline} | [0.0210]{.underline} | 0.0815               | 0.0350               | [0.0371]{.underline} | [0.0146]{.underline} | 0.0043               | 0.0017               |
+---------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| $-$ Projection                  | 0.0503               | 0.0201               | 0.0810               | 0.0345               | 0.0360               | 0.0141               | 0.0099               | [0.0044]{.underline} |
+---------------------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+

: Ablation study on the public benchmarks. {#tab:ablation-public}

## Public-Benchmark Hyperparameter Sensitivity {#app:sensitivity}

We also evaluate hyperparameter sensitivity on Sports, Toys, Clothing, and LastFM. Figure [9](#fig:public-hyperparameter-sensitivity){reference-type="ref" reference="fig:public-hyperparameter-sensitivity"} varies $k\in\{1,2,5,10\}$ at fixed $\beta=15$ and $\beta\in\{10,15,20,25\}$ at fixed $k=2$. For the neighborhood size, $k=2$ gives the best or tied-best Recall and NDCG on all four benchmarks, while increasing $k$ further provides no consistent gain. For the concentration parameter, $\beta=15$ performs best on Sports, Clothing, and LastFM, whereas $\beta=10$ performs best on Toys. Thus, the preferred concentration varies across datasets.

<figure id="fig:public-hyperparameter-sensitivity" data-latex-placement="H">
<embed src="public_hyperparameter_sensitivity.pdf" />
<figcaption>Hyperparameter sensitivity on the public benchmarks. Each dataset occupies one panel. The left segment varies Top-<span class="math inline">\(k\)</span> with <span class="math inline">\(\beta=15\)</span>, and the right segment varies weight concentration with <span class="math inline">\(k=2\)</span>. Recall and NDCG follow the definitions in Section <a href="#sec:experimental-setup" data-reference-type="ref" data-reference="sec:experimental-setup">5.1</a>.</figcaption>
</figure>

## Qualitative Case Studies {#app:qualitative-prefix}

Tables [4](#tab:full-sid-collision-case){reference-type="ref" reference="tab:full-sid-collision-case"} and [5](#tab:weak-intent-case){reference-type="ref" reference="tab:weak-intent-case"} examine two aspects of hierarchical SID organization. The collision case follows one fixed item group through the two tokenizers, and the weak-intent case compares the prefix neighborhoods associated with the same query.

For the collision case, we select a 12-item Kitty-themed slippers group using a fixed SID-structure criterion. The group shares one RQ-KMeans full SID. PRQ-KMeans retains one common level-1 prefix, separates the items into two level-2 prefixes, and produces three full SIDs with four items each. Table [4](#tab:full-sid-collision-case){reference-type="ref" reference="tab:full-sid-collision-case"} summarizes the keywords associated with the resulting PRQ-KMeans branches.

  -------- ---- ------- ---------------------------------
                        
  branch   L2    Items  Keywords
  A        A       4    Outdoor; dormitory; shower.
  B        B       4    Indoor; soft-soled.
  C        A       4    Bathroom; travel; home/outdoor.
  -------- ---- ------- ---------------------------------

  : Keyword summaries for the selected 12-item collision group under PRQ-KMeans. Branch labels are anonymized. {#tab:full-sid-collision-case}

For the pre-specified query translated as "hotel," we identify the level-2 prefix assigned by each tokenizer and inspect the catalog items that share this prefix. The RQ-KMeans prefix contains 22 items and 14 distinct level-3 branches, while the PRQ-KMeans prefix contains 100 items and 29 branches. The latter neighborhood includes observed hotel-related contexts such as entrances, bathrooms, corridors, and commercial installations.

  ------------- ----- ----
  Method              
  L2 prefix           
  L3 branches         
  RQ-KMeans        22   14
  PRQ-KMeans      100   29
  ------------- ----- ----

  : Prefix-neighborhood statistics for the weak-intent query translated as "hotel." {#tab:weak-intent-case}

[^1]: Equal contribution.

[^2]: Equal contribution.

[^3]: Corresponding author.
