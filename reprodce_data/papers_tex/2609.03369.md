
Generative Recommendation, Semantic IDs, Hyperbolic Representation

# Introduction {#section: intro}

In today's data‑saturated digital world, recommender systems (RS) play a crucial role in alleviating information overload by delivering personalized and relevant content, which streamlines users' decision-making and boosts service efficiency. Since user preferences dynamically evolve over time, sequential recommendation has attracted significant attention for its ability to capture the temporal patterns in user behavior. Most state-of-the-art models are built on sequentially created interaction logs where each event is encoded by an item ID [kang2018self; @tang2018personalized]. To model these sequences, researchers have explored a wide range of deep learning architectures, such as GNNs [he2020lightgcn] and Transformers [sun2019bert4rec], and enriched the basic item‑ID signal with auxiliary content such as titles, descriptions, and categories. More recently, pre‑trained language models (PLMs) have been introduced to better exploit the textual semantics in item metadata, further improving recommendation performance [liu2023chatgpt; @chen2023graph; @wei2024llmrec].

<figure id="fig: gap between token" data-latex-placement="h">
<embed src="Figures/motivation_example.pdf" style="width:50.0%" />
<figcaption>An illustrative figure of long-tail distribution in item popularity and semantic tokens.</figcaption>
</figure>

The remarkable success of Large Language Models (LLMs) across diverse language tasks [achiam2023gpt; @touvron2023llama; @radford2019language; @wu2025bi] has inspired their application to RS by framing recommendation as a generation problem [geng2022recommendation; @bao2023tallrec]. However, a fundamental challenge persists: the semantic misalignment between the language representations that LLMs excel at processing and the collaborative filtering signals foundational to RS. Traditional recommenders model user behavior as sequences of discrete item IDs, while LLMs operate on textual tokens. This vocabulary mismatch hinders the effective use of LLMs for generating accurate recommendations. Although items often come with textual information through titles or descriptions, these texts often comprise tens to thousands of tokens, making it exceedingly difficult for LLMs to generate precise, real-world item recommendations without hallucination [sriramanan2024llm]. Conversely, using raw item IDs (e.g., '01234') leads to an unmanageably large, semantically meaningless vocabulary (e.g., \<012\>\<34\>) [geng2022recommendation], which fails to capture relationships among items. To bridge this gap, recent works have proposed specialized item-indexing mechanisms that construct item vocabularies and train LLMs to generate target items directly [rajput2023recommender; @zheng2024adapting]. A notable example is the Residual-Quantized Variational AutoEncoder (RQ-VAE) [zeghidour2021soundstream], a multi-level vector quantizer that recursively quantizes the residual vectors, from coarse to fine, to generate a set of codewords, producing item indices that capture the hierarchical structure of items. However, these methods typically operate in Euclidean space, which struggles with the long-tail distribution prevalent in real-world recommendation data.

Large-scale recommendation datasets commonly exhibit a pronounced long‑tailed distribution [liu2024llm]: a small fraction of popular "head" items dominate user interactions, while a vast number of "tail" items reflect niche interests and emerging trends. Both of them are essential for a well‑rounded recommender system. Meanwhile, item semantics also follow the long-tailed distribution, as illustrated in Figure [1](<#fig: gap between token>){reference-type="ref" reference="fig: gap between token"}. With these two distributions sharing implicit correlations, popular items typically exhibit more generic semantic content, while rare items display greater semantic distinctiveness. However, traditional Euclidean methods disproportionately emphasize head items while neglecting tail items [yang2022hicf]. To better model this inherent imbalance, researchers have turned to hyperbolic space, whose exponentially expanding volume naturally accommodates the power-law structure of user-item interactions. Although hyperbolic recommendation models have shown promising empirical results [sun2021hgcf; @yang2022hicf], two key questions remain unsolved: *(1) How effective are hyperbolic models at generating item IDs?* and *(2) Do hyperbolic models outperform Euclidean approaches, especially for tail-items recommendation?*

To answer the above questions, we introduce Hyperbolic RQ-VAE (HypRQ-VAE), a novel framework that generates semantic IDs for items in hyperbolic space. Our goal is to leverage hyperbolic geometry's exponentially increased capacity and its inherent ability for modeling hierarchical structures to provide greater representational flexibility, particularly for rare semantic concepts. We conduct a comparative analysis between hyperbolic and Euclidean models, partitioning items into the top 20% "head" (H20) and bottom 80% "tail" (T80) based on the Pareto Principle [^1]. Our experiments reveal that hyperbolic models allocate substantially more representational capacity to tail items than Euclidean models (see Section [4.3](<#section:long-tailed distribution>){reference-type="ref" reference="section:long-tailed distribution"}). We argue that hyperbolic geometry, with its high representational capacity and its natural fit for hierarchical data, can yield richer and more discriminative representations for tail items than Euclidean embeddings. While prior research has incorporated various signals for item indexing, to the best of our knowledge, this is the first work to incorporate hyperbolic representation into the item indexing process for generative recommendation. Our main contributions are summarized as follows:

- **Problem.** We are the first to explore the problem of item indexing in the hyperbolic space for generative recommendation tasks, addressing the limitations of Euclidean geometry in capturing hierarchical item relationships.

- **Model.** We introduce HypRQ-VAE, a novel indexing framework that integrates rich item semantics with a hyperbolic geometry naturally suited to the long‑tailed distribution characteristic of recommender systems.

- **Evaluation.** We conduct extensive experiments on three widely adopted datasets (Instruments, Arts from the Amazon, and MovieLens) with standard sequential models and competing indexing strategies, demonstrating the effectiveness of our approach, especially on tail items. Our in-depth analysis highlights how hyperbolic representations contribute to these improvements.

# Preliminaries

<figure id="fig: log and exp mapping" data-latex-placement="t">
<embed src="Figures/pball.pdf" style="width:31.0%" />
<figcaption>Illustration of the Poincaré ball model and its associated exponential and logarithmic maps.</figcaption>
</figure>

**Riemannian Geometry.** A $d$-dimensional Riemannian manifold $\mathcal{M}$, denoted as $(\mathcal{M}, \mathfrak{g})$, is a topological space equipped with a metric tensor $\mathfrak{g}$ [do1992riemannian]. At any point $\mathbf{x}$ in $\mathcal{M}$, the manifold can be locally approximated by a local linear space called the tangent space $\mathcal{T}_{\mathbf{x}}\mathcal{M}$, which is isometric to $\mathbb{R}^d$. The geodesic represents the shortest path between two points on the manifold [alexander1981geodesics], and its length defines the induced distance $d_\mathcal{M}$. Notably, in hyperbolic space, the hyperbolic distance to the origin (HDO) serves as the induced hyperbolic norm. The exponential map $\exp_{\mathbf{x}}$ projects tangent vectors onto the manifold, and its reverse function, the logarithmic map $\log_{\mathbf{x}}$, returns points to the tangent space. Furthermore, parallel transport $P_{\mathbf{x} \rightarrow \mathbf{y}}$ enables the transportation of geometric data from $\mathbf{x}$ to $\mathbf{y}$ along the unique geodesics while preserving the metric tensor $\mathfrak{g}$.

**Hyperbolic Space.** Hyperbolic space refers to a Riemannian manifold with a constant negative curvature, and its coordinates can be represented using various isometric models [cannon1997hyperbolic; @ramsay2013introduction]. In the domain of machine learning and deep learning, the Poincaré ball model has emerged as a particularly valuable framework, offering unique advantages for embedding hierarchical structures and complex relational data in a bounded continuous space [nickel2017poincare; @tifrea2018poincar; @balazevic2019multi; @yang2023hyperbolic]. A $d$-dimensional Poincaré ball model with a constant negative curvature $\kappa (\kappa <0)$ is defined as a Riemannian manifold $(\mathbb{P}_\kappa^d, \mathfrak{g}^\kappa)$, where $\mathbb{P}_\kappa^{d} = \{x \in \mathbb{R}^d | \lVert\mathbf{x}\rVert^2 < -\frac{1}{\kappa}\}$ and its metric tensor $\mathfrak{g}^\kappa = (\lambda_\mathbf{x}^\kappa)^2\mathbf{I}_d$ and $\mathbf{I}_d$ is $d$-dimensional identity matrix. Here, $\mathbb{P}_\kappa^d$ is an $d$-dimensional open ball of radius $(-\kappa)^{-\frac{1}{2}}$, and $\lambda_\mathbf{x}^\kappa = 2(1+\kappa||\mathbf{x}||^2)^{-1}$ is the conformal factor. This induces the inner product $\langle \mathbf{p}, \mathbf{q}\rangle_\mathbf{x}^\kappa=(\lambda_{\mathbf{x}}^{\kappa})^2\langle\mathbf{p}, \mathbf{q}\rangle$ and norm $||\mathbf{p}||_{\mathbf{x}}^{\kappa} = \lambda_{\mathbf{x}}^{\kappa}||\mathbf{p}||$ for $\mathbf{p}, \mathbf{q} \in \mathcal{T}_\mathbf{x}\mathbb{P}_{\kappa}^{d}$. The exponential and logarithmic maps, $\exp_{\mathbf{x}}^{\kappa}$ and $\log_{\mathbf{x}}^{\kappa}$, are defined below.

<figure id="fig: hyperbolic RQ-VAE" data-latex-placement="t">
<embed src="Figures/HypeRQ-VAE-raw.pdf" />
<figcaption>HypRQ-VAE: The figure depicts the encoding process for an item. An item embedding <span class="math inline">\(\mathbf{x}\)</span> is passed through a DNN encoder to obtain a latent vector <span class="math inline">\(z_e\)</span>. This vector is then projected into hyperbolic space via an exponential map to produce <span class="math inline">\(z_h\)</span>, which serves as the initial residual <span class="math inline">\(r_0\)</span> (purple bar). This residual is then processed sequentially through multiple quantization levels. At each level <span class="math inline">\(i\)</span>, the quantizer identifies the nearest code vector <span class="math inline">\(e_{c_i}^{l_i}\)</span> from its codebook and computes the next residual <span class="math inline">\(r_{i+1}= r_i \ominus_{\kappa} e_{c_i}^{l_i}\)</span> using Möbius subtraction. For instance, at the first level, the code vector <span class="math inline">\(e_{c_1}^{l_1}\)</span> (blue bar) is selected, and at the second level, <span class="math inline">\(e_{c_2}^{l_2}\)</span> (green bar) is chosen. The final semantic code is the sequence of indices of these selected vectors, exemplified by <span class="math inline">\((1, 3, 2, 9)\)</span>.</figcaption>
</figure>

**Exponential and Logarithmic Map.** This framework defines several operations, including Möbius addition $\oplus_{\kappa}$, distance between points on the manifold $d_{\kappa}(\mathbf{x}, \mathbf{y})$, exponential and logarithmic maps. Given their relevance to our work, we present the definitions of the exponential and logarithmic maps below. These operations are defined within the Riemannian manifold framework, specifically considering the Poincaré ball model $\mathbb{P}_{\kappa}^{d}$: 
$$
\begin{aligned}
\mathbf{p} \oplus_{\kappa} \mathbf{q} &= \frac{(1-2\kappa \langle \mathbf{p},\mathbf{q} \rangle-\kappa ||\mathbf{q}||^2)\mathbf{p} + (1+\kappa ||\mathbf{p}||^2)\mathbf{q}}{1-2\kappa \langle \mathbf{p},\mathbf{q} \rangle+{\kappa}^2||\mathbf{p}||^2||\mathbf{q}||^2}, \\
\exp_{\mathbf{x}}^{\kappa}(\mathbf{v})&=x \oplus_{\kappa} (\text{tanh}(\sqrt{-\kappa}\frac{\lambda_{\mathbf{x}}^{\kappa}||\mathbf{v}||}{2})\frac{\mathbf{v}}{\sqrt{-\kappa}||\mathbf{v}||}),\\
\log_{\mathbf{x}}^{\kappa}(\mathbf{v})&=\frac{2}{\sqrt{-\kappa}\lambda_{\mathbf{x}}^{\kappa}} (\text{tanh}^{-1}(\sqrt{-\kappa}||-\mathbf{x}\oplus_{\kappa} \mathbf{v}||)\frac{-\mathbf{x}\oplus_{\kappa}\mathbf{v}}{||-\mathbf{x}\oplus_{\kappa}\mathbf{v}||}),
\end{aligned}
$$
 The induced Möbius subtraction $\ominus_{\kappa}$ is given by $\mathbf{p} \ominus_{\kappa} \mathbf{q} = \mathbf{p} \oplus_{\kappa} (-\mathbf{q})$. And the exponential and logarithmic maps enable transitions between the tangent space and the hyperbolic space (as shown in Figure [2](<#fig: log and exp mapping>){reference-type="ref" reference="fig: log and exp mapping"}).

# Methodology

In this section, we provide a detailed description of our proposed HypRQ-VAE framework. We begin with a high-level overview of the architectural pipeline before detailing the two primary stages of our methodology: (1) semantic ID generation via hyperbolic residual quantization, and (2) a generative recommender that leverages these structured identifiers to bridge the gap between language modeling and recommender systems. By situating the indexing process within a hyperbolic manifold, our approach specifically addresses the representational challenges inherent in long-tail data distributions.

## Overview of the Approach

In Section [1](<#section: intro>){reference-type="ref" reference="section: intro"}, we discussed a key limitation of using LLMs for recommendation: the mismatch between the textual semantics captured by LLMs and the collaborative semantics essential for effective recommendation. To address this fundamental limitation, we propose a two-stage strategy that enhances semantic integration.

**Generation of Semantic IDs.** We use hyperbolic RQ-VAE to compress the textual embedding of each item into several learned discrete IDs. Specifically, we project the representation of items from tangent space into hyperbolic space via exponential and logarithmic maps, enabling the learned item indices to better capture similarities between the textual semantics of items while providing unique indexing representations for specific items. Furthermore, hyperbolic geometry's exponential volume growth and natural support for hierarchical structure further boost representational capacity, especially for long-tail items, which tend to receive less attention in conventional Euclidean models.

**Generative Recommender with Semantic IDs.** To bridge the semantic gap, we introduce a series of prompt instructions aligning textual semantics and collaborative semantics. By fine-tuning on sequences of semantic IDs, we integrate collaborative knowledge into the LLM's generative process, enabling it to make more effective recommendations.

<figure id="fig: transformer_arch" data-latex-placement="t!">
<embed src="Figures/transformer_arch.pdf" />
<figcaption>Overview of our Transformer decoder-based architecture for generative recommendation using semantic IDs. The figure shows the Supervised Fine-Tuning (SFT) stage. A causal attention mask ensures autoregressive learning by forcing the model to predict next token based only on preceding tokens.</figcaption>
</figure>

## Generation of Semantic IDs

A key challenge in adapting LLMs for recommendation is encoding items into a compact set of discrete tokens. We address this by generating a Semantic ID for each item in the hyperbolic space, a structured sequence of learned indices derived from its textual features. Our method is built upon RQ-VAE. We reformulate the quantization in hyperbolic space, whose geometric properties are better suited for modeling the hierarchical and long-tail nature of item data.

Our model first uses an encoder to map an item's embedding $\mathbf{x}$ into a Euclidean latent representation $z_e \in \mathbb{R}^d$. This vector is then projected onto the Poincaré ball $\mathbb{P}^d_{\kappa}$ using the exponential map $\text{exp}_0^{\kappa}$, yielding the projected latent representation $z_h\in \mathbb{P}^d_{\kappa}$. This vector $z_h$ serves as the initial residual, $r_0$, for the quantization process. At each quantization level $l$, we have a codebook $\mathcal{C}^l = \{e^l_k\}_{k=1}^K$, where $K$ is the dimension of the codebook, and each code vector $e^l_k$ is a learnable cluster center. The residual quantization process is performed recursively within the hyperbolic space. At each level, we identify the index $c_i$ of the closest code vector and compute the residual for the next level, $r_{l+1}$, using Möbius subtraction: 
$$
c_i = \arg \min_{k} ||r_i \ominus_{\kappa} e_k^i||^2_2, \quad \quad r_{i+1} = r_i \ominus_{\kappa} e^i_{c_i}.
$$
 The final quantized representation $\hat{z_h}$ is constructed by aggregating the selected code vectors using Möbius addition: $\hat{z}_h = e_{c_1}^1 \oplus_{\kappa} \cdots \oplus_{\kappa} e_{c_L}^L$. This hyperbolic vector is then projected back to Euclidean space with the logarithmic map $\text{log}_0^{\kappa}$ before being passed to the decoder to reconstruct the original embedding $\hat{\mathbf{x}}$.

The model is trained by minimizing the loss function below, $\mathcal{L}_\text{RQ-VAE}$: 
$$
\begin{aligned}
\mathcal{L}_\text{RECON} &= ||\mathbf{x}- \hat{\mathbf{x}}||_2^2, \\
\mathcal{L}_\text{RQ} &= \sum_{i=1}^L ||\text{sg}[r_i]-e^i_{c_i}||^2_2 + \beta ||r_i-\text{sg}[e^i_{c_i}]||^2_2,\\
\mathcal{L}_\text{RQ-VAE} &= \mathcal{L}_\text{RECON} + \gamma \mathcal{L}_\text{RQ},
\end{aligned}
$$
 where $\mathcal{L}_\text{RECON}$ is the reconstruction loss and $\mathcal{L}_\text{RQ}$ is the quantization loss that optimizes the codebook embeddings. The term $\text{sg}[*]$ denotes the stop-gradient operator, while $\beta$ and $\gamma$ are weighting coefficients. The sequence of indices $(c_1, \cdots, c_{L})$ generated during quantization forms the core of the Semantic ID. As shown in Figure [3](<#fig: hyperbolic RQ-VAE>){reference-type="ref" reference="fig: hyperbolic RQ-VAE"}, an index sequence like (1, 3, 2, 9) is formatted into the semantic ID of this item as \<a_1\>\<b_3\>\<c_2\>\<d_9\>.

Unlike conventional vector quantization, RQ provides significantly larger representational capacity with a smaller codebook. Moreover, its coarse-to-fine quantization naturally produces a hierarchical item index, which aligns naturally with autoregressive generation. When extended to hyperbolic space, these benefits are amplified: the exponential expansion of hyperbolic space allows more expressive and hierarchically structured embedding, enhancing representation and understanding of the diverse items, including both head and long-tail items.

**Handling Collisions.** Compressing item content into discrete semantic IDs can cause collisions, where different items are mapped to the same tokens. Prior works mitigated this issue by appending auxiliary identifiers for conflicting items [rajput2023recommender; @hua2023index], which can introduce semantically unrelated information. Specifically, LC-Rec [zheng2024adapting] employs a uniform distribution constraint in the final layer to minimize item indexing conflicts, while LETTER [wang2024learnable] introduces regularizers to enhance code assignment diversity. However, these methods do not completely resolve collisions, especially when the number of colliding items exceeds the capacity of the last-level codebook or when semantically similar items are inherently difficult to distinguish.

To address this challenge, we utilize a systematic token reassignment methodology based on codebook proximity metrics. Given a set of $M$ colliding items, we construct a distance tensor $\mathbf{D} \in \mathbb{R}^{M \times L \times K}$, where each element $d_{k}^i \in \mathbf{D}$ represents the hyperbolic distance between the residual vector $r_i$ and code vector $e_{k}^i$ across all codebook levels. After sorting these distances along the code dimension to generate an index $\mathbf{I}$. We use a cascading assignment strategy starting from the last level. Each item is first assigned its nearest available token. When multiple items compete for the same token, the item with the smallest distance is assigned that token, while the others move to their next closest available choices. If the last level cannot provide unique tokens for all items, the same procedure is applied to the preceding level and repeated upward until every item receives a unique identifier.

## Generative Recommender with Semantic IDs

We formulate next-item prediction as a sequence-to-sequence generation task over semantic IDs. As illustrated in Figure [4](<#fig: transformer_arch>){reference-type="ref" reference="fig: transformer_arch"}, a HypRQ-VAE is first trained on the textual content of items in the user's to encode each item into a discrete, $l$-length Semantic ID $(c_{i,1}, \cdots, c_{i,l})$. A user's history is then represented as a chronologically ordered sequence of these IDs. This sequence is flattened into a single token stream: $(c_{1,1}, \cdots, c_{1,l}, c_{2,1}, \cdots, c_{2,l}, \cdots, c_{n,1}, \cdots, c_{n,l})$, and subsequently embedded within a prompt template to form the full input sequence (see the prompt template in Section [4](<#section: experiments>){reference-type="ref" reference="section: experiments"} for an example).

The model is trained autoregressively to generate the ID of the next item, $(c_{n+1,1}, \cdots, c_{n+1,l})$. We optimize the model by minimizing the negative log-likelihood of the target sequence: 
$$
\begin{aligned}
\mathcal{L}_\theta = -\sum_{j=1}^{|\mathbf{Y}|} \log {P_\theta}(\mathbf{Y}_j|\mathbf{Y}_{<j}, \mathbf{X}),
\end{aligned}
$$
 where $\theta$ demotes the model parameters, $\mathbf{X}$ is the input prompt containing historical item IDs, $\mathbf{Y}$ is the target item's ID sequence, and $\mathbf{Y}_{<j}$ are all tokens in the target sequence before the $j$-th token.

During inference, the goal is to generate the next item that best aligns with the user's preferences. The model autoregressively produces the sequence of semantic ID tokens: $\hat{\mathbf{Y}}_t = \arg \max_{v\in \mathcal{V}} P_\theta (v |\hat{\mathbf{Y}}_{<t}, \mathbf{X})$, where $\mathcal{V}$ is the vocabulary including all possible semantic ID tokens.

# Experiments {#section: experiments}

In this section, we conduct a comprehensive evaluation of HypRQ-VAE for generative recommendation. We first describe the experimental setup, including datasets, baselines, and implementation details. We then report the main results along with in-depth ablation studies and representational analyses that further examine the model's robustness and effectiveness, particularly for long-tail recommendation.

## Experimental Settings

[]{#tab: statistics label="tab: statistics"}

**Datasets.** We evaluate our model on three widely adopted real-world recommendation datasets: MovieLens [^2], and the Instruments and Arts from the Amazon [^3] dataset [ni2019justifying]. Each item includes both a title and a description; for MovieLens, we augment each movie with its plot overview from TMDB[^4] as the description of it. Following previous work [hou2022towards], we filter out users and items with fewer than five interactions, then order each user's remaining interactions chronologically to form behavior sequences. To align with baseline settings, we truncate all sequences to a maximum length of 20. The statistics of the dataset are in Table [\[tab: statistics\]](<#tab: statistics>){reference-type="ref" reference="tab: statistics"}, where H20 and T80 denote the average ratio of the head items and tail items appearing in the user's preference.

**Baselines.** We compare our method, HypRQ-VAE  with the following baseline methods, including standard sequential recommenders and LLM-based models: **MF** [rendle2012bpr] decomposes the user-item interactions into the user embeddings and the item embeddings in the latent space. **Caser** [tang2018personalized] employs convolutional neural networks to capture users' spatial and positional information. **SASRec** [kang2018self] employs self-attention mechanisms to capture long-term dependencies in user interaction history. **P5-TID** [hua2023index] uses the title of items as textual identifiers for the LLM-based generative recommender model. **P5-CID** [hua2023index] incorporates collaborative signals into the identifier for LLM-based generative recommender models through a spectral clustering tree derived from item co-appearance graphs. **TIGER** [rajput2023recommender] introduces codebook-based identifiers via RQ-VAE, which quantizes semantic information into code sequence for LLM-based generative recommendation. **LC-Rec** [zheng2024adapting] uses codebook-based identifiers and auxiliary alignment tasks to better utilize knowledge in LLMs by connecting generated code sequences with natural language. **LETTER** [wang2024learnable] integrates hierarchical semantics, collaborative signals, and code assignment diversity to conduct effective item tokenization for LLM-based generative recommendation.

**Implementation Details.** To ensure a fair and reproducible comparison, we adopt the default hyperparameters from the official implementations of all baseline models. Evaluation is conducted using the leave-one-out strategy, where we perform a full ranking over the entire item set and report Hit Rate (Hit@K) and NDCG@K for $K \in \{5, 10\}$. For all generative models, the beam size is 20 during inference. Following prior work  [zheng2024adapting; @wang2024learnable], we apply a Trie-based constrained decoding  [de2020autoregressive], which restricts the autoregressive generation to valid successor tokens. Our proposed method is trained in two phases, as detailed in the following configurations. In Stage 1 (Semantic ID Generation), we utilize item titles and descriptions as input to generate hierarchical IDs. This stage is optimized using Adam with a learning rate of $1\mathrm{e}{-3}$, employing a codebook architecture with $L=4$ layers and $K=256$ codes per layer. In Stage 2 (Generative Recommendation), we utilize a LLaMA2-7B backbone fine-tuned via LoRA ($r=8, \alpha=32, \text{dropout}=0.05$). This phase uses the AdamW optimizer with a learning rate of $1\mathrm{e}{-4}$ and a cosine schedule.

**Prompt Template.** Our approach follows an LLM-based generative framework, with next-item prediction as the primary training objective. Each instruction is personalized by combining a user's chronological interaction history, represented by the generated semantic IDs, with a natural-language prompt. To improve generalizability and robustness, we design a diverse set of prompt templates. One example is shown below: []{#prompt: example_prompt label="prompt: example_prompt"}

Prompt Template **Instruction:** The user has interacted with the following items in sequence: {Semantic IDs of interaction items}. Based on this interaction history, please predict the next item the user is most likely to engage with.\
**Response:** {Semantic ID of target item}

## Overall Performance

We first compare HypRQ-VAE against all baselines on three datasets, with the overall results reported in Table [\[tab:final_results\]](#tab:final_results){reference-type="ref" reference="tab:final_results"}. Several observations can be made. (1) Among LLM-based models with ID identifiers, P5-TID directly utilizes item titles as the identifier. Its relatively strongest performance on MovieLens suggests that longer token sequences may make accurate item prediction more challenging. (2) Models like P5-CID and LETTER benefit from incorporating collaborative signals, achieving strong performance on dense datasets such as MovieLens. (3) Our proposed HypRQ-VAE consistently outperforms all baselines in three datasets, highlighting the advantages of its underlying architecture. We attribute these gains to the exponentially expanding capacity of hyperbolic space, which provides greater representational flexibility for long-tail items than Euclidean embeddings and leads to improved overall recommendation performance.

<figure id="fig: comparison_h_t_ratio" data-latex-placement="t">
<img src="Figures/comparison_final_overlapped_6.png" />
<figcaption>Comparative performance of the RQ-VAE and HypRQ-VAE models regarding top-5 predictions across three datasets, highlighting each model’s tendency to recommend popular (head) or niche (tail) items when evaluated against ground truth preferences.</figcaption>
</figure>

## Analysis of Long-Tail Performance {#section:long-tailed distribution}

While hyperbolic models have shown promise, their specific advantages, especially for long-tail recommendation, remain underexplored. To address this, we investigate a critical question: *How does hyperbolic geometry specifically impact recommendation performance on head versus tail items?*

**Performance on Head vs. Tail Items.** To investigate the above question, we partition items in each dataset into head (top 20% most popular, H20) and tail (remaining 80%, T80) sets based on their popularity. We then compare the performance of HypRQ-VAE against its Euclidean counterpart, TIGER (RQ-VAE). The results in Table [\[tab:hyper_euclidean\]](#tab:hyper_euclidean){reference-type="ref" reference="tab:hyper_euclidean"} reveal a clear pattern: while HypRQ-VAE improves performance on head items, the most substantial gains are consistently observed on tail items. For example, on MovieLens, HypRQ-VAE improves Hit@10 by over +52.71% for tail items, a much larger margin than for head items (+14.09%).

Furthermore, as shown in Figure [5](<#fig: comparison_h_t_ratio>){reference-type="ref" reference="fig: comparison_h_t_ratio"}, we analyze the composition of the top-5 recommendation lists (More detailed results, including top-10 recommendations, can be found in the Appendix). The results show that HypRQ-VAE recommends a significantly higher proportion of tail items than the Euclidean model, regardless of whether the ground truth item belongs to the head or tail. This confirms that our model does not just improve metrics but actively promotes item diversity.

**Quantifying Representation Quality.** We hypothesize that these performance gains stem from the ability of hyperbolic space to better represent sparse, long-tail items during quantization. In Euclidean space, distant and sparse tail items are often treated as outliers, leading to poor representations during quantization. In contrast, Hyperbolic space's exponential expansion and tree-like structure naturally accommodate this sparsity, allowing clustering centers to meaningfully represent both dense popular items and sparse niche items by preserving their structural relationships and maintaining appropriate distance during the quantization process. This geometry naturally organizes items into an implicit hierarchy. Popular items liked by many (e.g., flowers and fruit) are positioned near the hyperbolic origin---the \"trunk\" of the tree. Conversely, niche items appreciated by specific groups---like a paintbrush for a painter or a guitar for a musician---are placed further out towards the boundary, resembling the \"branches\" [yang2022hicf].

To test this hypothesis, we introduce the Quantization Error (QE) to measure the distance between an item's original embedding and its assigned cluster center (codebook vector). We calculate the Average Quantization Error (AQE) for both H20 and T80 in both spaces. Detailed results are shown in Table [\[tab:quantization_error_delta\]](#tab:quantization_error_delta){reference-type="ref" reference="tab:quantization_error_delta"}. While the absolute AQE values are not directly comparable due to their distinct geometric properties, the relative difference within each space is highly informative. The results reveal distinct patterns in how head and tail items are represented across different spaces. In Euclidean space, head items consistently have a lower AQE compared to tail items, confirming they are better represented. However, the hyperbolic space demonstrates a more balanced representation: the disparity between head and tail items is substantially reduced in the Instruments and Arts datasets. Most notably, on MovieLens, tail items achieve a lower AQE than head items, aligning with the massive performance boost observed for tail items in Table [\[tab:hyper_euclidean\]](#tab:hyper_euclidean){reference-type="ref" reference="tab:hyper_euclidean"}. This provides strong quantitative evidence that hyperbolic geometry leads to a more balanced and effective representation for both popular and niche items.

\@l S\[table-format=4.0\] S\[table-format=5.0\] S\[table-format=1.5\] S\[table-format=1.5\] S\[table-format=-1.2\] S\[table-format=1.5\] S\[table-format=1.5\] S\[table-format=1.2\] S\[table-format=1.2\] @ & & & &\
(lr)2-3 (lr)4-6 (lr)7-9 & & & & & & & & &\
Movie Lens & 551 & 2200 & 0.02564 & 0.02568 & -0.16 & 0.00109 & 0.00104 & 4.81 & 4.97\
Instruments & 1985 & 7937 & 0.02291 & 0.02367 & -3.32 & 0.00192 & 0.00193 & -0.52 & 2.80\
Arts & 4192 & 16764 & 0.02178 & 0.02276 & -4.50 & 0.00133 & 0.00134 & -0.75 & 3.75\

<figure id="fig: ablation-study" data-latex-placement="h">

<figcaption>Hyperparameters analysis of HypRQ-VAE on MovieLens.</figcaption>
</figure>

## Ablation Study

**Length of Semantic IDs.** We conducted an ablation study by varying the length $L$ of the semantic IDs from 3 to 8 (see Figure [6](<#fig: ablation-study>){reference-type="ref" reference="fig: ablation-study"}). We can notice that performance rises steadily as $L$ increases from 3 to 6, indicating that shorter identifiers may fail to encode sufficient fine-grained details, thus limiting their expressiveness. However, further increasing $L$ from 6 to 8 results in a performance decline. This is a plausible outcome of error accumulation inherent in autoregressive generation, as the task of accurately generating a longer sequence of codes is inherently more challenging than generating a shorter one, thus affecting the overall item prediction accuracy.

**Codebook Dimension.** We explored the effect of codebook dimension $K$ on the performance of HypRQ-VAE by testing values of 64, 128, 256, and 512, as shown in Figure [6](<#fig: ablation-study>){reference-type="ref" reference="fig: ablation-study"}. The results suggest that a gradual increase in $K$ generally leads to improved performance. The lower performance observed with smaller codebooks may be attributed to insufficient code diversity, limiting the model's capacity to differentiate items effectively. However, excessively large codebooks can lead to a decline in performance, potentially due to increased sensitivity to noise in the item's semantic information, which can result in overfitting on less meaningful aspects.

# Related Work

**Generative Recommendation.** Large Language Models (LLMs) enable generative recommendation by framing it as a sequence-to-sequence task. A key challenge is item indexing, which maps items into discrete tokens that LLMs can process. Existing approaches mainly use ID identifiers [hua2023index], textual identifiers [tan2024idgenrec], or codebook-based identifiers [rajput2023recommender]. ID-based methods, such as SemID and CID [hua2023index], construct hierarchical structures from item semantics or co-occurrence graphs, but their fixed architectures may struggle to capture nuanced item relationships [wu2022towards] and adapt to cold-start items or evolving catalogs. Textual identifiers use metadata such as titles and descriptions but produce long sequences and are prone to hallucination. Codebook-based methods instead learn discrete codes through multi-level vector quantization. TIGER [rajput2023recommender] uses RQ-VAE to quantize semantic vectors, LC-Rec [zheng2024adapting] applies Sinkhorn--Knopp to promote uniform code assignment, and LETTER [wang2024learnable] introduces regularization to improve code diversity and incorporate collaborative signals. OneRec [zhou2025onerec; @zhou2025onerec-v2] generates hierarchical semantic IDs via RQ-KMeans, an iterative clustering algorithm that decomposes item embeddings into coarse-to-fine discrete tokens by performing balanced K-Means clustering on the residuals of each preceding layer. Building on multi-modal integration, MQL4GRecc [zhai2025multimodal] and MMQ [xu2025mmq] map information from diverse modalities into a unified latent language to facilitate knowledge transfer. Finally, to address the latency bottlenecks of autoregressive decoding, RPG [hou2025generating] produces unordered, long semantic IDs, enabling the model to predict all tokens in parallel. Despite these advancements, existing codebook methods operate almost exclusively in Euclidean space, which struggles to model the hierarchical \"power-law\" structure inherent in recommendation data. In Euclidean manifolds, the limited representational capacity often leads to collisions and poor performance for long-tail items. In this work, we propose HypRQ-VAE  a novel framework that generates semantic IDs within a hyperbolic manifold. By leveraging the exponential volume expansion of hyperbolic space, our model provides superior representational fidelity for niche items and naturally aligns with the hierarchical nature of item semantics.

**Hyperbolic Learning.** Growing evidence shows that many real-world datasets exhibit non-Euclidean structure and benefit from hyperbolic representations [ganea2018hyperbolic; @shimizu2020hyperbolic]. Early work applied Poincaré embeddings to capture hierarchical relationships in complex networks [nickel2017poincare; @tifrea2018poincar; @balazevic2019multi]. More recently, hyperbolic geometry has been incorporated into advanced deep architectures, such as the recurrent neural network [he2024lorentzian], attention network [gulcehre2018hyperbolic], and graph neural network [chami2019hyperbolic] to exploit its ability to model hierarchy and hierarchy-like structure. In recommender systems, hyperbolic approaches such as HGCF [sun2021hgcf] and HICF [yang2022hicf] have demonstrated superior preference modeling over Euclidean baselines. In contrast to these studies, which focus on traditional collaborative filtering, our work is the first to integrate hyperbolic embeddings into the generation of semantic IDs, opening new avenues for hyperbolic-driven generative recommendation.

# Conclusion

In this paper, we proposed HypRQ-VAE, the first framework to integrate hyperbolic geometry into residual quantized variational autoencoders for item indexing in generative recommender systems. By leveraging the exponentially expanding capacity of hyperbolic space, HypRQ-VAEbetter captures hierarchical item structure and improves the representation of long-tail items. Experiments on multiple benchmark datasets show that HypRQ-VAEconsistently outperforms Euclidean-based methods, with particularly strong gains on long-tail recommendation. Further analysis attributes these improvements to more balanced and effective quantization of both head and tail items in hyperbolic space. Overall, this work demonstrates the effectiveness of hyperbolic geometry for generative recommendation and highlights its potential for more expressive and manifold-aware item indexing..

# Acknowledgements {#acknowledgements .unnumbered}

We thank the anonymous reviewers for their constructive comments. This work is supported by the National Science Foundation under Award No. 2339989, No. 2449769 and No. 2406439, DARPA under contract No. HR00112490370 and No. HR001124S0013, U.S. Department of Homeland Security under Grant Award No. 17STCIN00001-08-00,  Amazon-Virginia Tech Initiative for Efficient and Robust Machine Learning, Amazon AWS, Google, Cisco, 4-VA, Commonwealth Cyber Initiative, National Surface Transportation Safety Center for Excellence, and Virginia Tech. The views and conclusions are those of the authors and should not be interpreted as representing the official policies of the funding agencies or the government.

+-------------+------------+--------------+--------------+--------------+--------------+
| **Dataset** | **Method** | $GT_H$-$R_H$ | $GT_H$-$R_T$ | $GT_T$-$R_H$ | $GT_T$-$R_T$ |
+:============+:===========+:============:+:============:+:============:+:============:+
| *Top-5 Predictions*                                                                  |
+-------------+------------+--------------+--------------+--------------+--------------+
| MovieLens   | RQ-VAE     | 88.32%       | 11.67%       | 79.48%       | 20.51%       |
|             +------------+--------------+--------------+--------------+--------------+
|             | HypRQ-VAE  | 81.88%       | 18.09%       | 69.43%       | 30.57%       |
+-------------+------------+--------------+--------------+--------------+--------------+
| Instruments | RQ-VAE     | 91.21%       | 8.79%        | 88.15%       | 11.85%       |
|             +------------+--------------+--------------+--------------+--------------+
|             | HypRQ-VAE  | 86.18%       | 13.82%       | 82.82%       | 17.18%       |
+-------------+------------+--------------+--------------+--------------+--------------+
| Arts        | RQ-VAE     | 89.29%       | 10.71%       | 87.41%       | 12.59%       |
|             +------------+--------------+--------------+--------------+--------------+
|             | HypRQ-VAE  | 83.03%       | 16.97%       | 79.53%       | 20.47%       |
+-------------+------------+--------------+--------------+--------------+--------------+
| *Top-10 Predictions*                                                                 |
+-------------+------------+--------------+--------------+--------------+--------------+
| MovieLens   | RQ-VAE     | 86.26%       | 13.73%       | 77.82%       | 22.17%       |
|             +------------+--------------+--------------+--------------+--------------+
|             | HypRQ-VAE  | 79.32%       | 20.65%       | 67.23%       | 32.75%       |
+-------------+------------+--------------+--------------+--------------+--------------+
| Instruments | RQ-VAE     | 88.65%       | 11.35%       | 85.24%       | 14.76%       |
|             +------------+--------------+--------------+--------------+--------------+
|             | HypRQ-VAE  | 83.88%       | 16.12%       | 80.14%       | 19.86%       |
+-------------+------------+--------------+--------------+--------------+--------------+
| Arts        | RQ-VAE     | 86.34%       | 13.66%       | 84.39%       | 15.61%       |
|             +------------+--------------+--------------+--------------+--------------+
|             | HypRQ-VAE  | 79.96%       | 20.04%       | 76.68%       | 23.32%       |
+-------------+------------+--------------+--------------+--------------+--------------+

: Head/tail composition (%) of top-$k$ recommendations. {#tab:topk-predictions}

**Performance Analysis on Head vs. Tail Items.** Table [1](#tab:topk-predictions){reference-type="ref" reference="tab:topk-predictions"} compares the proportions of head and tailitems in the top-$k$ recommendations, where $GT_H$/$GT_T$ denotes a head/tail ground-truth item and $R_H$/$R_T$ denotes the proportion of H20/T80 items in the predicted list.

The results consistently show that the HypRQ-VAE model predicts a higher proportion of tail items compared to the standard RQ-VAE. This is evident across all three datasets and for both top-5 and top-10 predictions, regardless of whether the ground truth item is a head or tail item. When the ground truth is a head item ($GT_{H}$), RQ-VAE's predictions are heavily skewed towards other head items, exhibiting a high $R_{H}$. In contrast, HypRQ-VAE demonstrates a lower $R_{H}$ and a higher $R_{T}$ in its predictions compared to RQ-VAE. This indicates that HypRQ-VAE is more effective at incorporating a mix of tail items. When the ground truth is a tail item ($GT_{T}$), the difference is even more pronounced. HypRQ-VAE significantly increases the proportion of tail items in its predictions, with its $R_{T}$ values being substantially higher than those of RQ-VAE. This demonstrates HypRQ-VAE's enhanced ability to recommend less popular, long-tail items, which is particularly beneficial for long-tail recommendation scenarios.

<figure id="fig_codebook_distribution" data-latex-placement="H">
<p><img src="Figures/Tiger_color_font.png" alt="image" /> <img src="Figures/LC-Rec_color_font.png" alt="image" /></p>
<p><img src="Figures/Letter_color_font.png" alt="image" /> <img src="Figures/Hyp-kmeans_color_font.png" alt="image" /></p>
<figcaption>Code paths across codebook layers on MovieLens for TIGER (top left), LC-Rec (top right), LETTER (bottom left), and HypRQ-VAE (bottom right). HypRQ-VAE achieves a more balanced token distribution across layers without additional regularization.</figcaption>
</figure>

**Visualization of Codebook Utilization.** We further visualize the code path across codebook layers for different methods. The number of nodes for each layer matches the size of the corresponding codebook, and the node size reflects the degree of the respective token. The results are shown in Figure [7](#fig_codebook_distribution){reference-type="ref" reference="fig_codebook_distribution"}, and we can notice that: When compared to TIGER, LC-Rec shows a more uniformly distributed token assignment in its last layer, and LETTER achieves a more balanced distribution across its last three layers. Notably, HypRQ-VAE  as a hyperbolic adaptation of RQ-VAE, achieves a remarkably even token distribution without the need for additional regularizers or constraints.

<figure id="fig_uniform_distribution" data-latex-placement="H">
<img src="Figures/Hyp_color_font.png" />
<figcaption>Code distribution of HypRQ-VAE under uniform initialization.</figcaption>
</figure>

Moreover, we investigated different initialization strategies and discovered an interesting phenomenon: when employing uniform distribution initialization, the code identifiers for each layer exhibited a distinctive distribution pattern (as shown in Figure [8](#fig_uniform_distribution){reference-type="ref" reference="fig_uniform_distribution"}). Furthermore, as the number of layers increased, additional representational space became necessary to differentiate increasingly granular levels of information. This observation suggests a promising direction for future work, specifically, the adaptive adjustment of dimensional capacity at each layer to optimize spatial utilization throughout the network architecture. Specifically, the previous layers might focus on broad semantic categories, requiring less space, while subsequent layers refine these into finer levels of information, demanding increased dimensionality. An adaptive approach could dynamically allocate resources, potentially leading to more compact and efficient representations.

[^1]: <https://en.wikipedia.org/wiki/Pareto_principle>

[^2]: <https://movielens.org/>

[^3]: <https://jmcauley.ucsd.edu/data/amazon/>

[^4]: <https://www.themoviedb.org/>
