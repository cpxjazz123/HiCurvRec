# Introduction

Recommender systems are a central component of modern information platforms, enabling personalized ranking and retrieval in e-commerce, streaming media, and social feeds [10.1145/2843948; @wang2025solving; @hui2025matcha]. Traditional recommendation methods [5197422; @he2017neural; @sun2019bert4rec; @geng2022recommendation] learn latent representations from observed user--item interactions. These models are effective for frequently interacted (head) items because they are able to memorize fine-grained co-occurrence structure. However, they exhibit systematic degradation on long-tail and cold-start items, where interaction data is sparse [zhang2021model; @liu2023diffusion]. This reflects an inherent memorization bias: collaborative filtering captures relational specificity but lacks semantic generalization. Semantic-ID based Generative recommendation [rajput2023recommender; @wang2024learnable] has recently emerged as a compelling alternative paradigm. Rather than treating recommendation as score prediction over fixed item IDs, generative recommenders map items into discrete semantic tokens using vector quantization or learned codebooks, and then train an autoregressive model to generate future items in sequence. This formulation offers several advantages. It unifies recommendation with sequence generation, making it compatible with large language models and multilingual or multimodal supervision. It also supports better generalization to unseen items, since tokenization can draw on textual, visual, or metadata semantics rather than relying solely on collaborative history [lv2024semantic].

Despite these benefits, current generative recommenders suffer from two fundamental limitations that prevent them from fully replacing traditional CF systems in practice. The first limitation is representation entanglement [shirkavand2025catalog; @fang2025hid]. Most existing approaches adopt a single, shared codebook for all items, and attempt to embed both semantic content information and collaborative interaction information into the same quantized space. This forces the model to compress heterogeneous factors of variation into a single representation. As a consequence, the learned item tokens are often neither semantically pure nor collaboration-accurate. The same codeword is expected to simultaneously reflect textual or visual meaning and encode high-order co-consumption structure. This coupling leads to interference. For head items, the semantic signal can dilute highly localized collaborative patterns. For tail items, the collaborative signal can dominate even when it is statistically unreliable, which harms cold-start behavior. In short, entanglement in a single codebook induces representational collapse: neither factor is modeled optimally [baykal2024edvae]. The second limitation is static capacity allocation [zhang2024towards]. Existing semantic identifier and unified ID-plus-semantic methods allocate a fixed representational budget to each item. Every item is assigned the same number and type of codebook tokens, regardless of its popularity and data regime. This is in tension with the long-tailed nature of recommender data [klimashevskaia2024survey]. Head items have abundant interaction data and therefore benefit from high-capacity collaborative representations. Tail items, on the other hand, lack interaction support and rely more strongly on semantic evidence such as text descriptions, visual attributes, or structured metadata. Treating these two classes of items identically wastes capacity in one regime and starves it in the other. In particular, it leads to overfitting on the head while under-representing the tail.

We view these two limitations as a more general problem in generative recommendation: adaptive capacity allocation. Given a fixed token budget per item, how should a system decide how much of that capacity to devote to collaborative specificity versus semantic generalization, and how can it avoid destructive interference between the two? To address these challenges, we propose **FlexCode**, a popularity-aware generative recommendation framework that explicitly disentangles collaborative and semantic channels and dynamically allocates representational capacity between them.

**FlexCode** introduces two separate codebooks: a collaborative codebook $\mathbf{C}_{\mathrm{CF}}$ that captures high-order interaction structure, and a semantic codebook $\mathbf{C}_{\mathrm{SEM}}$ that captures modality-grounded meaning. Our framework uses a lightweight mixture-of-experts (MoE) gating mechanism that conditions on item statistics such as popularity or interaction sparsity, and selects how much capacity to allocate to each codebook under a fixed overall token budget. Intuitively, head items are routed toward collaborative experts and receive more tokens from $\mathbf{C}_{\mathrm{CF}}$, while tail items are routed toward semantic experts and receive more tokens from $\mathbf{C}_{\mathrm{SEM}}$. In addition to disentangling representation sources and adapting capacity, **FlexCode** introduces two regularization objectives to ensure stability and coherence. Together, these components allow **FlexCode** to interpolate smoothly between collaborative-style and semantic-style item encodings, rather than forcing a hard dichotomy. Conceptually, this approach operationalizes the intuition that memorization and generalization are not mutually exclusive, but should be emphasized differently for different regions of the item distribution.

We evaluate **FlexCode** on both publicly available benchmarks and large-scale industrial datasets. Across all settings, our method outperforms Item-ID based, Semantic-ID and unified representation baselines on standard ranking metrics. Our main contributions are as follows:

- We identify two structural limitations of existing generative recommenders: representation entanglement in a single shared codebook and static capacity allocation that ignores item popularity and data sparsity. We formalize these limitations as instances of an adaptive capacity allocation problem.

- We propose **FlexCode**, a framework that factorizes item representations into a collaborative codebook and a semantic codebook, and uses a popularity-aware mixture-of-experts gate to allocate a fixed token budget between them on a per-item basis.

- We demonstrate consistent improvements over recent Semantic-ID and unified-ID baselines on both public and industrial datasets, and show that **FlexCode** yields better head--tail balance and superior robustness under tight token budgets.

<figure id="fig:main" data-latex-placement="h">
<img src="F/main.png" style="width:90.0%" />
<figcaption> Overview of the <strong>FlexCode</strong> framework for generative recommendation. Each item is encoded by a dual codebook with collaborative and semantic codebooks, aligned via a cross-codebook contrastive objective. A popularity-aware Mixture-of-Experts (MoE) router adaptively allocates the budget between codebooks, and an autoregressive Transformer is trained on the resulting sequences to generate items. </figcaption>
</figure>

# Background and Preliminaries

## Generative Recommendation Framework

Let $\mathcal{U}$ denote the set of users and $\mathcal{I}$ the set of items. For each user $u \in \mathcal{U}$, we observe an interaction sequence 
$$
\mathbf{s}_u = [i_1, i_2, \ldots, i_T],
$$
 where $i_t \in \mathcal{I}$ represents the $t$-th item interacted with by user $u$. The goal of recommendation is to predict the next item $i_{T+1}$ given the prefix sequence $\mathbf{s}_u$.

In *generative recommendation*, this problem is reformulated as a conditional sequence generation task. Each item $i_t$ is first mapped into one or more discrete tokens through a vector-quantized codebook, 
$$
\mathbf{z}_{i_t} = [z_{i_t}^1, z_{i_t}^2, \ldots, z_{i_t}^{L}],
$$
 where each $z_{i_t}^l \in \{1, \ldots, K\}$ indexes one entry in a learnable codebook $\mathbf{C} \in \mathbb{R}^{K \times d}$, $L$ is the number of tokens per item, and $d$ is the embedding dimension. An autoregressive model $p_\theta$ (e.g., a Transformer decoder) is then trained to maximize the likelihood of the item sequence in tokenized form: 
$$
\mathcal{L}_{\text{gen}} = - \sum_{u \in \mathcal{U}} \sum_{t=1}^{T} \log p_\theta(\mathbf{z}_{i_t} \mid \mathbf{z}_{i_{<t}}).
$$
 This formulation allows recommendation to be cast as a language modeling problem, enabling the use of large pre-trained generative models.

## Collaborative and Semantic Representations

Traditional collaborative filtering (CF) models learn an embedding matrix $\mathbf{E}_{\text{CF}} \in \mathbb{R}^{|\mathcal{I}| \times d}$ directly from user--item interactions. Given user embedding $\mathbf{e}_u$ and item embedding $\mathbf{e}_i$, the relevance score is typically computed as 
$$
r(u, i) = \mathbf{e}_u^\top \mathbf{e}_i,
$$
 and optimized with implicit feedback losses such as Bayesian Personalized Ranking (BPR).

By contrast, semantic encoders (e.g., textual or visual models) map content features $\mathbf{x}_i$ into a representation 
$$
\mathbf{e}_{\text{sem}}(i) = f_{\text{sem}}(\mathbf{x}_i),
$$
 capturing modality-derived meaning independent of user interactions. While semantic representations generalize better to cold-start items, they lack collaborative precision.

Generative recommenders based on semantic identifiers (Semantic-IDs) [rajput2023recommender] quantize these embeddings into discrete tokens via vector quantization: 
$$
\hat{z}_i = \arg\min_{k} \| \mathbf{e}_{\text{sem}}(i) - \mathbf{C}_k \|_2^2,
$$
 producing token indices that are used for sequence generation. However, existing methods employ a single codebook $\mathbf{C}$ for all items, mixing collaborative and semantic signals implicitly. This *uniform codebook assumption* limits representational flexibility and ignores item popularity heterogeneity.

## Problem Formulation: Capacity Allocation

Let $\mathbf{C}_{\text{CF}}$ and $\mathbf{C}_{\text{SEM}}$ denote the collaborative and semantic codebooks, respectively. Given a fixed total token budget $L$, we define a function 
$$
L_{\text{CF}}(i) + L_{\text{SEM}}(i) = L,
$$
 where $L_{\text{CF}}(i)$ and $L_{\text{SEM}}(i)$ determine how many tokens of item $i$ are drawn from each codebook. The objective of capacity allocation is to learn an adaptive mapping 
$$
g(i) = \sigma(w \cdot \log(\text{pop}(i)) + b),
$$
 where $\text{pop}(i)$ is the empirical popularity (interaction frequency) of item $i$, and $g(i) \in [0,1]$ determines the proportion of CF vs. semantic tokens. Accordingly, 
$$
L_{\text{CF}}(i) = \lfloor g(i) \cdot L \rfloor, \quad 
L_{\text{SEM}}(i) = L - L_{\text{CF}}(i).
$$
 For head items (high $\text{pop}(i)$), $g(i)$ approaches 1, allocating more CF tokens; for tail items, $g(i)$ decreases, emphasizing semantic tokens. This defines an *adaptive dual-codebook encoding* that allocates capacity according to item popularity.

The resulting generation objective combines both token sources: 
$$
\mathcal{L}_{\text{gen}}^{\text{dual}} = 
- \sum_{u \in \mathcal{U}} \sum_{t=1}^{T} 
\log p_\theta \!\left(
[\mathbf{z}^{\text{CF}}_{i_t}, \mathbf{z}^{\text{SEM}}_{i_t}]
\mid \mathbf{z}_{i_{<t}}
\right).
$$
 This formulation generalizes both pure CF-based tokenization (when $g(i)=1$) and pure semantic tokenization (when $g(i)=0$), and lays the foundation for the proposed *Dynamic Dual-Codebook Learning* framework.

# Methodology

In this section, we elaborate on the proposed **FlexCode** framework. Our methodology addresses the challenges of representation entanglement and static capacity allocation in existing generative recommendation systems by introducing a novel dual codebook architecture, popularity-aware token allocation, and a robust autoregressive generation scheme. The overall framework is depicted in Figure [1](#fig:main){reference-type="ref" reference="fig:main"}.

## Dual Codebook Construction

To address the representation entanglement issue, **FlexCode** introduces two specialized codebooks for each item: a Semantic Codebook (SC) for capturing modality-specific meaning and a Collaborative Codebook (CC) for encoding high-order interaction patterns.

### Semantic Codebook Learning (SCL)

The Semantic Codebook aims to distill the inherent meaning of an item from its associated textual and categorical metadata. For each item $i$, we first concatenate its descriptive attributes such as `brand`, `category`, `price`, and `title` into a unified text string. This string is then fed into a powerful pre-trained text embedding model to obtain a dense semantic embedding $\mathbf{e}_i^{\mathrm{sem}} \in \mathbb{R}^{d_{\mathrm{sem}}}$.

To convert these continuous semantic embeddings into a discrete codebook, we employ a Residual Quantization Variational Autoencoder (RQ-VAE) [lee2022autoregressive]. For each $\mathbf{e}_i^{\mathrm{sem}}$, the RQ-VAE encodes it into a sequence of $L_{\mathrm{sem}}$ discrete code vectors, denoted as $\mathbf{c}_i^{\mathrm{sem}} = [\mathbf{c}_{i,1}^{\mathrm{sem}}, \ldots, \mathbf{c}_{i,L_{\mathrm{sem}}}^{\mathrm{sem}}]$, where each $\mathbf{c}_{i,j}^{\mathrm{sem}}$ is an index to an entry in a shared semantic codebook $\mathcal{V}_{\mathrm{sem}}$. The total reconstruction loss for the semantic codebook is defined as: 
$$
\begin{aligned}
\mathcal{L}_{\mathrm{SCL}} 
&= \mathbb{E}_{\mathbf{e}_i^{\mathrm{sem}} \sim D_{\mathrm{sem}}}
\left[ \left\| \mathbf{e}_i^{\mathrm{sem}} - 
\operatorname{Decode}\!\left(\mathbf{c}_i^{\mathrm{sem}}\right) \right\|_2^2 \right]  \\
&\quad + \sum_{j=1}^{L_{\mathrm{sem}}}
\mathcal{L}_{\mathrm{vq}}\!\left(\mathbf{z}_{i,j-1}^{\mathrm{sem}},
\mathbf{q}_{i,j}^{\mathrm{sem}}\right)
\end{aligned}
$$
 where $\operatorname{Decode}(\cdot)$ reconstructs the embedding from its quantized representation, and $\mathcal{L}_{\mathrm{vq}}$ is the standard VQ-VAE loss. The output of this stage for item $i$ is its semantic codebook $\mathbf{C}_{i}^{\mathrm{SEM}}$.

### Collaborative Codebook Learning (CCL)

The Collaborative Codebook is designed to capture high-order co-purchase or co-view patterns. To obtain a rich collaborative embedding, we use a SASRec-like architecture [kang2018self] to derive a context-aware collaborative embedding $\mathbf{e}_i^{\mathrm{col}} \in \mathbb{R}^{d_{\mathrm{col}}}$ for each item $i$. Similar to the semantic codebook, we apply an RQ-VAE to discretize these collaborative embeddings into a sequence of $L_{\mathrm{col}}$ discrete code vectors, $\mathbf{c}_i^{\mathrm{col}}$, from a collaborative codebook $\mathcal{V}_{\mathrm{col}}$. The loss function $\mathcal{L}_{\mathrm{CCL}}$ is defined analogously to $\mathcal{L}_{\mathrm{SCL}}$: 
$$
\begin{aligned}
\mathcal{L}_{\mathrm{CCL}}
&= \mathbb{E}_{\mathbf{e}_i^{\mathrm{col}} \sim D_{\mathrm{col}}}
\left[ \left\| \mathbf{e}_i^{\mathrm{col}} -
\operatorname{Decode}\!\left(\mathbf{c}_i^{\mathrm{col}}\right) \right\|_2^2 \right]  \\
&\quad + \sum_{j=1}^{L_{\mathrm{col}}}
\mathcal{L}_{\mathrm{vq}}\!\left(\mathbf{z}_{i,j-1}^{\mathrm{col}},
\mathbf{q}_{i,j}^{\mathrm{col}}\right)
\end{aligned}
$$
 The output for item $i$ is its collaborative codebook $\mathbf{C}_{i}^{\mathrm{COL}}$.

## Cross-Codebook Alignment (CCA)

While the two codebooks capture different aspects of an item, they must not drift into unrelated representation spaces. To ensure coherence, we introduce a Cross-Codebook Alignment (CCA) objective. This objective operates on the *reconstructed* embeddings, $\tilde{\mathbf{e}}_i^{\mathrm{sem}} = \operatorname{Decode}(\mathbf{C}_i^{\mathrm{SEM}})$ and $\tilde{\mathbf{e}}_i^{\mathrm{col}} = \operatorname{Decode}(\mathbf{C}_i^{\mathrm{COL}})$. Aligning the reconstructed vectors ensures that the alignment loss acts on the information that is actually preserved by the codebooks, forcing them to learn quantized representations that are not only aligned but also decodable into a coherent shared space.

Let $P_{\mathrm{sem}}(\cdot)$ and $P_{\mathrm{col}}(\cdot)$ be projection heads that map these reconstructed embeddings into a shared latent space. The alignment loss $\mathcal{L}_{\mathrm{CCA}}$ is defined using an InfoNCE objective: 
$$
\resizebox{0.9\columnwidth}{!}{$
    \mathcal{L}_{\mathrm{CCA}} = - \log 
    \frac{
        \exp\left(\text{sim}(P_{\mathrm{sem}}(\tilde{\mathbf{e}}_i^{\mathrm{sem}}), P_{\mathrm{col}}(\tilde{\mathbf{e}}_i^{\mathrm{col}})) / \tau\right)
    }{
        \sum_{j \in \mathcal{I}} 
        \exp\left(\text{sim}(P_{\mathrm{sem}}(\tilde{\mathbf{e}}_i^{\mathrm{sem}}), P_{\mathrm{col}}(\tilde{\mathbf{e}}_j^{\mathrm{col}})) / \tau\right)
    }
$}
$$
 where $\text{sim}(\cdot, \cdot)$ is cosine similarity and $\tau$ is a temperature parameter. This loss pulls representations of the same item together while pushing others apart. Furthermore, this contrastive pressure serves as a powerful regularizer, encouraging more uniform usage of codebook entries and mitigating the common issue of codebook collapse in VQ-based models.

## Popularity-Aware Token Allocation (PATA) {#sec:pata}

To adaptively allocate a fixed token budget $L_{\mathrm{total}}$ between the codebooks, we introduce a lightweight Mixture-of-Experts (MoE) router. The goal is to allocate more collaborative capacity to popular (head) items and more semantic capacity to sparse (tail) items.

For each item $i$, we construct a feature vector $\mathbf{x}_i = [\log(1{+}f_i), \mathrm{age}_i, \mathrm{sparsity}_i, \mathrm{uncertainty}_i]$, where $f_i$ is the normalized interaction frequency, $\mathrm{age}_i$ is the time since the item was introduced, $\mathrm{sparsity}_i$ is the inverse of its interaction density, and $\mathrm{uncertainty}_i$ is the variance of its embedding during training. While a simple sigmoid on popularity could provide a monotonic allocation, our refined MLP-based router $\phi(\cdot)$ captures more complex, non-linear interactions between these features, allowing for more nuanced allocation decisions.

The router, a shallow MLP, processes $\mathbf{x}_i$ to produce logits $[z_i^{\mathrm{col}}, z_i^{\mathrm{sem}}]$. A temperature-scaled softmax then yields the routing probabilities $\boldsymbol{\pi}_i$, from which we define the collaborative allocation ratio $\alpha_i = \pi_i^{\mathrm{col}}$. This ratio determines the soft number of tokens for each codebook: 
$$
\begin{aligned}
    \bar{L}_i^{\mathrm{col}} &= \alpha_i L_{\mathrm{total}}, &
    \bar{L}_i^{\mathrm{sem}} &= (1 - \alpha_i) L_{\mathrm{total}}.
\end{aligned}
$$
 To maintain differentiability, we use sigmoid-based masks to softly select tokens during training: 
$$
\begin{aligned}
    m_{k}^{\mathrm{col}}(\alpha_i) &= \sigma\!\left(\frac{\bar{L}_i^{\mathrm{col}} - (k - \tfrac{1}{2})}{\tau_m}\right), \\
    m_{k}^{\mathrm{sem}}(\alpha_i) &= \sigma\!\left(\frac{\bar{L}_i^{\mathrm{sem}} - (k - \tfrac{1}{2})}{\tau_m}\right),
\end{aligned}
$$
 where the hyperparameter $\tau_m$ controls the smoothness of the soft-to-hard transition. We set $\tau_m=0.1$ and found the model to be robust to small variations of this value. The final combined representation $\mathbf{C}_i$ concatenates the masked codebooks. At inference, the allocation is discretized via rounding. To ensure router stability, we use stratified load-balancing ($\mathcal{L}_{\mathrm{lb}}$) within popularity bands and a local smoothness regularizer ($\mathcal{L}_{\mathrm{smooth}}$) on the allocation ratios $\alpha_i$.

## Autoregressive Generation (ARG)

Given a user's historical sequence of items $S_u = (i_1, \ldots, i_{T-1})$, we retrieve their corresponding combined codebooks $(\mathbf{C}_{i_1}, \ldots, \mathbf{C}_{i_{T-1}})$. An autoregressive Transformer model is trained to maximize the likelihood of the next item's codebook $\mathbf{C}_{i_T}$. The loss is the standard cross-entropy over the sequence of predicted tokens: 
$$
\begin{aligned}
    \mathcal{L}_{\mathrm{ARG}} = 
    - \sum_{t=1}^{N_{\mathrm{seq}}-1} \sum_{k=1}^{L_{\mathrm{total}}} 
    \log P(&\mathbf{c}_{i_{t+1},k} \,|\, 
    \mathbf{C}_{S_u^{<t+1}}, \\
    &\qquad \mathbf{c}_{i_{t+1}, <k})
\end{aligned}
$$
 where $\mathbf{C}_{S_u^{<t+1}}$ represents the context from previous items and $\mathbf{c}_{i_{t+1}, <k}$ represents previously generated tokens for the current target item.

## Overall Objective and Training

The entire **FlexCode** framework is trained jointly in an end-to-end manner. The final objective function is a weighted sum of all components: the codebook reconstruction losses, the cross-codebook alignment loss, the autoregressive generation loss, and the routing regularization losses. 
$$
\begin{aligned}
\mathcal{L}_{\mathrm{total}} ={}& \mathcal{L}_{\mathrm{SCL}} + \mathcal{L}_{\mathrm{CCL}} 
+ \lambda_{\mathrm{CCA}}\mathcal{L}_{\mathrm{CCA}}  \\
& + \lambda_{\mathrm{ARG}}\mathcal{L}_{\mathrm{ARG}}
+ \lambda_{\mathrm{lb}}\mathcal{L}_{\mathrm{lb}}
+ \lambda_{\mathrm{smooth}}\mathcal{L}_{\mathrm{smooth}}
\end{aligned}
$$
 where $\lambda_{(\cdot)}$ are hyperparameters that balance the contribution of each term. This end-to-end training allows the codebooks, the router, and the autoregressive model to co-adapt, leading to a more effective and cohesive final system.

# Experiments

In this section, we empirically demonstrate the effectiveness and efficiency of the proposed method **FlexCode**.

## Experimental Setup

### Datasets

To ensure a comprehensive evaluation of our framework across different domains and data characteristics, we conduct experiments on three widely used public benchmarks and a large-scale proprietary industrial dataset. Following prior work [he2017neural; @sun2019bert4rec; @zhou2020s3], we treat each user's chronological interaction history as an ordered sequence. We adopt the standard *leave-last-out* evaluation protocol [kang2018self], using the last item for testing and the second-to-last for validation. Following common practice, we apply the 5-core filtering strategy.

#### Public Benchmarks

We evaluate **FlexCode** on three public datasets: **Amazon-Beauty** [mcauley2015image], a dense, medium-scale e-commerce dataset; **Amazon-Sports and Outdoors** [mcauley2015image], a larger and sparser e-commerce dataset; and **KuaiRand-1K** [gao2022kuairand], a large-scale short-video recommendation dataset with rich side information. Detailed statistics are in Table [\[tab:dataset-stats\]](#tab:dataset-stats){reference-type="ref" reference="tab:dataset-stats"}.

[]{#tab:dataset-stats label="tab:dataset-stats"}

#### Proprietary Industrial Dataset

To further examine the effectiveness of FlexCode under production-scale conditions, we additionally train and evaluate our model on an in-house industrial dataset collected from a commercial platform. The dataset contains tens of millions of users and their interaction sequences over tens of thousands of items, recorded over a period exceeding one year. We use the last day of logged interactions for evaluation to reflect an online inference scenario. Due to confidentiality agreements, we report only approximate, rounded statistics in Table [\[tab:dataset-stats\]](#tab:dataset-stats){reference-type="ref" reference="tab:dataset-stats"}.

### Baselines

**Item ID-based methods** We include widely used sequence models that learn item representations directly from user--item interaction histories: Caser [tang2018personalized], GRU4Rec [hidasi2015session], HGN [ma2019hierarchical], BERT4Rec [sun2019bert4rec], SASRec [kang2018self], Recformer [li2023text], and S3-Rec [zhou2020s3]. **Semantic ID-based methods** We further compare with recent approaches that tokenize or quantize item representations into discrete semantic identifiers: VQRec [hou2023learning], TIGER [rajput2023recommender], LC-Rec [zheng2024adapting], COBRA [yang2025sparse] and Unified Representation Learning [lin2025unified].

### Evaluation Metrics

We assess model performance using **Recall@K** and **NDCG@K**, with $K \in \{5, 10\}$, following prior work [rajput2023recommender].

## Main Results on Public Benchmarks

Table [\[tab:three-datasets\]](#tab:three-datasets){reference-type="ref" reference="tab:three-datasets"} presents the overall performance comparison on the three public benchmarks, where **FlexCode** consistently outperforms all baseline models across all metrics. The advantage is most pronounced on the larger and sparser datasets. On Amazon-Sports, **FlexCode** achieves a Recall@10 of 0.0471, a 5.3% relative improvement over the strongest semantic baseline, URL. This performance gap widens on the large-scale KuaiRand dataset, where **FlexCode** attains an NDCG@10 of 0.0632, representing an 8.0% improvement over URL and demonstrating our model's robustness to diverse data characteristics. This consistent superiority stems from its architecture, which directly addresses the limitations of prior methods. Unlike Item ID-based models such as SASRec, which lack a mechanism for semantic generalization on sparse data, **FlexCode** utilizes a dedicated semantic codebook. At the same time, it avoids the representation entanglement common in single-codebook generative models like URL by explicitly disentangling collaborative and semantic signals into separate codebooks.

The value of this design is further substantiated by the performance of our model's ablated variants. The **FlexCode-Fix** version, which uses a static 50/50 token split, already outperforms most baselines, confirming the inherent benefit of the disentangled dual-codebook structure. However, the full **FlexCode** model consistently outperforms **FlexCode-Fix**, isolating the critical contribution of the popularity-aware token allocation (PATA) mechanism. For example, on KuaiRand, the dynamic allocation of PATA lifts NDCG@10 from 0.0562 to 0.0632, a relative gain of 12.5% over the fixed-split model. This confirms that both architectural components---disentanglement and adaptive allocation---are essential to achieving state-of-the-art performance.

## Further Analysis on Industrial Dataset

After establishing **FlexCode**'s overall superiority, we conduct analyses on our proprietary industrial dataset to examine its robustness and adaptability under production-scale conditions.

<figure id="fig:headtail" data-latex-placement="t">
<figure id="fig:industry-main">
<img src="F/industry_1.png" />
<figcaption>Overall performance improvement of various models over the SASRec baseline on the industrial dataset.</figcaption>
</figure>
<figure id="fig:headtail">
<img src="F/headtail.png" />
<figcaption>NDCG@10 improvement on Head vs. Tail items.</figcaption>
</figure>
<figcaption>Performance evaluation on the large-scale industrial dataset.</figcaption>
</figure>

### Overall Industrial Performance

Figure [2](#fig:industry-main){reference-type="ref" reference="fig:industry-main"} shows the performance improvement of generative models relative to SASRec baseline. While a pure collaborative generative model (CF only) degrades performance by over 5% and advanced unified models like URL provide a moderate 4.9% lift in NDCG@10, **FlexCode** delivers a 13.2% improvement in NDCG@10 and a 16.5% improvement in HR@10. This large margin of victory on a massive, noisy, and production-level dataset confirms that the architectural principles of **FlexCode** are not only theoretically sound but also scalable and highly effective in a real-world industrial setting.

### Cold-Start and Long-Tail Item Performance

A central claim of this work is that adaptive allocation is critical for balancing memorization for popular items and generalization for rare items. We test this hypothesis by measuring NDCG@10 on the **Head** and **Bottom(Tail)** items from our industrial dataset, which has a highly skewed long-tail distribution. The results in Figure [4](#fig:headtail){reference-type="ref" reference="fig:headtail"} provide direct evidence for our claim. Baselines exhibit a clear performance trade-off: the CF-only model improves head performance but degrades tail performance by 5.5%, whereas the SID-only model improves the tail by 5.7% at the cost of weaker head performance. **FlexCode** resolves this conflict. For head items, its MoE router correctly allocates more tokens to the collaborative codebook, enabling fine-grained memorization and yielding a 3.0% NDCG@10 improvement. For tail items, the router shifts capacity to the semantic codebook to enable generalization from content features, resulting in an 11.3% NDCG@10 improvement. This result is the largest gain on tail items by a wide margin and is of high practical importance, as improving long-tail discovery is a primary goal of industrial recommender systems. By dynamically allocating its representational budget, **FlexCode** demonstrates superior performance across the entire item popularity spectrum.

# Ablation Study

We conduct ablation experiments on the KuaiRand dataset to analyze the contribution of each component in **FlexCode**. Table [\[tab:ablation_revised\]](#tab:ablation_revised){reference-type="ref" reference="tab:ablation_revised"} summarizes the results. Removing the dual-codebook structure by using only collaborative IDs (*CID Only*) or semantic IDs (*SID Only*) leads to a significant performance drop, showing that separating and combining collaborative and semantic representations is critical. Disabling the MoE gating network and using a fixed 50/50 split (*w/o MoE Gating*) reduces adaptability to item popularity and harms performance. Finally, excluding the alignment loss (*w/o Alignment Loss*) causes a drop in performance, confirming its importance for maintaining cross-codebook coherence.

#### Token Budget Sensitivity.

We further analyze **FlexCode**'s robustness under varying token budgets $L \in \{3,4,5,6\}$. As shown in Table [\[tab:budget_sensitivity\]](#tab:budget_sensitivity){reference-type="ref" reference="tab:budget_sensitivity"}, **FlexCode** consistently achieves strong performance even with reduced token capacity. This demonstrates that its adaptive capacity reallocation allows for more efficient use of limited representational resources, a key advantage for real-world deployment.

#### Hyper-Parameter Analysis.

We examine the effect of key hyper-parameters in Table [\[tab:hyper\]](#tab:hyper){reference-type="ref" reference="tab:hyper"}. **FlexCode** is generally stable across a broad range of settings. Larger codebooks ($K$) and dimensions ($d$) offer slight improvements until saturation. Performance is robust to moderate changes in the regularization weights ($\lambda_{\text{align}}$, $\lambda_{\text{smooth}}$), suggesting that the model is not overly sensitive to precise tuning.

# Conclusion {#sec:conclusion}

In this work, we approached generative recommendation from the perspective of *adaptive capacity allocation*, introducing FlexCode, a dual-codebook framework with popularity-aware routing that improves both overall accuracy and long-tail performance. More broadly, our results suggest several promising directions for future work. One avenue is to extend adaptive capacity allocation to richer multi-modal item descriptors and to user-side modeling, enabling joint reasoning over user and item codebooks. Another is to integrate FlexCode with large language models and online learning pipelines, studying how popularity-aware tokenization interacts with exploration, temporal drift, and calibration in real-world deployments. It is also important to examine fairness and exposure of long-tail content under different routing strategies, and to develop theoretical tools for understanding when and why dual-codebook architectures provide benefits over unified tokenizations. We hope that viewing generative recommendation through the lens of dual codebooks and adaptive capacity allocation will inspire further work on balancing memorization and generalization in token-based recommender systems.
