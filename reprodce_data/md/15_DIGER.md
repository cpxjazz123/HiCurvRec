# Introduction

<figure id="fig:motivation" data-latex-placement="t">
<figure id="fig:motivation:a">
<p><embed src="figs/motivation-1_large2.pdf" /> <span id="fig:motivation:a" data-label="fig:motivation:a"></span></p>
</figure>
<figure id="fig:motivation:b">
<p><embed src="figs/motivation-2_large2.pdf" /> <span id="fig:motivation:b" data-label="fig:motivation:b"></span></p>
</figure>
<figcaption>Conventional vs. Generative recommendation with Differentiable SID. A “brickmaker–builder” sketch is used to illustrate the tokenizer and recommender.</figcaption>
</figure>

Generative recommendation has introduced a paradigm shift in modern recommender systems [rajput2023recommender; @geng2022recommendation; @zhao2026unifying]. Rather than representing items with continuous embeddings alone, recent methods leverage rich item content, most notably textual descriptions, to construct discrete semantic identifiers (SIDs) [tay2022transformer; @wang2025generative; @han2025mtgr; @hou2025generative] and thereafter formulate recommendation as next-SID generation. This design introduces desirable properties, such as compact indexing, semantic interpretability, and a natural interface to sequence modeling [hou2025survey].

Despite these advantages, current practices still suffer from a mismatch problem. First, a vector-quantized model such as RQ-VAE [lee2022autoregressive] is trained with a reconstruction objective to learn a discrete codebook and assign each item a fixed sequence of semantic IDs. Second, given a user's interaction history, a sequence generator (e.g., a Transformer) is trained to predict the next-item semantic IDs [rajput2023recommender; @tay2022transformer]. While this pipeline is effective, the indexing loss and the recommendation loss are optimized independently. It introduces a fundamental issue: *semantic indexing is not aligned with the downstream recommendation objective*. This mismatch can degrade recommendation performance, since reconstruction-oriented semantic IDs are not optimized for ranking and remain predefined during user interest evolution [ye2025harnessing], limiting personalization and preference-aware representation learning.

Since semantic IDs are precomputed and frozen, the recommendation loss cannot propagate gradients back to the codebook or the ID assignment. In other words, the indexing space is optimized for content reconstruction rather than for next-item prediction. As illustrated in Figure [3](#fig:motivation){reference-type="ref" reference="fig:motivation"}(a), the tokenizer learns semantic IDs for reconstruction, not personalization. Because these SIDs are frozen, recommendation gradients cannot reach the tokenizer, so the recommender is stuck with reconstruction-oriented codes that are misaligned with recommendation utility. Consequently, the overall effectiveness of generative recommendations is constrained due to this misalignment.

An intuitive solution to the objective mismatch is to make semantic indexing differentiable, allowing recommendation gradients to jointly optimize the encoder and the generative semantic IDs (Figure [3](#fig:motivation){reference-type="ref" reference="fig:motivation"}(b)), similar to MoRec [yuan2023go; @li2023exploring] in traditional modality-based recommendation, where jointly training BERT-based item encoders with recommendation objectives significantly outperforms frozen features. Yet, directly differentiable semantic IDs for semantic indexing remain underexplored [hou2025survey]. A main challenge in passing gradients through a codebook is its discrete nature: backpropagating through discrete SIDs is inherently non-trivial. The most common workaround --- the straight-through estimator (STE) [bengio2013estimating] used in RQ-VAE training [lee2022autoregressive] --- is unstable in practice and can trigger semantic ID collapse [huh2023straightening]. As shown in Figure [4](#fig:gumbel-vs-ste){reference-type="ref" reference="fig:gumbel-vs-ste"}, naive differentiable optimization with STE quickly becomes over-confident in the early stages of training, causing a small subset of codes to dominate, while the rest are rarely selected, i.e., severely reduced code utilization. This collapse is further observed along with large training-time variance: STE exhibits a markedly larger standard deviation in code balance (error bars) across codebook levels, indicating volatile and inconsistent code usage throughout training. Such an imbalance directly harms recommendation quality (e.g., NDCG@10), making "naively" differentiable semantic indexing brittle and frequently under-performing.

<figure id="fig:gumbel-vs-ste" data-latex-placement="t">
<embed src="figs/diger_vs_ste_ndcg10_codebalance.pdf" />
<figcaption>Comparison of DIGER and STE on B-Shop Dataset. Top: validation NDCG@10 across epochs. Bottom: code balance summarized by the mean over three codebook levels’ coverage, with error bars indicating the standard deviation across levels. Grey dashed vertical line marks the STE early-stop epoch.</figcaption>
</figure>

In this work, we propose **DIGER** ([D]{.underline}ifferentiable Semantic [I]{.underline}D for [GE]{.underline}nerative [R]{.underline}ecommendation), which enables semantic IDs to be learned jointly with a generative recommender[^1]. To enable stable joint training, we design a differentiable SID framework with exploratory learning (DRIL) with Gumbel noise [jang2016categorical] to address the codebook collapse issues. Motivated by the exploration-exploitation paradigm [gupta2006interplay], we further propose two uncertainty decay strategies which gradually reduce the stochasticity induced by the injected noise to better align with training objective. As shown in Figure [4](#fig:gumbel-vs-ste){reference-type="ref" reference="fig:gumbel-vs-ste"}, training remains stable, with balanced code usage and steadily improving performance. The injected Gumbel noise promotes early-stage exploration over codes, alleviating collapse and improving codebook utilization. This design enables stable joint optimization and consistently improves next-SID generation. Our contributions are as follows:

- We propose DIGER, an effective differentiable semantic indexing framework. To the best of our knowledge, it represents a pioneering effort to effectively enable direct joint optimization of semantic IDs and generative recommenders.

- To realize DIGER, we introduce a two-part paradigm consisting of Differentiable Semantic ID with Exploratory Learning (DRIL), an exploration--exploitation--inspired framework equipped with two Uncertainty Decay (UD) strategies.

- Experiments on three public datasets demonstrate the effectiveness of jointly training with differentiable semantic IDs.

# Related Work

**Joint Optimization for Recommendation.** Jointly training both item and user encoders for recommendation has been extensively studied in modality-based sequential recommender systems, motivated by the objective mismatch between pretrained representation encoders and sequential recommendation tasks [yuan2023go; @wu2021empowering; @elsayed2022end; @fu2024exploring; @fu2024iisan]. A central theme is to adapt modality encoders jointly with the recommender so that learned representations are optimized for sequential prediction. Representative efforts include joint training of visual backbones, such as ResNet [elsayed2022end], and fine-tuning language encoders like BERT, to better align textual representations with user--item interactions [wu2021empowering]. Recent work has extended this paradigm by leveraging large language models (LLMs) as task backbones or feature generators for recommendation [li2023exploring; @liu2024once; @fu2025efficient]. Altogether, these studies leverage joint optimization to address the representation--task misalignment challenge, by explicitly allowing recommendation gradients to flow into the representation module (e.g., connecting item encoders with user modeling for joint backpropagation), thereby aligning learned features with the downstream objective, while also highlighting practical optimization challenges when the encoder is large or contains discrete components.

**Generative Recommendation.** Generative recommender systems formulate recommendation as a sequence generation problem over discrete item identifiers [hou2025generating; @wang2025generative; @han2025mtgr; @hou2025generative; @li2025survey; @liu2025onerec; @wang2025empowering; @lin2025order; @zhao2025unifying; @zhang2025killing; @li2025dimerec; @zhai2025simple; @wang2025generative2; @liu2025discrec; @zhang2025c2t; @zheng2025pre]. To improve generalization, recent approaches replace random IDs with content-informed, semantic IDs. For example, P5 [geng2022recommendation] unifies heterogeneous recommendation signals into natural-language sequences and adopts a text-to-text model for recommendation. TIGER [rajput2023recommender] introduces a Transformer-based indexing mechanism, where an RQ-VAE codebook assigns each item a sequence of semantic tokens that are subsequently predicted by a decoder. LETTER [wang2024learnable] further improves semantic ID quality by injecting hierarchical semantics and collaborative signals into residual vector quantization. However, relatively few studies have investigated the objective mismatch between the semantic ID tokenizer and the downstream generative recommender.

Recently, ETEGRec [liu2024generative] proposed a distillation-based approach for aligning tokenizers with generative recommendation models. However, rather than enabling joint optimization via differentiable semantic IDs, it relies on an alternating distillation scheme to handle the discreteness of semantic IDs, where the recommender and the semantic ID tokenizer are trained by distilling knowledge into each other in separate stages. Since the recommendation loss cannot be directly backpropagated through the discrete indexing process, the indexing module is optimized only through indirect surrogate objectives. Consequently, the core mismatch caused by the blocked gradient flow remains unresolved.

In contrast, our work enables *direct* joint learning for generative recommendation by making semantic IDs differentiable, so that the semantic indexing mechanism and the recommender can be optimized jointly throughout training.

<figure id="fig:architecture_overview" data-latex-placement="htbp">
<embed src="figs/Framework_simplified_main.pdf" style="width:90.0%" />
<figcaption> Comparison of STE vs. DIGER. <strong>STE:</strong> Relies on deterministic hard selection (e.g., sequence 1-3-2), where gradients only backpropagate to the selected indices (<em>Hard Update</em>). <strong>DIGER:</strong> Introduces <em>Gumbel noise</em> to encourage exploratory learning. For instance, the noise may shift a deterministic assignment from code 3 to 2 (changing the path from 1-3-2 to 1-2-2), exploring alternative semantic representations. Crucially, DIGER employs <em>Soft Update</em>, allowing gradients to flow to <strong>all</strong> codebook weighted by their Gumbel-Softmax probabilities, while the noise level is progressively reduced via uncertainty decay strategies. </figcaption>
</figure>

<figure id="fig:UD" data-latex-placement="t">
<embed src="figs/Framework_simplified_UD.pdf" style="width:90.0%" />
<figcaption>Two uncertainty decay strategies for exploration–exploitation: standard deviation–based uncertainty decay (SDUD) and frequency-based uncertainty decay (FrqUD).</figcaption>
</figure>

# Preliminaries {#sec:preliminary}

Following [rajput2023recommender], we formulate generative recommendation as an auto-regressive *next semantic ID (SID) prediction problem*, i.e., *given a user's interaction history, a generative model predicts the SID sequence of the next item the user will interact with*.

Let $\mathcal{V}$ denote the set of items. We obtain discrete SIDs for items using an RQ-VAE based tokenizer: given an item $v\in\mathcal{V}$ (e.g., its content features), the tokenizer maps it to a length-$m$ discrete code sequence (its Semantic ID): 
$$
\mathbf{z}_v = (c_{v,1},\ldots,c_{v,m}), \quad c_{v,j}\in\{1,\ldots,K\},
$$
 where $K$ is the SID vocabulary size. Each code $c_{v,j}$ corresponds to an entry in a shared embedding/codebook and is used as the discrete token fed into the generative model.

For a user $u$, suppose the interaction history up to time $t$ is $\mathbf{h}_u^{(t)}=(v_1,\ldots,v_t)$. We convert the history into a token sequence by concatenating the SIDs of previously interacted items in chronological order: 
$$
\mathbf{x}_u^{(t)} = \mathbf{z}_{v_1}\oplus\cdots\oplus \mathbf{z}_{v_t},
$$
 where $\oplus$ denotes sequence concatenation. The generative recommender is a sequence prediction model (e.g., a Transformer decoder) that learns the conditional distribution of the next-item SID: $p_\theta(\mathbf{z}_{v_{t+1}} \mid \mathbf{x}_u^{(t)})$, and produces the SID in an auto-regressive manner: 
$$
p_\theta(\mathbf{z}_{v_{t+1}} \mid \mathbf{x}_u^{(t)})=\prod_{j=1}^{m} 
p_\theta\!\left(c_{v_{t+1},j}\mid \mathbf{x}_u^{(t)}, c_{v_{t+1},<j}\right).
$$
 where the index $j \in \{1,\ldots,m\}$ denotes the position of a discrete code within the Semantic ID sequence of the predicted item $v_{t+1}$.

Training minimizes the negative log-likelihood of the ground-truth next-item SID: 
$$
\mathcal{L}_{\text{gen}} = -\sum_{u}\sum_{t} \log p_\theta(\mathbf{z}_{v_{t+1}} \mid \mathbf{x}_u^{(t)}).
$$
 At inference time, the model generates the next SID, which realizes the *Next SID Prediction* process, and serves as the basis for next-item recommendation. In particular, the generated SID can be deterministically mapped back to an item via the codebook (or a retrieval step over items sharing the same SID), enabling efficient next-item recommendation.

# Our Method: DIGER

Conventional generative recommendation [rajput2023recommender] typically adopts a two-stage training paradigm. In contrast, we show that joint optimization operates over a strictly larger feasible solution space, while objective mismatch in the two-stage setting can induce arbitrarily large suboptimality even under exact optimization (Appendix [10](#sec:appendix){reference-type="ref" reference="sec:appendix"}, Remark [1](#remark:jo){reference-type="ref" reference="remark:jo"}). To effectively achieve joint optimization via direct gradient flow, we propose **DIGER** ([D]{.underline}ifferentiable Semantic [I]{.underline}D for [GE]{.underline}nerative [R]{.underline}ecommendation). DIGER is trained via a two-part learning scheme inspired by the exploration--exploitation paradigm: **DRIL** ([D]{.underline}iffe[R]{.underline}entiable Semantic [I]{.underline}D with Exploratory [L]{.underline}earning) provides Gumbel-noise--based stochastic exploration to learn discrete semantic IDs with direct gradient flow, and **Uncertainty Decay** progressively reduces exploration and steers the model toward stable exploitation. Figure [5](#fig:architecture_overview){reference-type="ref" reference="fig:architecture_overview"} illustrates the overall framework.

## DRIL: Differentiable Semantic ID with Exploratory Learning

Directly applying the straight-through estimator (STE) yields deterministic hard assignments, which often lead to overconfident early decisions and premature codebook collapse (Figure [4](#fig:gumbel-vs-ste){reference-type="ref" reference="fig:gumbel-vs-ste"}), resulting in imbalanced code usage and unstable optimization. From a distributional viewpoint, such deterministic assignments correspond to highly concentrated, low-entropy selection distributions that limit exploration over the codebook. In Appendix [10](#sec:appendix){reference-type="ref" reference="sec:appendix"}, Remark [2](#remark:entropy){reference-type="ref" reference="remark:entropy"}, we show that increasing assignment entropy increases the effective number of utilized codes, providing a principled motivation for entropy-aware design. Based on this insight, we inject noise into the assignment logits to spread probability mass across multiple codes, and propose a noise-driven assignment mechanism, DRIL, to encourage controlled exploration.

Compared to common Gaussian noise [lu2020mean], we adopt Gumbel noise [jang2016categorical] better captures the probabilistic nature of categorical sampling, inducing a softmax-based selection process in which higher-similarity codes are exponentially more likely to be selected. This aligns more closely with the actual selection process over a codebook, where stronger matches naturally receive higher sampling probabilities. By injecting Gumbel noise into the logits, our method enables stochasticity in code selection, facilitating early-stage exploration while preserving differentiability for end-to-end optimization.

For an item $v$, let the (LLM $\rightarrow$ RQ-VAE encoder) pipeline output a continuous representation $\mathbf{r}_v$ (or $\mathbf{r}_{v,j}$ for the $j$-th code position under position-wise quantization). For each position $j\in\{1,\ldots,m\}$, we compute similarity logits to the codebook $\{\mathbf{e}_i\}_{i=1}^{K}$: 
$$
\ell_{v,j,i} = \mathrm{sim}(\mathbf{r}_{v,j}, \mathbf{e}_i), \quad i\in\{1,\ldots,K\}.
$$
 To add the Gumbel noise, we then obtain a Gumbel-Softmax distribution: 
$$
\tilde{y}_{v,j,i}=
\frac{\exp\!\left((\ell_{v,j,i}+ g_{v,j,i})/\tau\right)}
{\sum_{k=1}^{K}\exp\!\left((\ell_{v,j,k}+ g_{v,j,k})/\tau\right)},
$$
 where $g_{v,j,i}\sim \mathrm{Gumbel}(0,1)$ are i.i.d., $\tau$ is the temperature.

**Hard SID for forward indexing.** In the forward pass, we take a hard code by argmax over the noisy logits (equivalently over $\tilde{\mathbf{y}}_{v,j}$): 
$$
c_{v,j} = \arg\max_{i}\,(\ell_{v,j,i}+ g_{v,j,i}),
$$
 yielding the Semantic ID $\mathbf{z}_v=(c_{v,1},\ldots,c_{v,m})$, which is used to index the embedding table in the generative recommender (Section [3](#sec:preliminary){reference-type="ref" reference="sec:preliminary"}).

**Soft update for backpropagation.** Gradients are computed through the soft probabilities $\tilde{\mathbf{y}}_{v,j}$. Concretely, we use the soft embedding 
$$
\bar{\mathbf{e}}_{v,j}=\sum_{i=1}^{K}\tilde{y}_{v,j,i}\,\mathbf{e}_i
$$
 to perform a *soft* update of the RQ-VAE codebook/embedding table, while keeping the hard $c_{v,j}$ to form the discrete SID token sequence. The Gumbel noise encourages exploration and improves codebook utilization.

## Two Uncertainty Decay Strategies

DRIL promotes exploration over discrete codes by sampling diverse code selections during training, but the injected noise perturbs the forward pass and can create a mismatch with inference. Since validation and inference use deterministic semantic ID assignment (for example, a hard argmax over code similarities) for stability and reproducibility, large Gumbel noise in training later can cause the semantic IDs effectively used during training to differ from those used at inference. Therefore, we adopt an exploration-to-exploitation schedule that reduces the uncertainty introduced by Gumbel noise in the later stage of training, better aligning the training objective with the inference-time objective. To this end, we propose two uncertainty decay strategies to reduce the uncertainty[^2]:

**(1) Standard Deviation Uncertainty Decay (SDUD).** Gumbel noise's standard deviation $\sigma$ controls the stochasticity of SID assignment. A larger $\sigma$ corresponds to higher uncertainty and encourages exploration, whereas $\sigma \!\approx\! 0$ yields near-deterministic assignments that are better aligned with inference-time selection. Therefore, we design an auxiliary objective whose *stationary point* [graves2011practical] provides an explicit link between the task loss and the optimal noise level, making the training dynamics more interpretable.

Specifically, we couple the main generative objective $\mathcal{L}_{\text{gen}}$ with $\sigma$ as: 
$$
\mathcal{L}_{\sigma}
=
\frac{\mathcal{L}_{\text{gen}}}{2(\sigma+\lambda)^2}
+
\log(\sigma+\lambda),
$$
 where $\mathcal{L}_{\text{gen}}$ is the next-SID prediction loss, $\sigma \ge 0$ is the noise scale (learned through optimization), and $\lambda>0$ is a hyperparameter. Importantly, $\lambda$ not only avoids numerical issues when $\sigma\!\to\!0$, but also determines when $\sigma$ can effectively reach $0$ (i.e., the desired turning point from exploration to exploitation). In practice, we search $\lambda$ so that $\sigma\!=\!0$ happens near the optimal transition stage.

Taking the partial derivative w.r.t. $\sigma$ and setting it to zero gives a closed-form equilibrium (we detail the steps in [11](#sec:derive_of_sigma){reference-type="ref+label" reference="sec:derive_of_sigma"}): 
$$
\frac{\partial \mathcal{L}_{\sigma}}{\partial \sigma}=0
\quad\Rightarrow\quad
(\sigma+\lambda)^2=\mathcal{L}_{\text{gen}}
\quad\Rightarrow\quad
\sigma^\star = \max\!\big(0,\sqrt{\mathcal{L}_{\text{gen}}}-\lambda\big).
$$
 This demonstrates that as $\mathcal{L}_{\text{gen}}$ decreases during training, the optimal noise scale $\sigma^\star$ shrinks accordingly. Furthermore, when $\sqrt{\mathcal{L}_{\text{gen}}}\approx \lambda$, $\sigma^\star$ approaches $0$, yielding nearly deterministic SID assignment and reducing the train--test mismatch.

**(2) Frequency-based Uncertainty Decay (FrqUD).** Another uncertainty decay strategy is derived directly from codebook utilization in the implementation. The key idea is that *high-frequency* codes indicate over-reuse (i.e., some codes are sampled too often), so we apply Gumbel noise to these "hot" codes to encourage exploration and improve code coverage. Conversely, *low-frequency* codes are already under-used, so we keep their sampling stable and close to inference by using the standard deterministic assignment. Concretely, we compute an (EMA-smoothed) usage frequency for each code and threshold it by a ratio of the uniform baseline [gardner2006exponential].

Let $f_i^{(e)}$ denote the usage frequency of code $i$ at epoch $e$, estimated either empirically within epoch $e$ or via an exponential moving average (EMA) over epochs: 
$$
f_i^{(e)} \leftarrow \beta f_i^{(e-1)} + (1-\beta)\hat f_i^{(e)}, \quad \beta\in[0,1),
$$
 where $\hat f_i^{(e)}$ is the raw empirical frequency at epoch $e$ and $\sum_{i=1}^{K} f_i^{(e)} = 1$. Under uniform usage, the average frequency is $\bar f = 1/K$. We define the hot-code threshold as: 
$$
\gamma = r\,\bar f = \frac{r}{K},
$$
 where $r>0$ is a tunable *threshold ratio* (e.g., $r=1.5$). We then identify over-used (hot) codes: 
$$
\mathcal{I}_{\text{high}}^{(e)} = \{\, i \mid f_i^{(e)} > \gamma \,\}, 
\qquad 
\mathcal{I}_{\text{low}}^{(e)} = \{1,\dots,K\}\setminus \mathcal{I}_{\text{high}}^{(e)}.
$$
 For $i \in \mathcal{I}_{\text{high}}^{(e)}$, we update assignments with Gumbel noise. For $i \in \mathcal{I}_{\text{low}}^{(e)}$, we disable Gumbel noise, yielding a deterministic distribution: 
$$
y_i =
\begin{cases}
\displaystyle
\frac{\exp\!\left((\ell_i + g_i)/\tau\right)}
{\sum_{j=1}^{K}\exp\!\left((\ell_j +  g_j)/\tau\right)},
& i \in \mathcal{I}_{\text{high}}^{(e)}, \\[1.2em]
\displaystyle
\frac{\exp\!\left(\ell_i/\tau\right)}
{\sum_{j=1}^{K}\exp\!\left(\ell_j/\tau\right)},
& i \in \mathcal{I}_{\text{low}}^{(e)} .
\end{cases}
$$
 where $\ell_i$ denotes the similarity logits produced by the encoder for code $i$, and $\tau$ is the temperature.

Both strategies aim to reduce Gumbel-noise-induced uncertainty later in training while retaining the benefits of exploration earlier on, thereby improving training--inference objective alignment.

## Model Training

We train the whole framework with joint optimization, so gradients flow through semantic ID assignment into the RQ-VAE codebook and the generative recommender. The training is primarily optimized using $\mathcal{L}{\text{gen}}$, the next-SID autoregressive generation loss (defined in Section [3](#sec:preliminary){reference-type="ref" reference="sec:preliminary"}). To prevent the SID representations from drifting too far from the original data distribution, we additionally incorporate $\mathcal{L}{\text{vq}}$ and $\mathcal{L}{\text{recon}}$, the standard RQ-VAE losses, implemented following common formulations [rajput2023recommender; @lee2022autoregressive].

[]{#tab:dataset_stats label="tab:dataset_stats"}

+:--------+-------:+-------:+--------------:+------------:+---------:+
| Dataset | #Users | #Items | #Interactions | Avg. Length | Sparsity |
|         |        |        |               |             |          |
|         |        |        |               |             |          |
+---------+--------+--------+---------------+-------------+----------+
| B-Shop  | 22,363 | 12,101 | 198,502       | 8.88        | 0.9993   |
+---------+--------+--------+---------------+-------------+----------+
| I-Shop  | 24,772 | 9,922  | 206,153       | 8.32        | 0.9992   |
+---------+--------+--------+---------------+-------------+----------+
| Yelp    | 30,431 | 20,033 | 304,524       | 10.01       | 0.9995   |
+---------+--------+--------+---------------+-------------+----------+

: Dataset statistics. {#tab:dataset_stats}

The main difference is that the RQ-VAE decoder is omitted from our training and inference pipeline: because our RQ-VAE's objective is to produce semantic IDs, we evaluate the reconstruction term directly on the RQ-quantized representations, rather than decoding them back to the original modality. In practice, the model is initialized from a pretrained RQ-VAE, under which both $\mathcal{L}{\text{vq}}$ and $\mathcal{L}{\text{recon}}$ remain at a consistently smaller scale during training. As a result, parameter updates are primarily driven by $\mathcal{L}{\text{gen}}$, while the other terms stabilize optimization. We therefore optimize the joint objective $\mathcal{L}{\text{gen}}+\mathcal{L}{\text{vq}}+\mathcal{L}{\text{recon}}$, which corresponds to a unified training objective [liang2018variational]. Note that although this study addresses the code collapse problem, we intentionally did not incorporate a code-diversity loss [wang2024learnable]. This was done to maintain clarity and to isolate the effect of the differentiable SID alone.

# Experimental Setup

**Datasets.** We conducted experiments on three public datasets commonly used in generative recommendation research, including two shopping datasets and one food-review dataset. For simplicity, we refer to them as B-Shop, I-Shop, and Yelp. B-Shop contains user interactions with cosmetic products, while I-Shop contains user interactions with music-related products. Dataset statistics are summarized in Table [1](#tab:dataset_stats){reference-type="ref" reference="tab:dataset_stats"}. The B-Shop and I-Shop datasets consist of product review data accompanied by item descriptions; following common practice, we use the associated product text for semantic encoding. The Yelp dataset contains restaurant reviews, for which the restaurant name and business categories are incorporated as content features. For all three datasets, review texts are not used for item representation and are only employed to construct interaction records. We adopt the data processing pipeline proposed in [wang2024learnable], which employs a LLaMA-7B model to generate item content from the original titles and descriptions. For each dataset, we treated a user's interaction history as the input sequence and the subsequent interaction as the prediction target. We followed standard preprocessing [kang2018self]: filtering users and items with fewer than five interactions [hua2023index].

**Evaluation.** In this paper, we used Recall@10 and NDCG@10 (Normalized Discounted Cumulative Gain) as evaluation metrics. We followed the widely used leave-one-out evaluation protocol [he2017neural; @wang2024learnable; @liu2024generative]. All reported results were computed on the test set. Additionally, the predicted item was ranked against the full item set.

**Baselines.** We first adopt STE [bengio2013estimating] as our primary baseline, which represents a naive approach for learning differentiable Semantic IDs and is the default optimization choice in RQ-VAE-style discrete token learning. In addition, we compare with representative traditional collaborative-filtering and sequential recommendation methods, including MF [koren2009matrix], LightGCN [he2020lightgcn], Caser [tang2018personalized], HGN [ma2019hierarchical], SASRec [kang2018self], and BERT4Rec [sun2019bert4rec]. We further include recent generative recommenders, namely BIGRec [bao2025bi], P5 [geng2022recommendation], LETTER [wang2024learnable], and ETEGRec [liu2024generative]. Among them, TIGER [rajput2023recommender] serves not only as a strong generative baseline but also as the main reference two-stage framework for our method following the mainstream approaches [liu2024generative; @wang2024learnable]; All implemented methods were tuned for each dataset using the validation set. For a fair comparison, we report most results from [wang2024learnable] and ensure that the experimental configurations match so the results are directly comparable.

**Implementation Details.** We followed the settings in [liu2024generative], and initialized the item tokenizer with a pretrained RQ-VAE, set the codebook size to $K=256$, and used code sequence length $m=3$ plus one code as the conflict code [rajput2023recommender]. Our generative recommender adopts a T5-style encoder--decoder backbone with 6 encoder and 6 decoder layers, hidden size 128. We trained the framework with AdamW with weight decay 0.05 and used early stopping based on validation performance. We tuned the Gumbel temperature $\tau$ from $\{0.5,1.0,2.0,4.0\}$ and set it to 2.0. We tuned the learning rate for the recommender in $\{0.01,\,0.005,\,0.001,\,0.0005\}$ , the learning rate for the tokenizer in $\{10^{-4},10^{-5},5\times10^{-5},10^{-6}\}$ . We set $\beta$ to 0.25 in all experiments and found the method to be insensitive to small variations of this value. We tuned the hyperparameters $r$ and $\lambda$. Specifically, we perform a fine-grained grid search over $\lambda$ $\{1.0, 1.2, 1.4, 1.8, 2.0\}$, and tune $r$ over $\{1.0, 1.5, 2.0, 2.5, 3.0\}$. All experiments were conducted on two H100 GPUs.

[]{#tab:performance_beauty_instruments label="tab:performance_beauty_instruments"}

+------------------------+---------------------------------------------------+---------------------------------------------------+---------------------------------------------------+
| **Model**              | **B-Shop**                                        | **I-Shop**                                        | **Yelp**                                          |
+:=======================+:==========:+:==========:+:==========:+:==========:+:==========:+:==========:+:==========:+:==========:+:==========:+:==========:+:==========:+:==========:+
| 2-5 (lr)6-9 (lr)10-13  | **R@5**    | **R@10**   | **N@5**    | **N@10**   | **R@5**    | **R@10**   | **N@5**    | **N@10**   | **R@5**    | **R@10**   | **N@5**    | **N@10**   |
+------------------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+
| **Two-Stage**          | 0.0395     | 0.0610     | 0.0262     | 0.0331     | 0.0870     | 0.1058     | 0.0737     | 0.0797     | 0.0253     | 0.0407     | 0.0164     | 0.0213     |
+------------------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+
| **STE**                | 0.0076     | 0.0134     | 0.0048     | 0.0067     | 0.0450     | 0.0554     | 0.0330     | 0.0360     | 0.0093     | 0.0147     | 0.0060     | 0.0077     |
+------------------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+
| **DIGER (FrqUD)**      | 0.0440     | 0.0683     | **0.0294** | 0.0372     | **0.0915** | **0.1138** | **0.0772** | **0.0844** | 0.0266     | 0.0432     | 0.0173     | 0.0227     |
+------------------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+
| **DIGER (SDUD)**       | **0.0442** | 0.0657     | 0.0292     | 0.0361     | 0.0905     | 0.1124     | 0.0753     | 0.0823     | 0.0267     | **0.0439** | 0.0171     | 0.0227     |
+------------------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+
| **DIGER (SDUD+FrqUD)** | **0.0439** | **0.0696** | 0.0293     | **0.0376** | 0.0907     | 0.1127     | 0.0758     | 0.0829     | **0.0273** | 0.0437     | **0.0175** | **0.0227** |
+------------------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+------------+

# Experimental results

In this section, we report our experimental results and address the following research questions:

- **RQ1:** Does training with differentiable SID improve the performance of generative recommendation models?

- **RQ2:** How does the proposed DIGER compare with state-of-the-art methods?

- **RQ3:** How do different training strategies and key factors influence the final performance?

- **RQ4:** How do semantic ID assignments evolve during training, and how does decaying affect their stability, consistency, and utilization?

[]{#tab:performance_beauty_instruments_yelp_at10 label="tab:performance_beauty_instruments_yelp_at10"}

+---------------------+---------------------------------------------+---------------------------------------------+---------------------------------------------+
| **Model**           | **B-Shop**                                  | **I-Shop**                                  | **Yelp**                                    |
+:====================+:====================:+:====================:+:====================:+:====================:+:====================:+:====================:+
| 2-3 (lr)4-5 (lr)6-7 | **R@10**             | **N@10**             | **R@10**             | **N@10**             | **R@10**             | **N@10**             |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| MF                  | 0.0474               | 0.0191               | 0.0735               | 0.0412               | 0.0381               | 0.0190               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| Caser               | 0.0347               | 0.0176               | 0.0710               | 0.0409               | 0.0263               | 0.0134               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| HGN                 | 0.0512               | 0.0266               | 0.1048               | 0.0774               | 0.0326               | 0.0159               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| BERT4Rec            | 0.0347               | 0.0170               | 0.0822               | 0.0608               | 0.0291               | 0.0159               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| LightGCN            | 0.0511               | 0.0260               | 0.1000               | 0.0728               | 0.0407               | 0.0207               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| SASRec              | 0.0588               | 0.0313               | 0.0947               | 0.0690               | 0.0296               | 0.0152               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| BigRec              | 0.0299               | 0.0198               | 0.0576               | 0.0491               | 0.0169               | 0.0142               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| P5-SID              | 0.0584               | 0.0335               | 0.0964               | 0.0730               | 0.0324               | 0.0170               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| P5-CID              | 0.0597               | 0.0347               | 0.0987               | 0.0751               | 0.0347               | 0.0181               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| LETTER              | [0.0672]{.underline} | [0.0364]{.underline} | [0.1122]{.underline} | [0.0831]{.underline} | [0.0426]{.underline} | **0.0231**           |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| TIGER               | 0.0610               | 0.0331               | 0.1058               | 0.0797               | 0.0407               | 0.0213               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| ETEGRec             | 0.0615               | 0.0335               | 0.1106               | 0.0810               | 0.0415               | 0.0214               |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+
| DIGER (Ours)        | **0.0683$^{*}$**     | **0.0372$^{*}$**     | **0.1138$^{*}$**     | **0.0844$^{*}$**     | **0.0432**           | [0.0227]{.underline} |
+---------------------+----------------------+----------------------+----------------------+----------------------+----------------------+----------------------+

: Overall performance comparison between the baselines on generative recommender models on three datasets. The bold results highlight the better performance in comparing the backend models. R and N stand for Recall and NDCG. We denote \"\*\" as the p-value \< 0.05 over the second best baseline. {#tab:performance_beauty_instruments_yelp_at10}

## Comparison with differentiable SID and conventional (RQ1)

To address **RQ1**, we compare our differentiable semantic ID training framework DIGER with two representative alternatives: (i) a conventional two-stage generative recommendation pipeline (Two-Stage) [rajput2023recommender], and (ii) a naive differentiable SID approach based on STE [bengio2013estimating]. We report experiments on three benchmarks (B-Shop, I-Shop, and Yelp). In addition, we evaluate several DIGER with different decaying strategies. The results are shown in Table [\[tab:performance_beauty_instruments\]](#tab:performance_beauty_instruments){reference-type="ref" reference="tab:performance_beauty_instruments"}.

Table [\[tab:performance_beauty_instruments\]](#tab:performance_beauty_instruments){reference-type="ref" reference="tab:performance_beauty_instruments"} shows that DIGER consistently improves over the conventional two-stage pipeline across all datasets and metrics. For instance, on B-Shop, DIGER raises R@10 from 0.0610 (Two-Stage) to 0.0657--0.0696 (DIGER), and N@10 from 0.0331 to 0.0361--0.0376. Similar trends are observed for I-Shop, where R@10 increases from 0.1058 to 0.1124--0.1138 and N@10 from 0.0797 to 0.0823--0.0844. On Yelp, DIGER also yields consistent gains (e.g., R@10 improves from 0.0407 to 0.0432--0.0439, and N@10 from 0.0213 to 0.0227). In contrast, the naive STE baseline performs poorly on all datasets (e.g., B-Shop R@10 drops to 0.0134), indicating severe optimization instability; empirically, this aligns with *codebook collapse* behavior that prevents effective joint learning when discretization is handled in a purely straight-through manner.

Overall, these results provide empirical support for **RQ1**. Compared with a two-stage pipeline, DIGER unlocks additional gains by allowing the model to jointly optimize semantic ID construction and generation objectives. Moreover, the failure of STE highlights that *a naive differentiable SID design is insufficient*; stable joint training requires the proposed DIGER to avoid collapse and to translate differentiability into measurable recommendation improvements.

## Comparison with SOTA baselines (RQ2)

To address **RQ2**, we benchmark DIGER against a broad suite of strong sequential and generative recommenders, including classical collaborative filtering baselines, as well as recent generative recommendation methods. For fair comparison, we report R@10 and N@10 on the same three datasets (Table [2](#tab:performance_beauty_instruments_yelp_at10){reference-type="ref" reference="tab:performance_beauty_instruments_yelp_at10"}). Unless otherwise stated, our main DIGER result corresponds to the configuration with frequency-based uncertainty decay (**FrqUD**) as it provides strong and stable performance in practice (cf. Table [\[tab:performance_beauty_instruments\]](#tab:performance_beauty_instruments){reference-type="ref" reference="tab:performance_beauty_instruments"}).

As shown in Table [2](#tab:performance_beauty_instruments_yelp_at10){reference-type="ref" reference="tab:performance_beauty_instruments_yelp_at10"}, DIGER achieves **state-of-the-art or best** performance on B-Shop and I-Shop , outperforming all listed baselines. On Yelp, DIGER remains highly competitive: it achieves the best R@10 (0.0432), while its N@10 (0.0227) is comparable to the strongest baseline LETTER (0.0231). Notably, DIGER also consistently surpasses prior two-stage generative backbones such as TIGER across all datasets. For ETEGRec, its performance does not compare favorably with DIGER, despite requiring roughly twice as much training time. However, it outperforms the conventional approach, TIGER, slightly across all three datasets. This indicates that alternative distillation strategies for object alignment are effective to some extent; nonetheless, the remaining gap to DIGER is expected, as our method aligns representations through direct gradient-based joint optimization with differentiable semantic IDs.

Overall, we find that DIGER is competitive with, and often surpasses, state-of-the-art baselines on generative recommendation (**RQ2**). The small gap to LETTER on Yelp in N@10 is expected, as LETTER leverages additional collaborative signals (e.g., SASRec-derived embeddings) beyond pure text modeling, whereas DIGER is trained in a *text-only* manner to better align with the core objective of generative recommendation.[^3]

# Ablation Study (RQ3)

To answer **RQ3**, which investigates how different training strategies and key design choices influence the final performance, we conduct a comprehensive ablation study on DIGER. Our analysis focuses on three aspects: (i) the contribution of core components in differentiable semantic ID learning, (ii) the robustness to key uncertainty decay-related hyperparameters, and (iii) the effect of codebook capacity and semantic ID length. Unless otherwise stated, experiments are conducted on the B-Shop dataset, as similar trends are consistently observed on other datasets.

**Effect of core components.** Table [3](#tab:ablation_components_beauty){reference-type="ref" reference="tab:ablation_components_beauty"} reports the impact of removing individual components. Removing the uncertainty decay strategies already causes a clear performance drop, highlighting their crucial role in facilitating the transition from exploration to exploitation during joint optimization. For the second part, we perform a consistent ablation based on DIGER-w/o UD, which retains Gumbel noise and the soft update. Removing the Gumbel noise causes a significant performance drop, highlighting its importance for effective exploration. The performance remains clearly better than STE, indicating that the soft update is superior to hard updates. Further removing the soft codebook update leads to a slight additional degradation. Furthermore, incorporating the design with temperature annealing yields similar but slightly inferior results, while substituting Gumbel noise with Gaussian noise causes a more pronounced degradation. This suggests that the asymmetric Gumbel distribution, which is designed to approximate categorical sampling by favoring higher-probability codes while preserving exploration, is better suited for discrete semantic ID learning than purely random perturbations.

[]{#tab:ablation_components_beauty label="tab:ablation_components_beauty"}

  Model                         R@5          R@10         N@5          N@10
  ------------------------- ------------ ------------ ------------ ------------
  Two-Stage                    0.0395       0.0610       0.0262       0.0331
  Naive E2E (STE)              0.0076       0.0134       0.0048       0.0067
  DIGER-w/ UD                **0.0440**   **0.0683**   **0.0294**   **0.0372**
  DIGER-w/o UD                 0.0424       0.0679       0.0283       0.0365
  -w/o Gumbel Noise            0.0168       0.0283       0.0104       0.0141
  -w/o soft update             0.0422       0.0650       0.0281       0.0354
  -w Gumbel tau annealing      0.0419       0.0654       0.0273       0.0348
  -w Gaussian Noise            0.0389       0.0620       0.0253       0.0327

  : Ablation of DIGER components on B-Shop Dataset. We omit other datasets due to page limitations. {#tab:ablation_components_beauty}

<figure id="fig:hyperparam_2x2" data-latex-placement="t">
<img src="figs/hyperparam.png" />
<figcaption>Hyperparameter analysis on B-Shop and I-Shop. We vary the hot-threshold <span class="math inline">\(r\)</span> and <span class="math inline">\(\lambda\)</span>, and report Recall@10 and NDCG@10.</figcaption>
</figure>

<figure id="fig:sid_drift_agreement" data-latex-placement="t">
<img src="figs/four_methods_drift_comparison.png" style="width:95.0%" />
<figcaption>Comparison of four semantic ID assignment methods over training epochs: (a) <strong>Incremental SID Drift</strong> measures the fraction of items whose semantic IDs change relative to the previous epoch; (b) <strong>Cumulative SID Drift</strong> measures the fraction of items whose semantic IDs differ from their initial values; (c) <strong>Train–Inference Agreement</strong> measures the fraction of items whose training-time sampled semantic IDs match the inference-time deterministic semantic IDs. Methods: <strong>DIGER (w/o UD)</strong>, <strong>DIGER (FrqUD)</strong>, <strong>DIGER (SDUD)</strong>, and <strong>STE</strong>.</figcaption>
</figure>

**Sensitivity to Uncertainty Decay hyperparameters.** We analyzed the sensitivity to $\lambda$, which controls when the uncertainty scale $\sigma$ approaches zero, and $r$, the hot-code threshold ratio in frequency-based decay. As shown in Figure [7](#fig:hyperparam_2x2){reference-type="ref" reference="fig:hyperparam_2x2"}, DIGER remains stable across a broad range of values. Very small $\lambda$ maintains excessive uncertainty late in training, while overly large values suppress early exploration; similarly, moderate $r$ effectively balances exploration and convergence, whereas extreme values weaken one of the two effects. Overall, performance variations remain limited within reasonable ranges, indicating that DIGER does not heavily rely on delicate hyperparameter tuning.

**Codebook capacity and semantic ID length.** We further studied the effect of codebook size $K$ and semantic ID length $m$, with results shown in Table [4](#tab:capacity_beauty){reference-type="ref" reference="tab:capacity_beauty"}. Performance peaks at $K=256$, while both smaller and larger codebooks lead to inferior results, reflecting a trade-off between representational capacity and optimization stability. Reducing $m$ to 2 causes a substantial performance drop, indicating insufficient compositional capacity, whereas increasing $m$ to 4 yields only marginal gains. Overall, $K=256$ and $m=3$ provide a favorable balance between expressivity and stable training.

Overall, we find that DIGER's effectiveness stems from the joint design of controlled stochastic code selection, soft codebook updates, and uncertainty decay. The method is robust to hyperparameter choices and exhibits predictable behavior with respect to codebook capacity and semantic ID length **(RQ3)**.

[]{#tab:capacity_beauty label="tab:capacity_beauty"}

+:---:+:---:+:----------:+:----------:+:----------:+:----------:+
| $K$ | $m$ | R@5        | R@10       | N@5        | N@10       |
|     |     |            |            |            |            |
|     |     |            |            |            |            |
+-----+-----+------------+------------+------------+------------+
| 128 | 3   | 0.0419     | 0.0655     | 0.0276     | 0.0352     |
+-----+-----+------------+------------+------------+------------+
| 256 | 3   | **0.0440** | **0.0683** | **0.0294** | **0.0372** |
+-----+-----+------------+------------+------------+------------+
| 512 | 3   | 0.0434     | 0.0660     | 0.0286     | 0.0359     |
+-----+-----+------------+------------+------------+------------+
| 256 | 2   | 0.0362     | 0.0566     | 0.0236     | 0.0301     |
+-----+-----+------------+------------+------------+------------+
| 256 | 3   | **0.0440** | **0.0683** | 0.0294     | 0.0372     |
+-----+-----+------------+------------+------------+------------+
| 256 | 4   | 0.0437     | 0.0673     | **0.0297** | **0.0373** |
+-----+-----+------------+------------+------------+------------+

: Effect of codebook capacity ($K$) and SID length ($m$) on B-Shop Dataset. {#tab:capacity_beauty}

# Semantic ID Dynamics and Stability (RQ4)

To answer **RQ4**, we analyzed how semantic ID (SID) assignments evolve during joint training and how uncertainty decay influences their stability, consistency, and codebook utilization. We focused on three aspects: SID drift over training, training--inference agreement, and the code usage distribution. Representative Results are reported on the B-Shop dataset. Other datasets are omitted due to page limit.

**SID drift during joint training.** To characterize how semantic IDs evolve, we measure both incremental SID drift, which captures epoch-to-epoch assignment changes, and cumulative SID drift, which measures deviations from the initial pretrained assignments. These two metrics reflect different aspects of SID dynamics and are not directly convertible. As shown in Figure [8](#fig:sid_drift_agreement){reference-type="ref" reference="fig:sid_drift_agreement"}, naive STE exhibits much larger and more abrupt incremental drift than all DIGER variants, particularly in early training, where a large fraction of items change their SIDs within a single epoch. This overly deterministic behavior leads to unstable optimization and is consistent with the observed collapse phenomena. In contrast, all DIGER variants evolve more gradually. While DIGER with uncertainty decay, especially FrqUD, shows larger cumulative drift, it remains below 40%, indicating that most semantic IDs are preserved and only selectively refined. DIGER without uncertainty decay exhibits the smallest cumulative drift, below 15%, suggesting limited adaptation. Importantly, variants with uncertainty decay consistently achieve better performance, supporting the benefit of allowing controlled SID changes during later-stage exploitation.

<figure id="fig:code_usage_heatmap" data-latex-placement="t">
<img src="figs/four_methods_final_heatmap.png" style="width:90.0%" />
<figcaption>Code usage distribution at the best checkpoint for four methods across three quantization layers. Each 16×16 grid visualizes the 256 codebook entries, with color intensity indicating usage probability.</figcaption>
</figure>

**Training--inference agreement.** Because Gumbel noise introduces stochasticity during training, we further examine the agreement between training-time sampled semantic IDs and inference-time deterministic (argmax) semantic IDs. As shown in Figure [8](#fig:sid_drift_agreement){reference-type="ref" reference="fig:sid_drift_agreement"}, STE achieves perfect agreement by construction, but this rigid determinism coincides with severe instability in semantic ID learning and poor recommendation performance. DIGER without uncertainty decay exhibits persistently low agreement, indicating a large mismatch between stochastic training assignments and deterministic inference behavior. In contrast, DIGER with uncertainty decay rapidly attains and maintains high agreement after a brief early phase. Notably, FrqUD enforces frequency-aware uncertainty from the beginning by applying stochastic sampling only to overused codes, leading to consistently high agreement throughout training, while SDUD gradually increases agreement by progressively reducing the Gumbel noise's standard deviation $\sigma$. Together, these results show that uncertainty decay effectively reconciles stochastic exploration with inference-time determinism, enabling stable and reliable joint optimization.

**Code usage distribution.** We further inspect the code usage distribution at the best checkpoint across all quantization layers, as shown in Figure [9](#fig:code_usage_heatmap){reference-type="ref" reference="fig:code_usage_heatmap"}. DIGER with uncertainty decay exhibits the most balanced utilization, where the majority of codes are frequently used across layers. DIGER without uncertainty decay shows moderate imbalance, while STE suffers from severe code collapse, with many codes rarely or never selected, especially in deeper layers. Notably, all methods exhibit relatively uniform usage at the first quantization layer, but differences become pronounced at higher layers, where uncertainty decay plays a critical role in preventing collapse and encouraging effective use of the codebooks.

Overall, SIDs evolve throughout training, and uncertainty decay makes this evolution stable and effective **(RQ4)**. It aligns training and inference assignments, prevents abrupt SID drift and code collapse, and promotes balanced code usage, enabling controlled refinement of semantic IDs with reliable inference behavior.

# Conclusions

This work revisits a key limitation in generative recommendation systems: semantic IDs are typically learned for reconstruction and then frozen, creating a mismatch between semantic indexing and the recommendation objective. Differentiable semantic IDs are therefore required to bridge this gap. However, the naive solution based on straight-through estimators (STE) suffers from severe code collapse issues. To address this issue, DIGER introduces differentiable semantic ID exploratory learning (DRIL), which supports effective SID exploration, together with two uncertainty decay strategies that guide a smooth transition from exploration to exploitation. DIGER stabilizes training, prevents semantic ID collapse, improves codebook utilization, and achieves competitive results on public benchmarks.

Looking ahead, DIGER opens several directions for future work. Differentiable semantic ID can be extended beyond item-side representations, such as learning user-side or interaction-level discrete structures. More generally, exploring alternative estimators and optimization strategies for discrete latent variables may further improve stability and expressivity. Finally, integrating differentiable semantic IDs with richer collaborative signals or large language model--based recommendation frameworks remains a promising avenue for advancing generative recommendation for jointly training SID and recommender.

# Theoretical Analysis {#sec:appendix}

#### Theoretical justification.

Let $\theta$ be the recommender parameters and $\phi$ be the semantic indexing parameters (codebooks). Let the target (recommendation) objective be $\mathcal{L}_{\mathrm{rec}}(\theta,\phi)$.

[]{#theorema1 label="theorema1"} Assume the two-stage scheme first selects $\phi$ from a subset $\mathcal{A}\subseteq\Phi$ (e.g., $\mathcal{A}=\arg\min_\phi \mathcal{L}_{\mathrm{aux}}(\phi)$ or the set of outputs of a pretraining routine), and then optimizes $\theta$ with $\phi$ fixed. Define the value function $g(\phi):=\inf_{\theta\in\Theta}\mathcal{L}_{\mathrm{rec}}(\theta,\phi)$. Then the best two-stage performance satisfies $J_{\mathrm{2st}}^\star=\inf_{\phi\in\mathcal{A}} g(\phi)$, $J_{\mathrm{e2e}}=\inf_{\phi\in\Phi} g(\phi),$ and hence $J_{\mathrm{e2e}}\le J_{\mathrm{2st}}^\star$. Moreover, if $g$ is continuous and $\mathcal{A}$ is compact and does not contain any global minimizer of $g$ over $\Phi$, then $J_{\mathrm{e2e}}<J_{\mathrm{2st}}^\star$.

*Proof.* The identities follow from definition of $g$ and the two-stage protocol. Since $\mathcal{A}\subseteq\Phi$, we have $\inf_{\phi\in\Phi}g(\phi)\le \inf_{\phi\in\mathcal{A}}g(\phi)$. The strict inequality under the stated conditions follows by the extreme value theorem and the assumption that $\mathcal{A}$ excludes all minimizers of $g$. ◻

[]{#theorema2 label="theorema2"} Assume there exists $\phi^\star \in \arg\min_{\phi}\min_{\theta}\mathcal{L}_{\mathrm{rec}}(\theta,\phi)$ and a (possibly different) $\phi_{\mathrm{aux}} \in \arg\min_{\phi}\mathcal{L}_{\mathrm{aux}}(\phi)$ with $\phi_{\mathrm{aux}}\neq \phi^\star$. Then there exist continuous losses $\mathcal{L}_{\mathrm{rec}}$ and $\mathcal{L}_{\mathrm{aux}}$ such that the optimal two-stage solution is strictly worse than the jointly optimized optimum, and the gap can be made arbitrarily large: 
$$
\inf_{\theta}\mathcal{L}_{\mathrm{rec}}(\theta,\phi_{\mathrm{aux}}) - \min_{\theta,\phi}\mathcal{L}_{\mathrm{rec}}(\theta,\phi) \ge M,
\quad \forall M>0.
$$

*Proof (constructive).* Take $\phi \in \mathbb{R}$ and define $\mathcal{L}_{\mathrm{aux}}(\phi) = (\phi-1)^2$, so $\phi_{\mathrm{aux}}=1$. Let $\mathcal{L}_{\mathrm{rec}}(\theta,\phi) = (\phi-0)^2 + \theta^2$, so the jointly optimized optimum is attained at $(\theta^\star,\phi^\star)=(0,0)$ with value $0$. The best two-stage value (freezing $\phi_{\mathrm{aux}}=1$) is $\inf_{\theta}\mathcal{L}_{\mathrm{rec}}(\theta,1)=1$. Scaling $\mathcal{L}_{\mathrm{rec}}$ by $M$ yields gap $M$. ◻

*Remark 1*. By Theorem [\[theorema1\]](#theorema1){reference-type="ref" reference="theorema1"}, two-stage training optimizes the recommendation loss over a restricted subset of indexing parameters. Theorem [\[theorema2\]](#theorema2){reference-type="ref" reference="theorema2"} shows that if this subset excludes the joint optimum due to objective mismatch, the resulting suboptimality can be arbitrarily large, even under exact optimization.

#### Noise/entropy and codebook utilization.

Let $q \in \Delta^{K-1}$ be the marginal code-usage distribution (e.g., $q_i=\mathbb{E}_{v}[y_i(v)]$), and define the effective number of used codes as $\mathrm{Eff}(q):=\exp(H(q))$ where $H(q)=-\sum_{i=1}^K q_i\log q_i$.

For any $K\ge 2$, $\mathrm{Eff}(q)$ is maximized uniquely at the uniform distribution $q_i=1/K$, achieving $\mathrm{Eff}(q)=K$. Equivalently, $H(q)\le \log K$ with equality iff $q$ is uniform.

*Proof.* This is the standard maximal-entropy property on the probability simplex: $H(q)$ is strictly concave on $\Delta^{K-1}$ and attains its maximum at the uniform distribution. ◻

*Remark 2*. Therefore, adding an entropy bonus that increases the entropy of assignments (or of the induced marginal $q$) has a direct, formally justified effect: it pushes the solution toward higher $\mathrm{Eff}(q)$, i.e., better codebook utilization. This is a property of the objective itself, independent of a particular optimizer.

# Derivation of the optimal $\sigma$. {#sec:derive_of_sigma}

Let 
$$
L_\sigma(\sigma)=\frac{L_{\mathrm{gen}}}{2(\sigma+\lambda)^2}+\log(\sigma+\lambda),
$$
 where $L_{\mathrm{gen}}$ and $\lambda$ are treated as constants w.r.t. $\sigma$. Differentiating w.r.t. $\sigma$ yields 
$$
\frac{\partial L_\sigma}{\partial \sigma}
=\frac{L_{\mathrm{gen}}}{2}\cdot(-2)(\sigma+\lambda)^{-3}+(\sigma+\lambda)^{-1}
=-\frac{L_{\mathrm{gen}}}{(\sigma+\lambda)^3}+\frac{1}{\sigma+\lambda}.
$$
 Setting $\partial L_\sigma/\partial \sigma=0$ and multiplying both sides by $(\sigma+\lambda)^3$ gives 
$$
-(L_{\mathrm{gen}})+(\sigma+\lambda)^2=0
\quad\Rightarrow\quad
(\sigma+\lambda)^2=L_{\mathrm{gen}}.
$$
 The domain of $\log(\sigma+\lambda)$ requires $\sigma+\lambda>0$, hence we take the positive root: 
$$
\sigma+\lambda=\sqrt{L_{\mathrm{gen}}}
\quad\Rightarrow\quad
\sigma^\star=\sqrt{L_{\mathrm{gen}}}-\lambda.
$$
 Finally, if we additionally enforce the practical constraint $\sigma\ge 0$, the closed-form solution becomes 
$$
\sigma^\star=\max\{0,\sqrt{L_{\mathrm{gen}}}-\lambda\}.
$$

[^1]: DIGER is metaphorically used as a digger that breaks through and opens a direct gradient pathway between the generative recommender and the semantic ID.

[^2]: In many Gumbel-Softmax applications (e.g., computer vision and speech) [jang2016categorical; @takida2022sq], the discrete token is not the end goal; it is a means to quantize/compress representations. Accordingly, prior work typically anneals the temperature $\tau$ so that assignments become increasingly one-hot. In our setting, however, the semantic ID itself is the target and must be produced as a discrete output at inference, so temperature annealing is less effective. We instead keep $\tau$ fixed and reduce the uncertainty toward zero. Empirically, varying $\tau$ has little effect on our results.

[^3]: Incorporating external collaborative embeddings can be viewed as a form of model ensembling or auxiliary information injection; exploring such hybridization is orthogonal to our focus and is therefore left as future work.
