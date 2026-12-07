# Introduction

Generative recommendation based on Semantic IDs (SIDs) has emerged as a promising approach for scaling recommender systems beyond conventional item-ID modeling [onerec]. The key idea is to encode each item as a compact sequence of discrete tokens (e.g., $[21,3,54]$), enabling autoregressive decoding, token-by-token, instead of predicting billions of atomic, unrelated item-IDs.

<figure id="fig:intro_motivation" data-latex-placement="t">
<embed src="figure/intro_motivation.pdf" style="width:100.0%" />
<figcaption> Illustration of a traditional semantic-centric SID-based generative recommendation pipeline. Item representations learned from foundation models are weakly aligned with collaborative prediction, and subsequent quantization does not account for sequential predictability in SID decoding, leading to high decoding uncertainty and suboptimal recommendation performance. </figcaption>
</figure>

Most existing SID pipelines follow a *semantic-centric* design [tiger; @letter; @eager; @unger]. Items are first embedded using (M)LLMs, then discretized via vector quantization (e.g., RQ-VAE [rqvae] or Hierarchical K-Means [vocabularyTree]), and finally used as tokens in generative recommenders. While effective for vocabulary compression, such pipelines introduce a fundamental *mismatch between SID tokenization and downstream recommender modeling*, manifesting in two core limitations (illustrated in Figure [1](#fig:intro_motivation){reference-type="ref" reference="fig:intro_motivation"}).

**(1) Misalignment in representation extraction.** Foundation models are primarily optimized for semantic similarity, which often conflicts with collaborative signals: Items that frequently co-occur in user behaviors (e.g., snacks and balloons for parties) may be far apart in semantic or visual properties. Even with collaboration-oriented fine-tuning [lcrec; @letter; @eager; @unger], semantic and collaborative objectives inherently impose competing geometric constraints. In practice, this leads to a compromised embedding structure that is neither semantically clean nor optimally aligned with recommender objectives.

Further, continuously injecting collaborative signals into large semantic encoders incurs substantial training costs [onerec; @onesearch], and there is **no principled way to assess** whether the learned embeddings are suitable for recommendation-oriented SID tokenization, since they are optimized indirectly via semantic objectives.

**(2) Existing quantization methods weaken sequential predictability.** Existing methods typically emphasize either reconstruction fidelity or hierarchical structures, but fail to jointly consider both. In hierarchical encoding pipelines [eager; @unger; @seater], child indices are often assigned *locally*, *arbitrarily*, and *independently* under each parent. For example, items with substantially different semantics may share the same second-level token "1" in codes $(2,1,5)$ and $(9,1,7)$. Since the embedding associated with token "1" is shared across all items assigned to that index, this leads to multimodality and high semantic ambiguity, thus lowering the reconstruction fidelity (see theoretical analysis in Section [3.3](#sec:method_gaoq){reference-type="ref" reference="sec:method_gaoq"}). Conversely, reconstruction-driven quantizers [tiger; @etegrec; @forge; @onesearch] such as RQ-VAE or RQ-Kmeans optimize the reconstruction error but are agnostic to sequential index dependency across code levels. As a result, the two design choices produce SID sequences that either suffer from high reconstruction error (information loss) or are unfriendly to autoregressive modeling, degrading downstream generative recommendation.

Diverging from the *semantic-centric* paradigm, we rethink representation learning and quantization from an *information-theoretic* perspective. In the representation learning stage, ReSID maximizes the mutual information between a collaboratively sequential-contextualized representation and the semantic-rich target item features, ensuring that the task-relevant information is preserved for downstream recommendation. In the quantization stage, ReSID jointly minimizes reconstruction entropy of the discrete codes and prefix-conditional entropy along the SID sequence using non-parameterized methods, thereby improving predictability in SID-based generative recommendation while reducing computational costs. Our contributions are summarized as follows:

*(1) Recommendation-native representation learning.* We introduce *Field-Aware Masked Auto-Encoding (FAMAE)*, which learns item embeddings by predicting masked structured features conditioned on the user history. Guided by our information-theoretic analysis, FAMAE preserves recommendation-sufficient information for SIDs and enables intrinsic, task-aware metrics for embedding quality.

*(2) Objective-aligned SID quantization.* We propose *Globally Aligned Orthogonal Quantization (GAOQ)*, which jointly reduces reconstruction errors and prefix-conditional uncertainty in SIDs. By enforcing globally consistent indexing across hierarchical levels, GAOQ produces compact codes that improve predictability in sequential decoding.

*(3) Strong and consistent empirical results.* Across **ten** public datasets, ReSID consistently outperforms strong sequential recommenders and SOTA SID-based generative models, achieving over 10% relative improvement while reducing tokenization costs by up to 122$\times$ on million-scale datasets. These results show that effective SID construction does not require heavy foundation models, enabling a scalable and adaptable solution for large-scale systems.

<figure id="fig:method_resid" data-latex-placement="t">
<embed src="figure/method_resid.pdf" style="width:90.0%" />
<figcaption> Overview of ReSID. FAMAE learns recommendation-sufficient field-level item representations via masked field prediction, and GAOQ discretizes them into compact, autoregressive-decoding-friendly SIDs via global alignment. </figcaption>
</figure>

# Rethinking SID Pipeline {#sec:rethinking_sid_pipeline}

## Problem Definition and Notations

We consider a sequential recommendation setting that predicts the target item $i_T$ given the user's history $H=(i_1,\dots,i_{T-1})$, where the index $t$ denotes the chronological order of interactions. Each item at position $t$ is associated with a set of raw metadata $X_t$ (e.g., text, images, or other unstructured contents) and a set of structured feature fields $F_t=\{f_t^{(1)},\dots,f_t^{(J)}\}$ engineered from the interaction data and metadata $X_t$, where $f_t^{(k)}$ denotes the $k$-th feature field of $i_t$. A SID-based generative recommender extends this setting by replacing $i_t$'s identifier with a finite-length SID sequence $C_{t}=(c_1,\dots,c_L)$. It mainly includes three components: (i) an encoder $E_{\theta}$, parameterized by $\theta$, which maps $X_t$ of item $i_t$ to a continuous representation $\mathbf{z}_t$; (ii) a quantizer $Q$, which discretizes $\mathbf{z}_t$ into $C_{t}$; and (iii) a generative model $G_{\phi}$, parameterized by $\phi$, which predicts the target SID, $Y=C_T$, conditioned on the user history.

From an end-to-end perspective, the ideal learning objective can be written as: 
$$
\min_{\theta,\phi,Q}\mathbb{E}_{H,X,Y}\big[\mathcal{L}( Y,(G_{\phi} \circ Q \circ E_{\theta})( (X_t)_{t=1}^{T-1} )) \big],
$$
 where $\mathcal{L}(\cdot)$ denotes the cross-entropy loss.

## The Three-Stage SID Pipeline

A fundamental challenge in SID-based generative recommendation lies in the *self-referential nature of supervision*. The SIDs produced by the quantizer $Q$ are used as training targets $Y$ for the generative model $G_{\phi}$. Consequently, the quality and semantic consistency of the supervision signal are entirely determined by the upstream encoder--quantizer pair. If the generated SIDs are noisy, misaligned with collaborative signals, or semantically inconsistent, the generative model is forced to learn from a distorted target distribution, with no mechanism for downstream correction.

As a result, existing methods adopt a three-stage pipeline: (i) representation learning (**E-stage**), (ii) discretization into SIDs (**Q-stage**), and (iii) autoregressive modeling on SID sequences (**G-stage**). Information is inevitably compressed across these stages; therefore, the effectiveness of SID-based generation critically depends on whether the intermediate representations and SID codes preserve information that is predictive of downstream generative recommendation.

## Design Principles for Effective SID Tokenization

Building on the above discussions, we argue that an effective SID pipeline should follow two principled design criteria.

**First**, the E-stage should be *collaboration-dominant*: representations must be primarily shaped by user interaction signals, with semantic information serving only as auxiliary contexts. Since discretization is inherently information-losing, ensuring that task-relevant collaborative information dominates the representation is critical to prevent it from being blurred or discarded in the Q-stage. Accordingly, representation quality should be evaluated using **task-aware metrics** that monitor the preservation of both *recommendation-relevant information* and *semantic fidelity*.

**Second**, the Q-stage should preserve as much task-relevant information as possible while explicitly encouraging a sequentially predictable structure in the resulting code sequences. In particular, SID quantization should not only minimize *reconstruction distortion*, but also reduce intrinsic *uncertainty in autoregressive decoding* by promoting sequentially predictable and semantically stable codes.

Together, these principles align the representation learning and quantization with the information requirements of downstream generative recommendation.

# Methodology

We present ReSID, a recommendation-native SID framework that redesigns both representation learning and quantization from an *information-theoretic* perspective. ReSID consists of two components: *(1) Field-Aware Masked Auto-Encoding (FAMAE)* for learning collaboration-dominant item representations, and *(2) Globally Aligned Orthogonal Quantization (GAOQ)* for constructing compact and autoregressive-decoding-friendly SIDs. The overall pipeline is illustrated in Figure [2](#fig:method_resid){reference-type="ref" reference="fig:method_resid"}.

## Field-Aware Masked Auto-Encoding

**Motivation.** The goal of the E-stage is to learn item representations that are *recommendation-sufficient*, with semantic similarity playing a secondary role. Most existing SID approaches [onerec; @onesearch] ground structured, feature-engineered information into texts or multimodal inputs and then extract embeddings using foundation models. This semantic grounding dilutes task-relevant collaborative signals and makes them particularly vulnerable to information loss during subsequent quantization.

From a recommendation-native perspective, structured information should instead be grounded directly in its native symbols: the engineered feature fields. This design follows a *standard modeling assumption* widely adopted in recommender systems, namely that the prediction target is conditionally independent of raw item metadata given sufficient structured features and user contexts: $Y \perp\!\!\!\perp X \mid (F_T , H)$. This assumption underlies most feature-based recommendation formulations, where long-established feature engineering and interaction modeling are treated as sufficient statistics for predicting user behaviors. FAMAE explicitly builds on this premise to align representation learning with the information requirements of the downstream generative recommendation.

**FAMAE Objective.** FAMAE trains a Transformer encoder using a field-aware masked prediction objective. Given a target item at position $T$, a random subset of its feature fields is masked, and the model is trained to predict the masked fields conditioned on the remaining fields and the user history. Formally, the training objective is: 
$$
\mathcal{L}_{\mathrm{FAMAE}}(\theta) = \mathbb{E}_{\mathcal{M} \sim \pi}\Big[\sum_{k\in\mathcal{M}} \alpha_k \cdot \Big(- \log q_{\theta,k}(f_T^{(k)} \mid \mathbf{h}_{T})\Big)\Big],
$$
 where $\mathcal{M}$ is the set of masked fields sampled from masking policy $\pi$, and $\mathbf{h}_T=g_{\theta}((F_{i})_{i=1}^{T-1},\{f_T^{(j)}\}_{j\notin\mathcal{M}})$ is the contextualized latent representation produced by the Transformer encoder $g_{\theta}$ at position $T$, and $\alpha_k$ controls the relative importance of different feature fields. The term $q_{\theta,k}(\cdot \mid \mathbf{h})$ denotes the model's predictive distribution of a field given hidden state $\mathbf{h}$, and is given as: 
$$
q_{\theta,k}(f_T^{(k)} \mid \mathbf{h}) =
    \frac{\exp\!\left(\mathcal{K}(\mathbf{h}, \mathbf{e}_{T}^{(k)})\right)}
    {\sum_{v \in \mathcal{V}_k} \exp\!\left(\mathcal{K}(\mathbf{h}, \mathbf{e}_{v}^{(k)})\right)},
$$
 where $\mathbf{e}_{T}^{(k)}$ denotes the embedding for field $k$ after embedding lookup $\mathbf{e}_{T}^{(k)}=emb_{\theta}(f_T^{(k)})$, $\mathcal{K}$ denotes scaled cosine similarity, $\mathcal{K}(\cdot,\cdot)=\sqrt{d}\cdot cos(\cdot,\cdot)$, and $\mathcal{V}_k$ is the vocabulary of field $k$. Note that with a mild abuse of notation, we use $\theta$ as the whole parameters of the FAMAE encoder which consists of embedding layer $emb_{\theta}$ and Transformer $g_{\theta}$.

Unlike traditional semantic auto-encoding, this objective enforces separable, field-level supervision, encouraging the representation to retain *fine-grained and task-relevant spatial structures* that are robust under the discretization.

**Information-Theoretic Interpretation.** Although FAMAE is implemented as a supervised masked prediction loss, it admits a natural information-theoretic interpretation. Minimizing the FAMAE loss increases a variational lower bound on the mutual information between the learned representation and $F_T$. Formally, we have the following proposition:

**Proposition 1** (Predictive Sufficiency Proxy). *Consider a masking policy $\pi$ and field weights $\alpha_k \ge 0$. Let $w_k=\alpha_k \Pr_{\mathcal{M} \sim \pi}(k\in \mathcal{M})$, then 
$$
\sum_{k=1}^J w_k I(\mathbf{h}_T;f_T^{(k)}) \ge \sum_{k=1}^J w_k H(f_T^{(k)}) - \mathcal{L}_{\mathrm{FAMAE}}(\theta).
$$
 In particular, minimizing $\mathcal{L}_{\mathrm{FAMAE}}$ increases the right-hand side, which is a variational lower bound on the mask-weighted mutual information between bottleneck $\mathbf{h}_T$ and the target item's features.*

This proposition has two main implications for FAMAE.

**(1) Predictive Sufficiency.** In FAMAE optimization, the learned representation $\mathbf{h}_T$ compresses information from $F_T$ and $H$, serving as the sufficient statistic if it is used by the downstream models to predict any target $Y$, given $Y\perp\!\!\!\perp X \mid (F_T , H)$. In other words, FAMAE provides a principled proxy for learning representations that preserve the task-relevant information necessary for downstream recommendation, *independent of the design of the Q-stage*.

**(2) Predictive Superiority.** Prior sequential recommenders (e.g., SASRec [sasrec]) are trained with a single-label objective that predicts the fused representation of the next item's features, which can be viewed as a deterministic coarsening $\mathbf{u}_T=f(F_T)$ of the underlying structured feature vectors. The *Data Processing Inequality* implies $I(\mathbf{h}_T;\mathbf{u}_T)\le I(\mathbf{h}_T;F_T)=\sum_{k=1}^J I(\mathbf{h}_T;f_T^{(k)} \mid F_T^{(<k)})$. Equality holds only if $\mathbf{u}_T$ is a sufficient statistic of $F_T$ for predicting $\mathbf{h}_T$, a condition that rarely holds when heterogeneous item fields are fused with non-invertible operators (e.g., pooling or MLP fusion), which discard field identity and fine-grained structures.

Moreover, *mutual predictability* among multiple structured fields naturally retains task-relevant semantic structures (e.g., category hierarchy and attribute constraints), which complements collaborative signals with **necessary semantic structures** rather than competing with them. This makes FAMAE particularly suitable as a recommendation-native pretraining objective for the SID construction.

**Item Representation Extraction.** Notably, the contextual representation $\mathbf{h}_T$ is not suitable for the SID quantization, as it entangles item information with the user history. Since $\mathbf{h}_T$ is a deterministic function of the field-level item embeddings $\mathbf{e}_T$ and the user history $H$, the *Data Processing Inequality* implies $I(\mathbf{e}_T;F_T) \ge I(\mathbf{h}_T;F_T)$, under the data-processing chain $(F_T\rightarrow \mathbf{e}_T \rightarrow \mathbf{h}_T)$. This indicates that $\mathbf{e}_T$ preserves at least as much information about the target item's structured features $F_T$ as $\mathbf{h}_T$, while remaining independent of user-specific contexts and retaining sufficient task-relevant information for predicting the downstream target $Y$. $\mathbf{e}_T$ provides a more appropriate, task-sufficient basis for the SID construction.

**Implementations.** The encoder takes a sequence of items as input, where the first $T-1$ items correspond to the user's interaction history and the last item serves as the prediction target. For each position, embeddings of all structured feature fields (including item-ID and side information), together with a learnable positional encoding $\mathbf{p}$, are aggregated via sum pooling to form the input token representation. The resulting sequence is then fed into a Transformer backbone with the bidirectional self-attention. We adopt a two-level random masking strategy for the target item. First, we uniformly sample an integer $K\sim U\{1,\dots,J\}$. Second, we randomly select a subset of $K$ fields $\mathcal{M}_K$ to be masked.

To preserve field identity during prediction, we introduce *field-specific* learnable mask tokens $\{\mathbf{m}_1,\dots,\mathbf{m}_J\}$, where each $\mathbf{m}_j$ corresponds to a field $f^{(j)}$. For a masked field, its embedding is replaced by the corresponding mask token.

As a result, the transformer input of the target item is constructed by: 
$$
\tilde{\mathbf{e}}_T=\mathbf{p}_T+\sum_{j=1}^{J}\mathbf{e}_T^{(j)},
    \quad \mathbf{e}_T^{(j)}=
    \begin{cases}
        \mathbf{m}_j, & j\in \mathcal{M}_K,\\
        emb_{\theta}(f_T^{(j)}), & j \notin \mathcal{M}_K.
    \end{cases}
$$

We construct the final representation for each item by concatenating the embeddings of all its corresponding feature fields learned by FAMAE $\operatorname{concat}(\{\mathbf{e}^{(j)}\}_{j=1}^{J})$, which serves as the input to the subsequent SID quantization stage.

## Task-Aware Metrics for Embedding Quality {#sec:metrics}

Existing SID pipelines lack principled, task-aware metrics for evaluating the quality of item representations learned in the E-stage, independent of the downstream Q-stage and G-stage. To address this gap, we introduce two complementary proxy metrics that measure how well the FAMAE embeddings preserve different types of information required.

**Metric 1: Collaborative Modeling Capability.** We measure target item prediction accuracy under *full-field masking*, where all structured feature fields of the target item are masked and prediction relies solely on the user history and learned embedding space. From an information-theoretic perspective, this metric evaluates whether the learned representations are sufficient to mediate the conditional dependence between the user history $H$ and target item $F_T$, i.e., whether the predictive information required to infer $F_T$ from $H$ is preserved and accessible through the embeddings.

**Metric 2: Discriminative Semantics and Spatial Structure.** We measure item-ID prediction accuracy under *single-field masking*, where only the item-ID field is masked. This metric evaluates whether the structured feature embeddings contain sufficient discriminative semantic information---such as category hierarchy and attribute entailment---to distinguish individual items. It serves as a proxy for assessing whether the learned representation space preserves fine-grained semantic structures required for constructing informative and stable Semantic IDs.

Together, these metrics capture complementary aspects of the embedding quality: collaborative predictability and discriminative semantic structures. Empirically (Figure [3](#fig:exp_metric_corr){reference-type="ref" reference="fig:exp_metric_corr"}), representations that perform well on both metrics consistently yield higher-quality Semantic IDs and improved downstream generative recommendation performance.

## Globally Aligned Orthogonal Quantization {#sec:method_gaoq}

**Ideal Objective for SID Quantization.** Although the downstream generator predicts $c_l$ conditioned on $(C_{(<l)}, H)$, user history $H$ is not accessible in Q-stage. Therefore, the quantizer should be designed to produce codes that are intrinsically autoregressive-decoding-friendly, independent of $H$. From an information-theoretic perspective, an effective SID quantizer should satisfy three desiderata: (i) low global reconstruction distortion under the discrete bottleneck, (ii) high semantic contribution from each individual code, and (iii) low prefix-conditional uncertainty to facilitate sequential prediction. These requirements can be formalized as: 
$$
\begin{aligned}
    \min_Q  H(\mathbf{z} \mid C)
    &+ \mu \sum_l H(\mathbf{z} \mid c_l) + \lambda \sum_l H(c_l \mid C_{(<l)})
    ,  \\
    &\text{s.t. } H(c_l)\approx \log |c_l|.
\end{aligned}
$$
 where $H(\mathbf{z} \mid C)$ measures the overall reconstruction uncertainty from the full SID sequence, $H(\mathbf{z} \mid c_l)$ forces each code to be individually informative and prefix-invariant, and $H(c_l \mid C_{(<l)})$ captures the intrinsic branching uncertainty faced by an autoregressive decoder, serving as an upper bound on the decoding entropy of the downstream recommender: $H(c_l \mid C_{(<l)},H)\le H(c_l \mid C_{(<l)})$. The entropy constraint ensures uniformly distributed marginal codes for each layer $l$, preventing index collapse.

We next examine how existing quantization schemes violate these principles, before introducing GAOQ.

**Misalignment of RQ-style Quantization.** RQ-VAE and RQ-Kmeans only optimize overall reconstruction loss under a discrete bottleneck, often with entropy regularization to encourage balanced code usage. However, their objectives are agnostic to the autoregressive nature of SID decoding. In particular, standard residual quantization assigns codes independently across levels and does not explicitly constrain prefix-conditional uncertainty $H(c_l \mid C_{(<l)})$, nor does it encourage individual codes to carry meaningful semantic information as measured by $H(\mathbf{z} \mid c_l)$. As a result, such methods can achieve low overall reconstruction distortion and balanced marginal usage, yet still produce code sequences that are unstable and difficult to predict sequentially, degrading downstream autoregressive SID modeling.

**Limitations of Hierarchical K-Means with Local Indexing.** Hierarchical K-Means introduces a tree-structured code by path-dependent branching, which can partially reduce prefix-conditional uncertainty $H(c_l \mid C_{(<l)})$. However, existing hierarchical schemes typically assign child indices *independently* and *locally* within each parent node. As a result, the same code index may correspond to different semantic directions under different prefixes (Figure [8](#fig:appx_compare){reference-type="ref" reference="fig:appx_compare"}).

This issue can be formalized via the decomposition below: 
$$
H(\mathbf{z} \mid c_l)=H(\mathbf{z} \mid c_l,C_{(<l)}) + I(\mathbf{z};C_{(<l)} \mid c_l).
$$
 Local indexing increases the prefix-dependent ambiguity term $I(\mathbf{z};C_{(<l)} \mid c_l)$, since the same index at level $l$ can correspond to different semantic directions under different prefixes. This means that the semantic interpretation of a code *depends heavily on its prefix*. Though hierarchical refinement typically reduces the term $H(\mathbf{z} \mid c_l,C_{(<l)})$, the increase in $I(\mathbf{z};C_{(<l)} \mid c_l)$ can offset this gain, leading to larger $H(\mathbf{z} \mid c_l)$. Consequently, individual codes become less informative and less prefix-invariant, which harms both code-level semantic stability and downstream decoding.

**GAOQ Design.** GAOQ is designed to jointly optimize all three objectives in Eqn. [\[equation:obj\]](#equation:obj){reference-type="eqref" reference="equation:obj"} by combining hierarchical vector quantization with globally aligned indexing.

First, GAOQ reduces prefix-conditional uncertainty $H(c_l \mid C_{(<l)})$ through hierarchical vector quantization, where each level refines the partition of the representation space. Conditioning on deeper codes progressively shrinks the conditional variance of $\mathbf{z}$, which also contributes to lowering the global reconstruction uncertainty $H(\mathbf{z} \mid C)$.

Second, GAOQ explicitly targets prefix-dependent ambiguity $I(\mathbf{z};C_{(<l)} \mid c_l)$ by enforcing global alignment of code indices. At each level, child cluster centroids are first centered by subtracting their parent centroid, aligning cross-prefix representations to a common origin. We then introduce a set of approximately orthogonal reference directions shared across all parent nodes. Code indices are assigned by matching these centered vectors to the reference directions using Hungarian Matching based on cosine similarity. This procedure ensures that the same index within each level corresponds to a consistent semantic direction across different prefixes. This reduces both $I(\mathbf{z};C_{(<l)} \mid c_l)$ and $H(\mathbf{z} \mid c_l,C_{(<l)})$ and leads to lower $\sum_l H(\mathbf{z} \mid c_l)$.

Together, GAOQ minimizes all three terms in Eqn. [\[equation:obj\]](#equation:obj){reference-type="eqref" reference="equation:obj"} while enforcing the entropy constraint on $H(c_l)$ via balanced K-Means. As a result, it produces compact, semantically stable, and autoregression-friendly SIDs that preserve task-relevant information for downstream generative recommendation. See Algorithm [\[alg1\]](#alg1){reference-type="ref" reference="alg1"} in the appendix for more details.

# Experimental Settings

We conduct extensive experiments to evaluate the effectiveness, interpretability, and efficiency of ReSID.

Specifically, we seek to answer the following **Research Questions**: **(i)** Does ReSID outperform strong sequential and SID-based baselines when side information is accessible? **(ii)** How do FAMAE and GAOQ individually contribute to the overall performance? **(iii)** Do the proposed task-aware embedding metrics reliably predict downstream SID performance? **(iv)** Does ReSID improve the efficiency of SID tokenization relative to existing SID pipelines?

**Datasets.** We evaluate ReSID on **ten** subsets of the Amazon-2023 review dataset [amazon2023], including *Musical Instruments*, *Video Games*, *Industrial & Scientific*, *Baby Products*, *Arts, Crafts & Sewing*, *Sports & Outdoors*, *Toys & Games*, *Health & Household*, *Beauty & Personal Care*, and *Books*. We follow standard practice [letter; @eager; @etegrec] to preprocess the datasets. See detailed preprocessing steps and dataset statistics in Appendix [10](#sec:appendix_dataset){reference-type="ref" reference="sec:appendix_dataset"}.

**Fair comparison between SID- and item-ID-based recommendation.** A critical but often overlooked confounder in prior SID evaluations is that *SID pipelines typically exploit rich item metadata, while sequential baselines are trained with item-IDs only*---making reported gains difficult to attribute to the modeling paradigm itself. Based on this, we choose our baselines as follows.

**Compared Methods.** We compare ReSID with three categories of baselines: *(i) Sequential recommenders (item-ID-only):* HGN [hgn], SASRec [sasrec], BERT4Rec [bert4rec], and S^3^-Rec [s3rec]. *(ii) Sequential recommenders with structured features:* the corresponding $^*$ variants (e.g., HGN$^*$) of the above models augmented with side-info fields. *(iii) SID-based generative recommenders:* TIGER [tiger], LETTER [letter], EAGER [eager], UNGER [unger], and ETEGRec [etegrec], which tokenize items into SIDs and perform autoregressive generation. Detailed descriptions are provided in Appendix [11](#sec:appendix_baseline){reference-type="ref" reference="sec:appendix_baseline"}. Implementation details and hyperparameter settings are provided in Appendix [12](#sec:appendix_implement){reference-type="ref" reference="sec:appendix_implement"}.

**Evaluation Settings.** Following prior work [tiger; @letter; @etegrec], we evaluate recommendation performance using Recall@K and NDCG@K with $K \in \{5, 10\}$. We adopt the leave-one-out protocol in which each user's last interaction is used for testing and the second-to-last for validation.

# Experimental Results

## Overall Results under Fair Comparison {#sec:overall_res}

Table [\[tab:exp_main_results_summary\]](#tab:exp_main_results_summary){reference-type="ref" reference="tab:exp_main_results_summary"} reports overall average relative improvements of ReSID over baselines on ten Amazon-2023 subsets (full results in Appendix [13](#sec:appendix_main_results){reference-type="ref" reference="sec:appendix_main_results"}). We have the following observations.

**5.1.1 Overall performance.** ReSID consistently achieves the best performance across all metrics and datasets. To the best of our knowledge, ReSID is the first SID-based method that consistently outperforms strong item-ID--based sequential recommenders even when they are augmented with structured side information.

**5.1.2 Impact of structured features on sequential baselines.** Augmenting sequential recommenders with structured feature fields yields substantial gains: models such as SASRec$^{*}$ and BERT4Rec$^{*}$ significantly outperform their ID-only variants and often match or exceed prior SID-based pipelines. This indicates that many previously reported SID improvements arise from *additional side information* rather than the tokenization paradigm itself, highlighting the importance of matching side-info augmentations for fairness.

**5.1.3 ReSID vs. prior SID-based methods.** Compared with the best SID baseline, LETTER, ReSID achieves average improvements of **16.0%**/**13.8%** on Recall@5/10 and **16.2%**/**14.9%** on NDCG@5/10. In contrast, prior SID methods are on par with and often inferior to SASRec$^{*}$. These show that effective SID tokenization needs objective alignment throughout E-, Q-, and G-stages, and validate ReSID's successful shift beyond semantic-centric paradigms.

**5.1.4 Effect of collaborative signal injection.** Methods that incorporate collaborative signals during SID tokenization (LETTER, ReSID) consistently outperform purely semantic tokenizers such as TIGER. ReSID further improves over LETTER by preserving collaborative information *throughout* both representation learning and quantization, rather than balancing it with semantic objectives as in LETTER, EAGER, and UNGER. These results suggest that maintaining collaborative structures is more critical for reducing autoregressive decoding uncertainty, while ReSID retains only the minimal necessary semantics through structured, feature-based representation learning with FAMAE.

**5.1.5 "End-to-end" SID learning is suboptimal.** ETEGRec, which jointly optimizes SID tokenization and downstream recommendation loss, underperforms ReSID significantly despite its tighter coupling. This supports our analysis (Sec. [2](#sec:rethinking_sid_pipeline){reference-type="ref" reference="sec:rethinking_sid_pipeline"}) that end-to-end SID supervision is inherently unstable: since SIDs serve as both intermediate representations and training targets, directly backpropagating task loss through the quantization stage can distort the code space. ReSID avoids this pitfall by decoupling representation learning, quantization, and recommender stages, yielding more stable and predictive tokenization.

## Ablation Study

To disentangle the contributions of the E-stage (FAMAE) and the Q-stage (GAOQ), we conduct ablations on three Amazon-2023 datasets and report results in Table [\[tab:exp_ablation_summary\]](#tab:exp_ablation_summary){reference-type="ref" reference="tab:exp_ablation_summary"}.

**Variants.** We consider the following controlled replacements. *E-stage ablations* (GAOQ fixed): (1) **E1** (LLM w/ GAOQ): replacing FAMAE with LLM embeddings; (2) **E2** (SASRec w/ GAOQ): replacing FAMAE with SASRec representations (collaborative-centric); (3) **E3** (BERT4Rec w/ GAOQ): replacing FAMAE with BERT4Rec representations; *Q-stage ablations* (FAMAE fixed): (4) **Q1** (FAMAE w/ RQ-VAE): replacing GAOQ with RQ-VAE; (5) **Q2** (FAMAE w/ Hierarchical K-Means). We compare these variants with **ReSID**. The full results are shown in Table [\[tab:appx_ablation\]](#tab:appx_ablation){reference-type="ref" reference="tab:appx_ablation"}.

**Observations.** ReSID consistently outperforms all ablated variants. Compared with E1--E3, ReSID yields substantial gains, validating the *predictive sufficiency* analysis of FAMAE: neither purely semantic embeddings nor purely collaborative representations are sufficient for downstream SID-based recommendation tasks. ReSID's advantage over E2 and E3 further supports the importance of preserving structured feature identity, which is lost in standard sequence encoders, supporting our *predictive superiority* analysis.

On the quantization side, ReSID outperforms Q1, confirming that GAOQ better reduces autoregressive decoding uncertainty than RQ-VAE, and that minimizing reconstruction error alone is insufficient for downstream tasks. ReSID outperforms Q2, demonstrating the necessity of global index alignment to reduce the reconstruction error and index ambiguity beyond the locally indexed hierarchical K-Means.

Overall, the strongest results are obtained when recommendation-native representations and globally aligned quantization are combined to preserve task-relevant information while improving sequential predictability.

## Item Embedding Quality Metrics

As introduced in Sec. [3.2](#sec:metrics){reference-type="ref" reference="sec:metrics"}, we evaluate whether the proposed task-aware proxy metrics reflect downstream SID performance. We conduct experiments on two datasets, *Musical Instruments* and *Baby Products*, tracking Metric 1 and Metric 2 at multiple checkpoints during FAMAE training and examining their relationship with downstream results under a fixed Q/G-stage setup.

Specifically, for each dataset, we select several intermediate checkpoints, freeze the learned item embeddings, construct SIDs using the same GAOQ quantizer, and train an identical SID generator. As shown in Fig. [3](#fig:exp_metric_corr){reference-type="ref" reference="fig:exp_metric_corr"}, downstream R@10 consistently increases as both metrics improve across both datasets, indicating a strong positive association between embedding quality and SID performance. These results demonstrate that the proposed metrics serve as lightweight, task-aware diagnostics for E-stage FAMAE representations without requiring repeated end-to-end retraining.

<figure id="fig:exp_metric_corr" data-latex-placement="t">
<p><embed src="figure/exp_metric_corr_MI.pdf" style="width:48.0%" /> <embed src="figure/exp_metric_corr_BP.pdf" style="width:48.0%" /></p>
<figcaption> Downstream R@10 at selected FAMAE training steps plotted against Metric 1 (R@10 of the target item when all fields are masked). The right y-axis shows the corresponding Metric 2 (R@10 of the target item-ID when only the item-ID field is masked). Left: <em>Musical Instruments</em>. Right: <em>Baby Products</em>. </figcaption>
</figure>

## Efficiency of SID Tokenization

We evaluate SID tokenization efficiency by measuring the wall-clock runtime of the *quantization stage* under the same hardware setting, reported in Table [\[tab:exp_wall_clock\]](#tab:exp_wall_clock){reference-type="ref" reference="tab:exp_wall_clock"}. We compare ReSID with TIGER and LETTER as representative *training-based* SID methods: TIGER relies on purely semantic tokenization, while LETTER injects collaborative signals through RQ-VAE training and represents the strongest prior baseline.

ReSID is the most efficient tokenizer among all compared methods. LETTER is the slowest, requiring **77$\times$--122$\times$** more time than ReSID due to its expensive optimization-based tokenizer training. TIGER is also slower, incurring approximately a **5$\times$** overhead relative to ReSID. These results demonstrate that ReSID improves not only recommendation effectiveness but also the computational efficiency and practicality of SID tokenization at scale.

We omit the runtime of the representation learning. FAMAE can be trained efficiently, with a cost comparable to light sequential models like SASRec. In contrast, prior SID pipelines rely on heterogeneous encoders (e.g., pretrained sequential models and large foundation models) whose costs are either amortized or unspecified, making a fair and meaningful time comparison difficult.

## Additional Experimental Results

Due to space constraints, we report additional experimental analyses in the appendix. Specifically: (1) Section [14](#sec:sensitivity_branching){reference-type="ref" reference="sec:sensitivity_branching"} studies ReSID's sensitivity to key hyperparameters; (2) Section [15](#sec:scaling_law_result){reference-type="ref" reference="sec:scaling_law_result"} shows that SIDs produced by ReSID exhibit more favorable scaling behavior than semantic-centric tokenizers; (3) Section [16](#sec:embedding_visual){reference-type="ref" reference="sec:embedding_visual"} visualizes item embeddings learned by FAMAE, demonstrating that FAMAE uniquely preserves both task-relevant semantic structures and collaborative patterns; (4) Section [17](#sec:task_align_analysis_famae){reference-type="ref" reference="sec:task_align_analysis_famae"} validates how FAMAE's design aligns with downstream sequential decoding objectives; (5) Section [18.1](#sec:GAOQ_lower_ambiguity){reference-type="ref" reference="sec:GAOQ_lower_ambiguity"} provides direct evidence that GAOQ reduces reconstruction ambiguity through global index alignment.

# Limitations and Future Work

While FAMAE provides task-aware metrics for embedding quality, principled diagnostics for GAOQ remain an open challenge. Moreover, although ReSID improves SID construction, SID-based generative models converge substantially more slowly (tens of times) than item-ID-based methods such as SASRec. We leave them for future work.

# Conclusion

We introduce **ReSID**, a principled recommendation-native SID framework that aligns representation learning and quantization objectives with the information requirements of generative recommendation. Through FAMAE and GAOQ, ReSID produces compact and predictable SIDs efficiently without foundation models. Both theoretical analysis and extensive empirical results demonstrate the superiority of ReSID, which, to the best of our knowledge, is the first SID-based approach to outperform strong item-ID baselines augmented with side information.

# Acknowledgements {#acknowledgements .unnumbered}

This paper is partially supported by National Natural Science Foundation of China (NO. U23A20313, 62372471) and The Science Foundation for Distinguished Young Scholars of Hunan Province (NO. 2023JJ10080). We are grateful for resources from the High Performance Computing Center of Central South University.

# Impact Statement {#impact-statement .unnumbered}

This paper advances machine learning for recommender systems, specifically in representation learning and discrete tokenization for recommender systems. The techniques proposed are methodological in nature and are intended to improve the performance and scalability of recommendation models. We do not foresee any significant negative societal or ethical consequences arising directly from this work.

# Proof for Proposition [1](#prop:sufficiency){reference-type="ref" reference="prop:sufficiency"} {#proof-for-proposition-propsufficiency}

*Proof.* For each field $k$ we denote the true conditional distribution as $p_k(f_T^{(k)} \mid \mathbf{h}_T)$, and the approximated distribution as $q_{\theta,k}(f_T^{(k)} \mid \mathbf{h}_T)$. Given the negative log-likelihood for field $k$ as: 
$$
\mathcal{L}_k(\theta):=\mathbb{E}\big[-\log q_{\theta,k}(f_T^{(k)} \mid \mathbf{h}_T) \big],
$$
 Using the standard cross-entropy decomposition, we have: 
$$
\mathcal{L}_k(\theta)=H(f_T^{(k)} \mid \mathbf{h}_T)+\mathbb{E}\big[D_{\mathrm{KL}}(p_k(f_T^{(k)} \mid \mathbf{h}_T)||q_{\theta,k}(f_T^{(k)} \mid \mathbf{h}_T))\big].
$$
 Since the KL divergence is non-negative, we have: 
$$
-\mathcal{L}_k(\theta) \le -H(f_T^{(k)} \mid \mathbf{h}_T)
$$
 According to mutual information identity, we have: 
$$
I(\mathbf{h}_T;f_T^{(k)})=H(f_T^{(k)}) - H(f_T^{(k)} \mid \mathbf{h}_T) \ge H(f_T^{(k)}) - \mathcal{L}_k(\theta).
$$
 Multiply both sides with the predefined mask-weighted coefficient $w_k(\ge0)$ and sum over $k$, we have: 
$$
\begin{aligned}
        \sum_{k=1}^{J}w_k I(\mathbf{h}_T;f_T^{(k)})&\ge \sum_{k=1}^J w_k H(f_T^{(k)}) - \sum_{k=1}^Jw_k\mathcal{L}_k(\theta)  \\
        &= \sum_{k=1}^J w_k H(f_T^{(k)}) - \mathcal{L}_{\mathrm{FAMAE}}(\theta). 
\end{aligned}
$$
 Since $\sum_{k=1}^J w_k H(f_T^{(k)})$ is independent of $\theta$, minimizing $\mathcal{L}_{\mathrm{FAMAE}}(\theta)$ monotonically increases a variational lower bound on the mask-weighted sum $\sum_{k=1}^J w_k I(\mathbf{h}_T; f_T^{(k)})$. ◻

# Related Work

## Sequential Recommendation.

Sequential recommendation aims to model users' evolving preferences from their historical interaction sequences to predict future items. Early neural approaches [narm; @caser; @gru4rec; @srgnn; @improvedrnns], such as GRU4Rec [gru4rec], adopt GRU-based RNNs to encode user behavior sequences. Recently, Transformer [transformer]-based models have been introduced into sequential recommendation. SASRec [sasrec] employs a unidirectional self-attention mechanism to model item--item dependencies across the entire sequence. Inspired by masked language modeling, BERT4Rec [bert4rec] formulates sequential recommendation as a masked item prediction task and leverages bidirectional self-attention to learn contextualized item representations. Building upon this framework, S^3^-Rec [s3rec] further enhances representation learning by incorporating multiple self-supervised pre-training objectives. Despite architectural differences, these methods generally follow a common framework: they embed each item into a high-dimensional embedding, summarize user behavior into a sequence representation, and predict the next item by scoring candidate items---typically via dot-product (or cosine) similarity between the sequence representation and item embeddings, combined with approximate nearest neighbor (ANN) search [faiss] for efficient retrieval.

## SID-based Generative Recommendation.

Traditional sequential recommendation models assign each item a dedicated embedding and retrieve items via similarity matching [recformer]. However, this design necessitates massive embedding tables and requires an exhaustive comparison across the entire item space during retrieval, leading to substantial memory overhead and high computational costs [tiger; @liger]. In contrast, SID-based Generative Recommendation represents items as discrete identifiers and formulates recommendation as a sequence generation problem [rpg], directly generating the target item, avoiding explicit similarity search over the full item vocabulary.

TIGER [tiger] is a pioneering work in this direction. It follows a pipeline that first derives item representations from textual information, then encodes them into discrete SIDs using RQ-VAE, and finally employs an encoder--decoder model to generate the SIDs of the target item conditioned on historical interactions. During inference, candidate SIDs are generated via beam search and mapped back to items for Top-K recommendation.

Following this pipeline, a large body of subsequent work focuses on optimizing different components of the pipeline, with particular emphasis on improving the quality and expressiveness of SIDs. For example, CoST [cost] improves the training objective of RQ-VAE to preserve important neighborhood structures among items, while LIGER [liger] and COBRA [cobra] enable generative models to jointly model item SIDs and dense representations, providing richer item information and thereby improving prediction accuracy. Several methods further inject collaborative signals into SID learning. LETTER [letter] injects collaborative supervision directly into the RQ-VAE-based SID learning process; EAGER [eager] separately learns discrete identifiers for semantic content and user behavior; and UNGER [unger] learns item representations by jointly modeling semantic and collaborative information before deriving SIDs. In addition, ETEGRec [etegrec] aligns the learning of item identifiers with the recommendation objective in an end-to-end way, enabling SIDs to encode information that is more directly optimized for downstream recommendation.

Although prior work such as LETTER, EAGER, and UNGER explores different ways to incorporate collaborative signals into the original learning process, these methods primarily inject collaborative supervision by adding auxiliary objectives, which are not fully consistent with the original learning objective, leading to conflicting optimization signals. As a result, the learned identifiers are still not explicitly optimized to preserve the task-relevant information required by downstream generative recommendation. ETEGRec further pushes this direction by coupling identifier learning with downstream generative recommendation in an end-to-end manner. However, the continuously evolving identifiers make the generative model's inputs and targets non-stationary, causing strong coupling and mutual interference between SID learning and sequence generation. ReSID differs by providing an information-theoretic framework that jointly aligns representation learning and SID quantization under a unified objective, resulting in a simpler and more stable learning pipeline and consistently strong empirical performance.

# Dataset {#sec:appendix_dataset}

Following prior work [letter; @eager; @etegrec], we adopt the standard 5-core setting, where users and items with fewer than five interactions are removed. The remaining interactions are chronologically ordered to construct user behavior sequences, and a leave-one-out strategy is employed for evaluation. For training, we employ a sliding window strategy with a maximum sequence length of 32. In cases where a target item in the evaluation set does not appear in the training data, it is added to the training set to ensure valid evaluation. In addition, we extract four types of structured side information for each item, including the store identifier and the first-, second-, and third-level category identifiers. Items lacking any of these features are filtered out. Table [\[tab:appx_dataset\]](#tab:appx_dataset){reference-type="ref" reference="tab:appx_dataset"} reports detailed statistics of the resulting datasets.

# Compared Methods {#sec:appendix_baseline}

We compare ReSID with representative sequential recommendation models and recent generative recommendation methods.

**Sequential recommendation methods.**

- **HGN** [hgn] models user preferences by jointly capturing short-term and long-term interests through a hierarchical gating mechanism over interaction sequences.

- **SASRec** [sasrec] employs a unidirectional Transformer with self-attention to model sequential dependencies and predicts the next item from historical interactions.

- **BERT4Rec** [bert4rec] introduces bidirectional Transformer encoding with masked item prediction, leveraging both left and right context to learn sequence representations.

- **S^3^-Rec** [s3rec] enhances sequential recommendation via multiple self-supervised learning objectives based on mutual information maximization, improving representation learning for next-item prediction. For S^3^-Rec, we follow the standard two-stage pipeline with self-supervised pretraining followed by SASRec-style fine-tuning on item-ID sequences.

**Generative recommendation methods.**

- **TIGER** [tiger] utilizes a pretrained text encoder and RQ-VAE quantization to learn semantic identifiers for items, and performs generative recommendation by autoregressively decoding item identifiers.

- **LETTER** [letter] proposes a learnable tokenizer that extends RQ-VAE-based semantic identifiers by jointly incorporating hierarchical semantics, collaborative signals, and code assignment diversity for generative recommendation.

- **EAGER** [eager] integrates semantic and collaborative information via a two-stream generative architecture with shared encoding and separate decoding for enhanced collaborative modeling.

- **UNGER** [unger] integrates semantic and collaborative information into a unified item code by learning item representations via joint optimization of cross-modality alignment and next-item prediction in a sequential recommendation model.

- **ETEGRec** [etegrec] integrates item tokenization and generative recommendation into a unified end-to-end framework, jointly optimizing the tokenization and recommendation processes for improved performance.

# Implementation Details {#sec:appendix_implement}

Our experiments follow the standard three-stage pipeline: representation learning (E-stage), SID construction via quantization (Q-stage), and SID-based generative modeling (G-stage). We summarize the hyperparameter settings below.

**E-stage and sequential baselines.** Unless otherwise specified, all sequential recommenders and the E-stage encoder in ReSID share the same model size and training configuration for controlled comparison. We use an embedding/hidden size of 128, 2 Transformer layers, 4 attention heads, and an FFN dimension of 512 with ReLU activation, together with dropout rate of 0.1. Feature embeddings have dimension 128 and are fused by sum-pooling when feature fields are used. We optimize with AdamW (learning rate 0.001, weight decay $1.0\times10^{-5}$) using batch size 2048 and train for up to 500 epochs with early stopping patience 3, evaluating every epoch. When a sampled classification objective is used (e.g., for large vocabularies), we sample 128 negatives and use scaled cosine similarity. We use a cosine learning-rate scheduler.

**Q-stage.** For ReSID, the dataset-specific branching factors $\{b_l\}$ are reported in Table [\[tab:appx_resid_cluster\]](#tab:appx_resid_cluster){reference-type="ref" reference="tab:appx_resid_cluster"}. For SID-based baselines (TIGER, LETTER, EAGER, UNGER, and ETEGRec), we follow the optimal quantization settings and other hyperparameters reported in their original papers and official implementations. For methods requiring text-based item embeddings (TIGER, LETTER, EAGER, and UNGER), we follow prior work [tiger] and use the pretrained Sentence-T5-xxl [sentencet5] to obtain semantic item embeddings before discretization.

**G-stage.** All SID-based generative recommenders (including ReSID and prior SID baselines) use the same T5-style encoder-decoder architecture for training on SID sequences. We use 4 encoder layers and 4 decoder layers, hidden size 128, FFN dimension 512, and 4 attention heads per layer (key/value dimension 32), with dropout rate of 0.1. We use AdamW (learning rate 0.005, weight decay $1.0\times10^{-5}$) with a cosine learning-rate scheduler, batch size 2048, and train for up to 500 epochs. During inference, we use beam search with beam size 50 at each decoding step.

# Full Results of Main Experiments {#sec:appendix_main_results}

Table [\[tab:appx_main_results\]](#tab:appx_main_results){reference-type="ref" reference="tab:appx_main_results"} reports the *absolute* performance of all compared methods on each Amazon-2023 subset under the experimental settings described in Section [5.1](#sec:overall_res){reference-type="ref" reference="sec:overall_res"}. These results complement the macro-averaged relative improvements reported in the main paper and provide detailed subset-wise comparisons for reproducibility and further analysis.

# Sensitivity to Branching Factors {#sec:sensitivity_branching}

We investigate how *branching factors* affect ReSID. In our hierarchical quantization, at each level $l$, *each parent cluster* is partitioned into $b_l$ balanced child clusters (Alg. [\[alg1\]](#alg1){reference-type="ref" reference="alg1"}), where $b_l$ is the branching factor (i.e., the number of children per parent) at that level. Varying $\{b_l\}$ controls the granularity and capacity of the discrete code space, trading off distortion under the discrete bottleneck (captured by $H(\mathbf{z} \mid C)$) and sequential uncertainty (captured by $\sum_l H(c_l \mid C_{(<l)})$), as discussed in Section [3.3](#sec:method_gaoq){reference-type="ref" reference="sec:method_gaoq"}.

**Protocol.** We conduct this study on *Musical Instruments*. Given the item scale in our experiments (20K--400K items), we use a three-level SID throughout and vary the branching factors at the first two levels $(b_1,b_2)$ while keeping other settings fixed. The last level primarily serves to disambiguate items within each prefix $(c_1,c_2)$; its effective branching factor depends on the population of each prefix and can be auto-computed once the prefix levels are fixed, so we do not treat $b_3$ as a primary tuning knob. Following the GAOQ design, global alignment is applied to non-root levels where indices would otherwise be locally assigned under different parent prefixes; the root-level codes are already globally defined by clustering in the original embedding space and thus do not require global alignment. We keep the default anchor setting ($g_l=b_l$ at aligned levels) and do not vary it separately.

**Results.** Table [\[tab:appx_sensitivity_branching\]](#tab:appx_sensitivity_branching){reference-type="ref" reference="tab:appx_sensitivity_branching"} shows a clear capacity-predictability trade-off consistent with Section [3.3](#sec:method_gaoq){reference-type="ref" reference="sec:method_gaoq"}. When $(b_1,b_2)$ are too small, the code space is overly coarse and performance degrades due to insufficient capacity and higher quantization distortion. Increasing $(b_1,b_2)$ improves performance and reaches its best range at moderate branching factors (e.g., $(b_1,b_2)=(32,40)$ achieves the highest Recall@10 in our sweep), after which further increasing the branching factors yields diminishing returns and can slightly hurt performance as autoregressive decoding uncertainty increases. Overall, we observe the optimal performance when $b_1 \times b_2$ is about $10$ to $20$ times smaller than the vocabulary size, which is also observed for other datasets.

# Empirical Scaling Trend {#sec:scaling_law_result}

<figure id="fig:appx_scaling_ndcg10" data-latex-placement="t">
<embed src="figure/appx_scaling_ndcg10.pdf" style="width:35.0%" />
<figcaption> Empirical scaling behavior on <em>Baby Products</em>. The x-axis shows <span class="math inline">\(\log_{10}(P)\)</span>, where <span class="math inline">\(P\)</span> is the number of non-embedding model parameters, and the y-axis reports NDCG@10 on the test set. For each model size, we select the checkpoint with the best validation NDCG@10 and report its corresponding test NDCG@10. We compare ReSID with TIGER and SASRec under matched backbone parameter budgets. </figcaption>
</figure>

We investigate how downstream recommendation quality varies with model scale by changing the backbone parameter budget and evaluating ranking metrics. For each configuration, we periodically evaluate on the validation set, select the checkpoint that achieves the best validation NDCG@10, and report its corresponding test NDCG@10 in Fig. [4](#fig:appx_scaling_ndcg10){reference-type="ref" reference="fig:appx_scaling_ndcg10"}. To ensure a fair comparison across different architectures and tokenization schemes, we match models by the number of non-embedding (backbone) parameters.

As shown in Fig. [4](#fig:appx_scaling_ndcg10){reference-type="ref" reference="fig:appx_scaling_ndcg10"}, ReSID consistently achieves the best NDCG@10 across the explored parameter range and exhibits the most favorable scaling behavior, indicating that it leverages additional backbone capacity more effectively under the same data and training protocol. We also observe that performance does not improve monotonically at the largest scale: the final point slightly drops, which is likely due to overfitting and reduced generalization in this low-data regime. Finally, comparing the SID-based models (ReSID and TIGER) with the item-ID-based SASRec baseline under matched backbone budgets suggests that semantic IDs provide a more scalable and parameter-efficient modeling interface for generative recommendation in our setting.

# Representation Analysis of FAMAE {#sec:embedding_visual}

## Semantic--Collaborative Alignment in Item Representations

<figure id="fig:appx_tsne_catei2i_all" data-latex-placement="t">
<embed src="figure/appx_tsne_catei2i_all.pdf" style="width:100.0%" />
<figcaption> T-SNE visualization of item embeddings learned by different methods. <strong>Left:</strong> <em>Semantic Category Structure (Cate1)</em>—items are colored by their category labels. <strong>Right:</strong> <em>Behavioral Community Structure</em>—items are colored by communities discovered via the Louvain algorithm on a weighted item–item co-occurrence graph constructed from user interaction histories. </figcaption>
</figure>

To examine whether FAMAE captures both semantic and collaborative structures, we visualize item embeddings learned by FAMAE, BERT4Rec, and Sentence-T5 using t-SNE [tsne]. Items are colored by (i) level-1 category labels to reflect semantic signals, and (ii) behavioral communities to reflect collaborative signals. Behavioral communities are identified using the Louvain algorithm [louvain] on an item--item co-interaction graph, where edges connect items co-interacted by the same users.

As illustrated in Fig. [5](#fig:appx_tsne_catei2i_all){reference-type="ref" reference="fig:appx_tsne_catei2i_all"}, FAMAE exhibits a distinctive advantage over the compared methods. It is the only approach that produces well-structured clusters under both semantic and collaborative views, indicating that its representations simultaneously encode category-level semantics and user interaction-driven relational structure.

In comparison, embeddings learned by the pre-trained Sentence-T5-xxl model exhibit clear semantic clustering, but are inferior in reflecting behavioral communities (points with the same color are less clustered, e.g., brown and yellow communities scatter and overlap with others), as they are learned purely from textual information without collaborative supervision. Conversely, BERT4Rec embeddings effectively capture collaborative structures but show little semantic organization, resulting in poor category separability.

Moreover, FAMAE's item-ID embeddings align closely with category-induced semantic structure, whereas BERT4Rec's item-ID embeddings are largely unstructured. This suggests that FAMAE preserves task-relevant information from structured features, yielding representations that are predictive and sufficient for generative recommendation.

## Structured and Field-Aligned Embedding Space

<figure id="fig:appx_emb_distribution" data-latex-placement="t">
<embed src="figure/appx_emb_distribution.pdf" style="width:60.0%" />
<figcaption> UMAP visualization of the joint embedding distribution of item-ID and category fields. Item-ID embeddings are rendered as a density map, while category embeddings are displayed as scatter points with sizes proportional to the number of associated items. </figcaption>
</figure>

Figure [6](#fig:appx_emb_distribution){reference-type="ref" reference="fig:appx_emb_distribution"} visualizes the joint embedding distribution of item-ID and multi-level category features using UMAP [umap].

As shown in the figure, item embeddings learned by FAMAE exhibit a clearly structured and multi-peak distribution, forming multiple localized high-density regions rather than a single unimodal cluster. This observation suggests that FAMAE learns expressive and discriminative item representations, leading to a more structured embedding geometry.

More importantly, FAMAE yields strong alignment between item-ID embeddings and category embeddings. Category embeddings are distributed around dense item regions, and item density peaks are consistently accompanied by corresponding concentrations of category embeddings. This correspondence indicates that item identifiers and categorical fields are embedded in a shared and coherent representation space, where category information actively shapes item-level geometry rather than acting as auxiliary side information.

In contrast, embeddings learned by BERT4Rec exhibit a largely unimodal and smooth item distribution with a collapsed internal structure, while category embeddings are heavily concentrated in peripheral regions of the space.

By jointly supervising multiple fields at the final interaction position, FAMAE results in a structured, field-aligned embedding space that provides a favorable foundation for downstream SID construction.

# Downstream Task Aligned Design of the FAMAE Objective {#sec:task_align_analysis_famae}

<figure id="fig:appx_attention" data-latex-placement="t">
<embed src="figure/appx_attention.pdf" style="width:100.0%" />
<figcaption> Attention score visualizations under different masking-position strategies. The top row uses last-position (target item) masking as used in FAMAE, while the bottom row uses BERT-style masking that randomly masks multiple positions. </figcaption>
</figure>

## From the Attention Perspective

Figure [7](#fig:appx_attention){reference-type="ref" reference="fig:appx_attention"} compares attention patterns (averaged over validation samples) induced by different masking strategies and illustrates how FAMAE's last-position, multi-field masking yields task-aligned temporal attention.

Under FAMAE, attention from the target position (lower-right corner) exhibits a clear recency bias, with monotonically increasing weights toward more recent interactions. This reflects the encoder's focus on aggregating collaborative signals that are most informative for predicting the next item under a sequential recommendation objective.

In contrast, BERT-style random masking optimizes a position-agnostic reconstruction objective, resulting in diffuse and less structured attention patterns that are not explicitly aligned with next-item prediction.

Overall, these observations show that FAMAE shapes contextual aggregation in a recommendation-native manner, aligning attention structure with the information requirements of downstream generative recommendation rather than generic semantic reconstruction.

## From the Sequential Decoding Uncertainty Perspective

Table [\[tab:appx_sid_overlap\]](#tab:appx_sid_overlap){reference-type="ref" reference="tab:appx_sid_overlap"} evaluates how effectively task-relevant information encoded in continuous item representations is preserved after discretization into SIDs. Specifically, we measure the overlap between SID tokens of target items and those of their historical interactions, which serves as a proxy for *prefix-consistent relational structure* in the discrete space.

FAMAE-based representations consistently yield higher SID overlap ratios than text-based embeddings, indicating that FAMAE encodes interaction-aligned collaborative structures that survive the discrete bottleneck. From an information-theoretic perspective, this suggests lower reconstruction ambiguity $H(\mathbf{z} \mid c_l)$ and reduced reliance on long prefixes to disambiguate item semantics.

Furthermore, introducing global index alignment in GAOQ---particularly at deeper SID layers---further increases overlap. This demonstrates that GAOQ reduces prefix-dependent ambiguity by enforcing prefix-invariant code semantics, thereby preserving task-aligned structure learned in the E-stage. As a result, the resulting SIDs better reflect user interaction patterns and exhibit lower intrinsic uncertainty for autoregressive decoding.

# Understanding GAOQ Algorithm and Advantages

<figure id="fig:appx_compare" data-latex-placement="t">
<embed src="figure/appx_compare.pdf" style="width:90.0%" />
<figcaption> Comparison of SID construction strategies. <strong>Hierarchical K-Means</strong> assigns child indices locally and arbitrarily under each parent, with no explicit correspondence across different parents, resulting in non-coherent SIDs. <strong>RQ-VAE</strong> performs residual vector quantization and assigns codes globally and independently across stages, causing individual codes to lack consistent and meaningful semantic interpretation. <strong>GAOQ</strong> introduces a global alignment mechanism on top of Hierarchical K-Means, ensuring that codes have consistent meaning across prefixes while preserving collaborative signals. </figcaption>
</figure>

Set of item representations $\mathcal{Z}=\{\mathbf{z}_i\}_{i=1}^{n_p}$ that belong to the current parent node; centroid $\mu$ (the current parent embedding); branching factor $b_l$; number of anchors $g_l$ ($g_l \ge b_l$) Level-$l$ code assignment $\mathcal{M}:\mathcal{Z}\rightarrow\{1,\dots,g_l\}$

$(\{\mathcal{Z}_j\}_{j=1}^{b_l}, \{\mu_j\}_{j=1}^{b_l}) \gets \text{Balanced-KMeans}(\{\mathbf{z}_i \in\mathcal{Z}\}, b_l)$

$\bar{\mu}_j \gets \mu_j - \mu$

$\mathcal{A}=\{a_k\}_{k=1}^{g_l} \gets \text{Ortho}(g_l)$

$W^{b_l\times g_l} \gets \cos(\bar{\mu}_j, a_k)$ for all $(j,k)$ pairs $\mathcal{W} \gets \text{Hungarian}(W)$

$\mathcal{M}(i) \gets \mathcal{W}(j)\quad (\in \{1,\dots,g_l\})$

$\mathcal{M}$

Concretely, at each quantization level, GAOQ first partitions a parent cluster into child clusters using balanced K-Means. It then computes *residual child vectors* by centering each child centroid with respect to its parent centroid. These residuals are matched to a *globally shared* set of anchor embeddings. The anchors are constructed to be approximately orthonormal by maximizing inter-anchor cosine separation, providing a uniform and non-overlapping reference basis. A one-to-one assignment between child clusters and anchors is obtained by maximizing cosine similarity under an injective constraint, solved via the Hungarian algorithm (Algorithm [\[alg1\]](#alg1){reference-type="ref" reference="alg1"}).

Figure [8](#fig:appx_compare){reference-type="ref" reference="fig:appx_compare"} provides an intuitive comparison (a toy showcase) between GAOQ and prior hierarchical quantization schemes. Consider four items: *Vases* (purchased by User1) and *Balloons*, *Snacks*, *Tableware* (co-purchased by User2). In the embedding space, *Vases* and *Snacks* are far apart due to distinct semantic content, while the latter three items exhibit strong collaborative proximity.

Under standard Hierarchical K-Means with local indexing, child codes are assigned independently within each parent. As a result, *Vases* and *Snacks* may share the same second-level code (e.g., "1"), while items co-purchased by User2 receive different codes. This breaks prefix-invariant semantics and causes collaborative structure captured in the embeddings to be discarded during discretization.

RQ-VAE applies residual transformations to the embedding space but assigns codes at each level independently across levels. As a result, codes across different levels are weakly correlated, and higher-level codes do not enforce consistent semantic or collaborative structure across prefixes.

In contrast, GAOQ enforces global alignment across all parent clusters. In the same example, GAOQ assigns a shared code (e.g., "3") to all items purchased by User2 and a different code (e.g., "1") to *Vases*, preserving collaborative relationships in the resulting SIDs and reducing prefix-dependent ambiguity.

## Empirical Evidence on Reduced Indexing Ambiguity of GAOQ {#sec:GAOQ_lower_ambiguity}

In addition, Table [\[tab:appx_code2_cosine\]](#tab:appx_code2_cosine){reference-type="ref" reference="tab:appx_code2_cosine"} provides evidence of reduced semantic ambiguity among items sharing the same code in GAOQ. Specifically, the average inter-item cosine similarity within each second-level code produced by Hierarchical K-Means is **3--10$\times$ lower** than that of GAOQ. This indicates that GAOQ yields more directionally coherent code groups, reflecting lower reconstruction ambiguity $H(\mathbf{z} \mid c_l)$ and more prefix-invariant code semantics as our analysis.

# Computational Complexity Analysis

To provide a quantitative understanding of the computational cost of our framework, we analyze the FLOPs of each major stage in the pipeline: **FAMAE** for representation learning, **GAOQ** for quantization, and the downstream **T5**-based generative model. We report *dominant FLOPs* in Big-$O$ form throughout this section, focusing on the leading multiply--accumulate operations and omitting constant factors and lower-order components (e.g., masking, normalization, and loss computation).

## FLOPs of FAMAE. {#sec:famae_flops}

Let $T_e$ denote the input sequence length of FAMAE, $J$ the number of structured features per item, $d_e$ the hidden size of the FAMAE Transformer encoder, and $L_e$ the number of encoder layers. We embed each feature into $\mathbb{R}^{d_e}$.

**Feature fusion.** At each position, sum-pooling $J$ field embeddings of dimension $d_e$ costs $\mathcal{O}(J d_e)$, and adding positional encoding costs $\mathcal{O}(d_e)$, yielding 
$$
\mathcal{O}(T_e J d_e).
$$

**Transformer encoder.** In each layer, the dominant FLOPs come from multi-head self-attention (MHSA) and the feed-forward network (FFN). For MHSA, the Q/K/V and output projections cost $\mathcal{O}(T_e d_e^2)$, and the attention score computation ($QK^\top$) and weighted sum ($AV$) cost $\mathcal{O}(T_e^2 d_e)$. For FFN with $d_{\mathrm{ff}} = r d_e$ (constant $r$), the two linear layers cost $\mathcal{O}(T_e d_e d_{\mathrm{ff}}) = \mathcal{O}(T_e d_e^2)$. Therefore, the dominant FLOPs per encoder layer are 
$$
\mathcal{O}(T_e^2 d_e + T_e d_e^2),
$$
 and the total FLOPs of an $L_e$-layer encoder are 
$$
\mathcal{O}(L_e (T_e^2 d_e + T_e d_e^2)).
$$

**Overall.** Combining the above, the dominant FLOPs of FAMAE satisfy 
$$
\text{FLOPs}_{\mathrm{FAMAE}} = \mathcal{O}(T_e J d_e + L_e (T_e^2 d_e + T_e d_e^2)).
$$

## FLOPs of GAOQ.

Let $N$ be the number of items, $d_q$ the representation dimension fed into GAOQ, and $L_q$ the number of quantization levels. At level $l$ ($l$ is indexed from $1$), GAOQ uses branching factor $b_l$ and $I_l$ iterations for balanced K-Means. For $l \ge 2$, GAOQ additionally uses $g_l$ global anchors for alignment. Let $P_{l}=\prod_{i=1}^{l}b_i$ be the number of nodes at level $l$, and let $n_p$ be the number of items in a node $p$ with $\sum_{p=1}^{P_{l}} n_p = N$.

**Partition (Balanced Clustering).** For a given parent node $p$, the dominant cost of balanced K-Means is the assignment step that computes distances between $n_p$ points and $b_l$ centroids, costing $\mathcal{O}(n_p b_l d_q)$ per iteration. Thus, the clustering cost per parent is $\mathcal{O}(I_l n_p b_l d_q)$, and aggregating over all parent nodes of the current level $l$ yields 
$$
\mathcal{O}(I_l N b_l d_q).
$$

**Residualization (Centering).** For each parent node, we center child representations (sub-cluster centroids) $\bar{\mu}_j = \mu_j - \mu$ for $j=1,\dots,b_l$, which incurs $\mathcal{O}(b_l d_q)$ FLOPs. Since this operation is performed under all $P_{l-1}$ parent nodes at level $l-1$, the per-level cost is 
$$
\mathcal{O}(P_{l-1} b_l d_q).
$$

**Anchor Construction.** GAOQ constructs $g_l$ approximately orthonormal anchors once per level via QR decomposition on a $d_q \times g_l$ random matrix, costing 
$$
\mathcal{O}(d_q g_l^2).
$$

**Global Alignment (Matching).** For a parent node $p$, forming the cosine-similarity matrix $W \in \mathbb{R}^{b_l \times g_l}$ costs $\mathcal{O}(b_l g_l d_q)$, and solving the injective assignment via Hungarian costs $\mathcal{O}(b_l^3)$. Aggregating over $P_{l-1}$ parents, the matching cost per level is 
$$
\mathcal{O}\big(P_{l-1}(b_l g_l d_q + b_l^3)\big).
$$

**Code Assignment.** Assigning the matched anchor index to each item is an index operation and is negligible under our dominant-FLOPs accounting.

**Per-level and Overall.** For $l \ge 2$, combining the above stages, the dominant FLOPs at level $l$ satisfy 
$$
\mathcal{O}\big(I_l N b_l d_q + P_{l-1} b_l d_q + d_q g_l^2 + P_{l-1}(b_l g_l d_q + b_l^3)\big).
$$
 Level $1$ does not use anchors or matching, and only incurs the clustering cost $\mathcal{O}(I_1 N b_1 d_q)$. Therefore, the dominant FLOPs of GAOQ satisfy 
$$
\text{FLOPs}_{\mathrm{GAOQ}}
= \mathcal{O}\Big(
\sum_{l=1}^{L_q} I_l N b_l d_q
+
\sum_{l=2}^{L_q}\big[
P_{l-1} b_l d_q + d_q g_l^2 + P_{l-1}(b_l g_l d_q + b_l^3)
\big]
\Big).
$$

## FLOPs of the Downstream T5 Model.

Let $T_g^{\mathrm{enc}}$ and $T_g^{\mathrm{dec}}$ denote the encoder input length and decoder output length of the downstream T5 model, respectively. We use a shared hidden size $d_g$ for both encoder and decoder, and set the FFN intermediate dimension as $d_{\mathrm{ff},g} = r_g d_g$ with a constant expansion ratio $r_g$. Let $L_g^{\mathrm{enc}}$ and $L_g^{\mathrm{dec}}$ be the numbers of encoder and decoder layers.

**Transformer encoder.** As in Section [19.1](#sec:famae_flops){reference-type="ref" reference="sec:famae_flops"}, the dominant FLOPs of a Transformer encoder layer are contributed by multi-head self-attention (MHSA) and the feed-forward network (FFN). For MHSA, the Q/K/V and output projections cost $\mathcal{O}(T_g^{\mathrm{enc}} d_g^2)$, and the attention score computation ($QK^\top$) and weighted sum ($AV$) cost $\mathcal{O}((T_g^{\mathrm{enc}})^2 d_g)$. For FFN, the two linear layers cost $\mathcal{O}(T_g^{\mathrm{enc}} d_g d_{\mathrm{ff},g}) = \mathcal{O}(T_g^{\mathrm{enc}} d_g^2)$. Therefore, the total FLOPs of the $L_g^{\mathrm{enc}}$-layer encoder are 
$$
\mathcal{O}\big(L_g^{\mathrm{enc}}\big((T_g^{\mathrm{enc}})^2 d_g + T_g^{\mathrm{enc}} d_g^2\big)\big).
$$

**Transformer decoder.** Each decoder layer contains (i) causal self-attention, (ii) encoder--decoder cross-attention, and (iii) an FFN. Causal self-attention has the same dominant FLOPs form as encoder self-attention, yielding $\mathcal{O}((T_g^{\mathrm{dec}})^2 d_g + T_g^{\mathrm{dec}} d_g^2)$ per layer. For cross-attention, projections cost $\mathcal{O}(T_g^{\mathrm{dec}} d_g^2 + T_g^{\mathrm{enc}} d_g^2)$, and the attention score computation and weighted sum cost $\mathcal{O}(T_g^{\mathrm{dec}} T_g^{\mathrm{enc}} d_g)$. The FFN costs $\mathcal{O}(T_g^{\mathrm{dec}} d_g d_{\mathrm{ff},g}) = \mathcal{O}(T_g^{\mathrm{dec}} d_g^2)$. Combining these terms, the total FLOPs of the $L_g^{\mathrm{dec}}$-layer decoder are 
$$
\mathcal{O}\Big(L_g^{\mathrm{dec}}\big((T_g^{\mathrm{dec}})^2 d_g + T_g^{\mathrm{dec}} T_g^{\mathrm{enc}} d_g + (T_g^{\mathrm{dec}} + T_g^{\mathrm{enc}}) d_g^2\big)\Big).
$$

**Overall.** Combining encoder and decoder, the dominant FLOPs of the downstream T5 model satisfy 
$$
\text{FLOPs}_{\mathrm{T5}}
=
\mathcal{O}\Big(
L_g^{\mathrm{enc}}\big((T_g^{\mathrm{enc}})^2 d_g + T_g^{\mathrm{enc}} d_g^2\big)
+
L_g^{\mathrm{dec}}\big((T_g^{\mathrm{dec}})^2 d_g + T_g^{\mathrm{dec}} T_g^{\mathrm{enc}} d_g + (T_g^{\mathrm{dec}} + T_g^{\mathrm{enc}}) d_g^2\big)
\Big).
$$

## Overall FLOPs.

The dominant FLOPs of **ReSID** are the sum of the costs of its three stages: 
$$
\text{FLOPs}_{\mathrm{ReSID}} = \text{FLOPs}_{\mathrm{FAMAE}} + \text{FLOPs}_{\mathrm{GAOQ}} + \text{FLOPs}_{\mathrm{T5}}.
$$

