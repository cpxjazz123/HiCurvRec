# Introduction {#sec:intro}

With the rise of Large Language Models (LLMs), there has been a paradigm shift in the field of recommender systems. Generative Recommendation (GR) [rajput2023recommender; @hou2025generating; @qu2025tokenrec; @deng2025onerec; @liu2025generative; @fu2025forge; @ju2025generative; @hou2025generative; @geng2022recommendation] is gradually replacing traditional "retrieval-reranking" pipelines. It directly outputs item identifiers via generative models, eliminating intermediate embedding tables, ANN indexes, and reranking modules for scalable end-to-end recommendation. As the key enabler of GR, Semantic Identifier (SID) [hou2023learning; @rajput2023recommender; @deng2025onerec] discrete tokens that capture item semantic attributes, enabling an interpretable mapping to human-understandable categories and seamless integration with pre-trained language models [zheng2024adapting; @zhai2024actions; @liu2024multi]. Current SID generation relies on vector quantization (VQ), which compresses continuous embeddings into discrete codewords via a learnable codebook. Among VQ methods, Residual Quantization (RQ) is a cornerstone with implementations such as RQ-VAE [lee2022autoregressive; @zeghidour2021soundstream] (in TIGER [rajput2023recommender]) and residual K-Means [luo2024qarm] (in OneRec [deng2025onerec]), which leverage hierarchical "coarse-to-fine" residual quantization for efficient learning. Complemented by VQ-Rec's OPQ [hou2023learning; @ge2013optimized] for codebook optimization, these advances establish VQ-based quantization as the de facto standard for SID learning in GR.

Despite significant progress, state-of-the-art SID generation techniques also exhibit limitations that impede their performance in GR systems. A primary drawback is training instability stemming from inadequate gradient propagation during quantization. RQ-VAE, for instance, relies on the Straight-Through Estimator (STE) to approximate gradients across the non-differentiable codebook lookup operation  [lee2022autoregressive; @zeghidour2021soundstream]. This approximation provides a biased gradient estimator. It often fails to propagate fine-grained information from the reconstruction loss effectively, leading to codebook collapse where the majority of vectors map to a small subset of codewords. While residual K-Means quantization  [luo2024qarm] partially mitigates this issue, it is highly affected by the initial cluster centers and tends to prolong convergence or get trapped in local optima.

Another practical challenge in GR development is the lack of quantifiable metrics strongly correlated with downstream performance for SID quality assessment. Current approaches validate SID indirectly via downstream GR metrics (e.g., NDCG, Recall) in end-to-end evaluations. While this reflects real-world utility, it is computationally costly. This inefficiency severely hinders model iteration, as quantization module modifications cannot be rapidly evaluated without full downstream validation, impeding GR system design progress. Moreover, existing SID evaluation metrics proposed by some methods, such as Collision Rate in [li2025semantic] and the Gini coefficient [fu2025forge], exhibit limited correlation with downstream tasks and are not conducive to end-to-end optimization.

To address these limitations, we propose *Reference Vector-Guided Rating Residual Quantization VAE ($\textit{R}^\textit{3}$-VAE)*, a novel framework tailored for high-quality SID generation in GR systems. Our key contributions are as follows: **(i)** We introduce the reference vector that serves as a semantic anchor for initial item feature processing. By projecting input embeddings by this reference vector and computing the residual, we align the quantization process with the semantic structure of recommendation data from the outset. This design mitigates initialization sensitivity and ensures early residual vectors capture preference-relevant information, addressing the training instability and convergence challenges inherent in RQ-VAE and residual K-Means quantization. **(ii)** We replace STE with a rating mechanism that employs dot product to propagate reconstruction loss gradients. We compute "ratings" between codewords and residual with the dot product to measure angular similarity (e.g., semantic alignment) to quantify residual-codebook relevance. Unlike STE, this design retains fine-grained gradient information across quantization steps, stabilizing training and accelerating convergence. It preserves the hierarchical advantages of RQ-VAE [lee2022autoregressive] and residual K-Means [luo2024qarm] while eliminating codebook collapse, addressing the core instability of existing methods. **(iii)** We propose two quantifiable and optimizable metrics for SID evaluation: Semantic Cohesion (SC) and Preference Discrimination (PD). Specifically, SC measures the intra-cluster semantic consistency by computing the average cosine similarity between items in the same SID. Higher SC indicates stronger preference alignment within clusters. PD quantifies the inter-cluster divergence by calculating the average cosine distance between SIDs from different clusters and their respective centroids. Lower PD indicates distinct preference patterns across clusters. Both metrics exhibit a stronger correlation with downstream performance than the existing measures, including collision rate and Gini coefficient. This superior performance is substantiated by our online A/B test, where we observed a Spearman's rank correlation coefficient of $\rho = 0.90$.

Empirical results on six benchmarks demonstrate that $\textit{R}^\textit{3}$*-VAE* outperforms state-of-the-art methods, achieving an average improvement of 14.5% in Recall@10 and 15.5% in NDCG@10 across three public datasets (Beauty, Sports, and Toys). More importantly, we conduct comprehensive experiments on a large-scale industrial dataset derived from Toutiao, comparing $\textit{R}^\textit{3}$*-VAE* with mainstream industrial baselines under the OneRec framework. Offline evaluation results show $\textit{R}^\textit{3}$*-VAE* achieves an MRR of 0.628, representing 3.80% and 1.62% improvements over RQ-VAE and residual K-Means, respectively. Online A/B test further confirms its practical value. $\textit{R}^\textit{3}$*-VAE* improves StayTime/U (defined as average time spent by a user per day) by 1.59% compared to RQ-VAE and by 0.82% compared to residual K-Means. Additionally, it improves LongStay/U (the count of documents on which a user's stay time exceeds ten seconds per user) by 0.60% in comparison to RQ-VAE and 0.28% to residual K-Means. Inspired by the performance observed in GR, we further employed the SID to replace the item ID in traditional CTR models, resulting in significant improvements in cold start and user engagement metrics. Notably, $\textit{R}^\textit{3}$*-VAE* facilitates a substantial increase of 15.36% in the total click volume of cold-start content (defined as content with impression counts below 512) and achieves a 0.65% enhancement in stay duration per user when compared to R-KMeans. These findings underscore the excellent applicability and business value of $\textit{R}^\textit{3}$*-VAE* in real-world industrial recommendations.

The remainder of this paper is structured as follows: Section 2 reviews related work on GR and SID generation. Section 3 details the architecture and optimization of $\textit{R}^\textit{3}$*-VAE*. Section 4 presents experimental results. Section 5 concludes the paper.

# Related Work {#sec:related_work}

## Generative Recommendation

Generative Recommendation (GR) [rajput2023recommender; @hou2025generating; @qu2025tokenrec; @deng2025onerec; @liu2025generative; @fu2025forge; @ju2025generative; @ji2024genrec; @wang2023generative; @liu2025onerec] has emerged as a transformative paradigm in recommender systems, deviating from traditional multi-stage "retrieval-reranking" pipelines by leveraging generative models to directly output target item identifiers (e.g., semantic IDs) for end-to-end recommendation without relying on intermediate embedding tables, ANN indexes, or separate reranking modules.

This paradigm shift is driven by the powerful sequence modeling and semantic understanding capabilities of Large Language Models (LLMs) and advanced generative architectures, addressing long-standing limitations of traditional recommendation systems. OneRec [deng2025onerec] and TIGER [rajput2023recommender] leverage vector quantization to map items into semantic ID sequences, enabling generative models to capture fine-grained user preferences and item correlations beyond the scope of collaborative filtering. Recent advancements further enhance GR with explicit reasoning capabilities (e.g., OneRec-Think [liu2025onerec]) and adaptive domain alignment (e.g., LGSID [jiang2025llm]), allowing the framework to address scenario-specific constraints by incorporating task-specific signals into the generation process.

## Semantic Identifier

VQ-Rec [hou2023learning] proposed an optimized product quantization (OPQ) [ge2013optimized] based method to discretize encodings of items to obtain semantically-rich and distinguishable item codes. CCFRec [liu2025bridging] used PQ [jegou2010product] and RQ to map item embeddings into multi-level discrete codes. UniSearch [chen2025unisearch] set VQ-VAE as the tokenizer to discretize multi-modal information into SID. TIGER [rajput2023recommender], LETTER [wang2024learnable], SETRec [lin2025order], GNPR-SID [wang2025generative], EGA-V2 [zheng2025ega], DAS [ye2025dual], UIST [liu2024discrete], CoST [zhu2024cost], and MM-RQ-VAE [wang2025empowering] adopted a hierarchical quantizer called Residual Quantized VAE (RQ-VAE) [lee2022autoregressive; @zeghidour2021soundstream] on content embeddings to generate tokens that form the semantic Identifier. SEATER [si2024generative] used hierarchical constrained K-Means [bradley2000constrained] to generate equal-length identifiers. OneRec [deng2025onerec] introduced a multi-level balanced quantitative mechanism with the residual K-Means quantization algorithm [luo2024qarm]. Besides, RPG [hou2025generating], TokenRec [qu2025tokenrec], ETEGRec [liu2025generative], and so on [tan2025pcr; @fu2025forge] have proposed several improved schemes for generating Semantic Identifier (SID).

However, these SID generation approaches have some obvious drawbacks, such as unstable training, dependence on initialization, slow convergence, and insufficient expressive ability, which lead to suboptimal performance. In this paper, we propose $\textit{R}^\textit{3}$*-VAE* to address the above issues. It has achieved significant improvements in downstream generative recommendation tasks, outperforming previous SID generation methods.

# Method

This section details the architecture and optimization of $\textit{R}^\textit{3}$*-VAE*, a framework designed to address the limitations of existing SID generation methods (training instability, inefficient evaluation) for Generative Recommendation (GR). The $\textit{R}^\textit{3}$*-VAE* consists of three core components: a Reference Vector Projection Layer for semantic anchoring, a Dot Product-Based Rating Quantization Module for gradient-preserving residual updates, and a pair of SID Quality Metrics (SC/PD) for direct evaluation. Figure [\[fig:pipeline\]](#fig:pipeline){reference-type="ref" reference="fig:pipeline"} provides an overview of the end-to-end pipeline.

## Architecture Overview

$\textit{R}^\textit{3}$*-VAE* processes item continuous embeddings into high-quality SIDs through a hierarchical residual quantization workflow, integrating the reference vector and rating mechanism into a Variational Autoencoder (VAE) backbone. The pipeline follows three key steps: (i) Reference Vector Projection: Input embeddings are projected by a learnable reference vector to generate semantically aligned initial residuals. (ii) Hierarchical Rating Quantization: Residuals are iteratively quantized via a dot product-based rating mechanism, preserving gradient flow to avoid codebook collapse. (iii) SID Generation & Evaluation: Quantized codewords are concatenated to form SID, whose quality is directly assessed using SC and PD before downstream GR deployment.

## Reference Vector Projection Layer

The goal of this layer is to align the initial residual computation with the semantic structure of recommendation data, mitigating the initialization sensitivity of RQ-VAE and residual K-Means.

### Reference Vector Definition

We introduce a learnable reference vector $\mathbf{r} \in \mathbb{R}^d$, where $d$ denotes the dimension of input item embeddings $\mathbf{x} \in \mathbb{R}^d$. The vector $\mathbf{r}$ is optimized end-to-end to capture the semantic center of the recommendation dataset---e.g., aggregating preference patterns of dominant semantic attributes of core items.

### Projection and Initial Residual Calculation

For an input embedding $\mathbf{x}$, we first compute its semantic projection onto $\mathbf{r}$ using the dot product (to measure angular similarity, aligned with recommendation relevance). The projection scalar $\alpha$ and initial residual $\mathbf{e}^{(0)}$ are defined as: 
$$
\alpha = \frac{\mathbf{x} \cdot \mathbf{r}}{\|\mathbf{r}\|^2}

\mathbf{e}^{(0)} = \mathbf{x} - \alpha \cdot \mathbf{r}
$$
 where $\alpha$ quantifies the semantic affinity between $\mathbf{x}$ and $\mathbf{r}$, and $\mathbf{e}^{(0)}$ represents the component of $\mathbf{x}$ that deviates from the semantic center. This ensures $\mathbf{e}^{(0)}$ retains preference-relevant information, unlike arbitrary residuals in RQ-VAE.

## Rating Quantization Module

This layer replaces the STE-based gradient approximation in RQ-VAE with a dot product rating mechanism, enabling continuous gradient propagation across quantization steps. We adopt a hierarchical design with $L$ quantization layers (consistent with RQ's "coarse-to-fine" paradigm), where each layer $l$ ($1 \leq l \leq L$) processes the residual from the previous layer and outputs a codeword.

### Codebook Initialization

Each quantization layer $l$ maintains a codebook $\mathbf{C}^l = \{\mathbf{c}^l_1, \mathbf{c}^l_2, ..., \mathbf{c}^l_M\} \in \mathbb{R}^{d \times M}$, where $M$ is the number of codewords per layer (fixed across layers for simplicity). $\textit{R}^\textit{3}$*-VAE* initializes $\mathbf{C}^l$ via semantic clustering: we cluster the initial residuals $\mathbf{e}^{(0)}$ of the training set using K-Means, then set $\mathbf{C}^1$ to the cluster centroids. Subsequent codebooks $\mathbf{C}^l$ ($l>1$) are initialized using centroids of residuals from layer $l-1$, ensuring alignment with hierarchical semantic structure. We also ablate the impact of initialization in subsection [4.8](#sec:train_stable){reference-type="ref" reference="sec:train_stable"}.

### Dot Product Rating Calculation

For the residual $\mathbf{e}^{(l-1)}$ from layer $l-1$, we compute a rating score $s^l_k$ between $\mathbf{e}^{(l-1)}$ and each codeword $\mathbf{c}^l_k \in \mathbf{C}^l$ using the normalized dot product. The dot product is chosen to measure angular similarity (semantic alignment) rather than Euclidean distance (geometric proximity), which better matches recommendation relevance: 
$$
s^l_k = \frac{\mathbf{e}^{(l-1)} \cdot \mathbf{c}^l_k}{\|\mathbf{e}^{(l-1)}\|_2 \times \|\mathbf{c}^l_k\|_2}
$$
 To normalize scores into a probability distribution, we apply the softmax function to obtain the rating weight $w^l_k$ for each codeword: 
$$
w^l_k = \frac{\exp(s^l_k)}{\sum_{k'=1}^M \exp(s^l_{k'})}
$$
 Here, $w^l_k$ represents the confidence that $\mathbf{c}^l_k$ is the optimal codeword for $\mathbf{e}^{(l-1)}$. Unlike RQ-VAE's hard codebook lookup (non-differentiable), the soft $w^l_k$ enables continuous gradient flow.

### Residual Update and Codeword Selection

The quantized representation $\hat{\mathbf{e}}^{(l)}$ at layer $l$ is a weighted sum of codewords (weighted by $w^l_k$), and the residual for the next layer $\mathbf{e}^{(l)}$ is updated as: 
$$
\hat{\mathbf{e}}^{(l)} = \sum_{k=1}^K w^l_k \cdot \mathbf{c}^l_k

\mathbf{e}^{(l)} = \mathbf{e}^{(l-1)} - \hat{\mathbf{e}}^{(l)}
$$
 Here, $K$ is the top-$K$ weights. After processing all $L$ layers, the SID for input $\mathbf{x}$ is formed by concatenating the indices of the top-weighted codeword from each layer: 
$$
\text{SID}(\mathbf{x}) = [\arg\max_{k} w^1_k, \arg\max_{k} w^2_k, ..., \arg\max_{k} w^L_k]
$$

## SID Quality Metrics

To bypass the computationally costly downstream GR validation step, we introduce two direct, quantifiable metrics for assessing SID quality: Semantic Cohesion (SC), which measures intra-cluster semantic consistency, and Preference Discrimination (PD,) which quantifies inter-cluster preference divergence. These metrics draw inspiration from prior works [li2025semantic; @deng2025onerec; @fu2025forge] on cluster validity assessment, adapted to align with the semantic and preference-oriented nature of SID in generative recommendation scenarios.

### Semantic Cohesion (SC)

SC measures the consistency of semantics by calculating the average cosine similarity between the quantitative embeddings of items and their corresponding code embeddings within the same cluster. For a cluster $\mathcal{G}$ (containing a set of items), let $\mathbf{q}_i$ denote the quantitative embedding of item $i \in \mathcal{G}$, and $\mathbf{q}_j$ denote the quantitative embedding of another item $j \in \mathcal{G}$. The SC for cluster $\mathcal{G}$ is defined as: 
$$
\text{SC}(\mathcal{G}) = \frac{2}{|\mathcal{G}|^2-|\mathcal{G}|} \sum_{i,j \in \mathcal{G}, \, i \neq j} \frac{\mathbf{q}_i \cdot \mathbf{q}_j}{\|\mathbf{q}_i\| \cdot \|\mathbf{q}_j\|}
$$
 where $|\mathcal{G}|$ is the number of items in cluster $\mathcal{G}$, $\cdot$ denotes the dot product operation, and $\|\cdot\|$ represents the L2 norm of a vector. The overall SC of the model is the average of $\text{SC}(\mathcal{G})$ across all clusters $\mathcal{C}$. 
$$
\text{SC} = \frac{1}{|\mathcal{C}|} \sum_{\mathcal{G} \in \mathcal{C}} \text{SC}(\mathcal{G})
$$
 A higher SC value indicates that the quantitative embeddings and code embeddings of items within the same cluster are more consistent.

### Preference Discrimination (PD)

PD quantifies how distinct the preference patterns of different SID clusters are. For two disjoint clusters $\mathcal{G}_a$ and $\mathcal{G}_b$, their preference divergence is measured by the distance between their centroid vectors $\bar{\mathbf{p}}_{\mathcal{G}_a}$ and $\bar{\mathbf{p}}_{\mathcal{G}_b}$. The overall PD is the average distance across all pairs of clusters: 
$$
\text{PD} = \log\left( \frac{2}{M(M - 1)}  \sum_{a=1}^{M} \sum_{\substack{b=a+1}}^{M} e^{-t \cdot (1 - \frac{\vec{\mathbf{p}}_{g_a} \cdot \vec{\mathbf{p}}_{g_b}}{\|\vec{\mathbf{p}}_{g_a}\| \cdot \|\vec{\mathbf{p}}_{g_b}\|})} \right)
$$
 where $M$ is the total number of SID clusters. Here, we set $t$ to 2. Lower PD indicates clusters have more distinct preference patterns, reducing redundancy in downstream GR.

## Model Optimization

$\textit{R}^\textit{3}$*-VAE* is optimized via a hybrid loss function that combines VAE reconstruction loss (for embedding fidelity) and metric-aware regularization (for SID quality).

### Reconstruction Loss

The VAE decoder reconstructs the input embedding $\mathbf{x}$ from the final residual $\mathbf{e}^{(L)}$ and the sum of all quantized representations $\sum_{l=1}^L \hat{\mathbf{e}}^{(l)}$. The reconstruction loss is the Mean Squared Error (MSE) between $\mathbf{x}$ and its reconstruction $\hat{\mathbf{x}}$: 
$$
\mathcal{L}_{\text{rec}} = \|\mathbf{x} - \hat{\mathbf{x}}\|^2 = \left\|\mathbf{x} - \left(\alpha \cdot \mathbf{r} + \sum_{l=1}^L \hat{\mathbf{e}}^{(l)}\right)\right\|^2
$$

### Metric-Aware Regularization

To align the model with SC and PD, we add a regularization term that maximizes SC and PD. Let $\text{SC}_{\text{avg}}$ denote the average SC across clusters, and $\text{PD}_{\text{avg}}$ denote the average PD across clusters. The regularization loss is: 
$$
\mathcal{L}_{\text{metric}} = -\text{SC}_{\text{avg}} + \text{PD}_{\text{avg}}
$$

### Total Loss

The total loss for $\textit{R}^\textit{3}$*-VAE* is the sum of the reconstruction loss and metric regularization: 
$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rec}} + \lambda \cdot \mathcal{L}_{\text{metric}}
$$
 where $\lambda > 0$ is a hyperparameter balancing the two terms (set to 0.01 in experiments via cross-validation). The model is optimized using AdamW optimizer with a learning rate of $5 \times 10^{-4}$ and weight decay of $1 \times 10^{-5}$.

# Experiments

To validate the effectiveness of $\textit{R}^\textit{3}$*-VAE* in generating high-quality SID for Generative Recommendation (GR), we design experiments addressing three key questions: (1) Does $\textit{R}^\textit{3}$*-VAE* outperform state-of-the-art SID generation methods in downstream GR tasks? (2) Are the proposed SID metrics (SC/PD) effective proxies for GR performance? (3) Do the core components of $\textit{R}^\textit{3}$*-VAE* (reference vector, rating mechanism) contribute to performance improvements?

## Experimental Setup

### Datasets

We use six public recommendation datasets, including Beauty, Sports, Toys, and Clothing [hou2024bridging; @rajput2023recommender; @ni2019justifying], LastFM, and ML1M, with diverse scales and application scenarios to ensure the generalizability of our method.

### Baselines

We compare $\textit{R}^\textit{3}$*-VAE* with several mainstream VQ and RQ-based SID generation methods: **VQ-VAE** [van2017neural]: A standard vector quantization variational autoencoder (VAE) using the straight-through estimator (STE) for gradient approximation without residual decomposition. **RQ-VAE** and its variants [lee2022autoregressive; @zeghidour2021soundstream]: Hierarchical residual quantization VAE. **MQ** [qu2025tokenrec]: Masked vector based RQ-VAE. **OPQ-KMeans** (Optimized Product Quantization KMeans) [ge2013optimized; @hou2023learning]: VQ-based method that optimizes codebook orthogonality to reduce quantization error. **Residual K-Means** [luo2024qarm; @deng2025onerec]: RQ-based method that integrates K-Means clustering for codebook learning.

### Evaluation Metrics

We evaluate from two perspectives: downstream GR performance for validating SID utility, and SID quality to validate the proposed metrics SC/PD.

#### Downstream GR Performance Metrics

We use a Transformer-based GR model (consistent across all methods) that takes SID as input to generate recommended item sequences. Key metrics: **Recall@K**: Fraction of relevant items in the top-K generated sequence (K=10, 20, 30). **NDCG@K**: Normalized Discounted Cumulative Gain (K=10, 20, 30); measures ranking quality of relevant items.

#### SID Quality Metrics

Semantic Cohesion (SC): Calculated via Eq. [\[equ:9\]](#equ:9){reference-type="ref" reference="equ:9"}; higher values indicate more consistent preferences within clusters. Preference Discrimination (PD): Calculated via Eq. [\[eqa:10\]](#eqa:10){reference-type="ref" reference="eqa:10"}; lower values indicate more distinct preferences across clusters.

## Comparison with state of the art

Following [ju2025generative; @qu2025tokenrec], all methods are configured with the same hyperparameters for fairness. Table [\[tab:main_results\]](#tab:main_results){reference-type="ref" reference="tab:main_results"} presents the downstream GR performance of $\textit{R}^\textit{3}$*-VAE* and baselines on Beauty, Sports, and Toys datasets. From the table, we can observe that $\textit{R}^\textit{3}$*-VAE* outperforms all baselines across all metrics and datasets consistently. For instance, on Beauty, $\textit{R}^\textit{3}$*-VAE* achieves Recall@10 = 0.072 and NDCG@10 = 0.039, representing 12.5% and 11.4% improvements over R-KMeans (the strongest baseline in this set), respectively. On Sports, $\textit{R}^\textit{3}$*-VAE* further demonstrates its effectiveness by boosting Recall@10 by 17.1% and NDCG@10 by 15.8% compared to R-KMeans, while on the Toys dataset, it delivers 13.8% higher Recall@10 and 19.4% higher NDCG@10 than the same baseline, confirming its robustness across diverse recommendation scenarios.

To comprehensively validate $\textit{R}^\textit{3}$*-VAE*'s generalization ability, Table [\[tab:main_results_2\]](#tab:main_results_2){reference-type="ref" reference="tab:main_results_2"} extends the evaluation to three additional datasets: LastFM, ML1M, and Clothing. The results here reinforce $\textit{R}^\textit{3}$*-VAE*'s superior performance. on LastFM, it achieves Recall@10 = 0.076 and NDCG@10 = 0.037, outperforming OPQ-KMeans by 26.7% and 23.3% in these two metrics. On ML1M, $\textit{R}^\textit{3}$*-VAE* maintains advantage with 14.4% and 20.0% gains in Recall@10 and NDCG@10 over R-KMeans, respectively. On Clothing, $\textit{R}^\textit{3}$*-VAE* outperforms MQ, further verifying that its superior performance compared with all these baselines.

## Generative Recommendation Performance on Industrial Dataset

To validate the practical applicability of $\textit{R}^\textit{3}$*-VAE* in real-world generative recommendation scenarios, we conduct experiments on a large-scale industrial dataset from interaction logs of Toutiao. Constrained by resources, we compare $\textit{R}^\textit{3}$*-VAE* with two mainstream industrial generative model baselines: RQ-VAE and Residual K-Means (R-KMeans).

### Implementation Details

The overall experimental framework follows OneRec [deng2025onerec]. The codebook size is $8192\times8192\times8192$. The optimizer adopts AdamW with an initial learning rate of $2 \times 10^{-4}$, and all experiments are conducted on $64$ NVIDIA A100 GPUs. For generation configuration, the $r_{\text{DPO}}$ is set to 5%, and the number of responses generated by beam search is 512. User historical behavior features include user profile information, real-time click sequences, real-time impression sequences, and recent click sequences.

### Offline Evaluation

We use Mean Reciprocal Rank (MRR) as the core offline evaluation metric. MRR calculates the reciprocal of the rank of the correct result in the predicted sequence for each sample and takes the average, reflecting the model's ability to rank correct results in top positions.

Table [\[tab:industrial_online_results\]](#tab:industrial_online_results){reference-type="ref" reference="tab:industrial_online_results"} presents the offline MRR performance of all methods. From Table, we observe that $\textit{R}^\textit{3}$*-VAE* significantly outperforms both baselines. $\textit{R}^\textit{3}$*-VAE* attains a superior MRR of 0.628, marking improvements of 3.80% over RQ-VAE (MRR = 0.605) and 1.62% over R-KMeans (MRR = 0.618). This confirms that $\textit{R}^\textit{3}$*-VAE*'s core innovations (reference vector-based semantic anchoring and gradient-preserving rating mechanism) effectively enhance the quality of generated SID, thereby improving the accuracy of top-ranked results in generative recommendation.

### Online A/B Test

To empirically assess the practical business impact of $\textit{R}^\textit{3}$*-VAE*, we further execute an online A/B test. The experiment evaluated user engagement using two primary metrics: StayTime/U, defined as the average total time spent by a user per day, and LongStay/U, which measures the count of documents on which a user's stay time exceeds ten seconds per user.

Table [\[tab:industrial_online_results\]](#tab:industrial_online_results){reference-type="ref" reference="tab:industrial_online_results"} shows the online performance. The results demonstrate that $\textit{R}^\textit{3}$*-VAE* drives significant improvements in user engagement metrics. For StayTime/U, $\textit{R}^\textit{3}$*-VAE* achieves 2672s, which is 1.60% higher than RQ-VAE (2630s) and 0.83% higher than R-KMeans (2650s). Regarding LongStay/U, $\textit{R}^\textit{3}$*-VAE* yields the highest score 25.35, surpassing RQ-VAE (25.20) and R-KMeans (25.28) by 0.60% and 0.28%, respectively. These online results fully validate that the superior offline performance of $\textit{R}^\textit{3}$*-VAE* translates into tangible business value, effectively enhancing user engagement in real industrial recommendation scenarios.

## Discriminative Recommendation Performance on Industrial Dataset

To validate $\textit{R}^\textit{3}$*-VAE*'s generalization ability in discriminative recommendation scenarios (like Click-Through Rate prediction, a core task in industrial recommender systems), we conduct experiments by replacing the id embedding with each SID on the same industrial dataset.

### Implementation Details

The experiments are conducted on the CTR model. The codebook size is $8192\times8192\times8192$. The framework follows DIN [zhou2018deep], SIM [pi2020search], and RankMixer [zhu2025rankmixer]. We use RMSPropV2 as the optimizer, set batch size to 2048 and initial learning rate to $1 \times 10^{-3}$, and leverage the recent 60 user click sequences as historical behavior features.

### Offline Evaluation

We adopt User Area Under ROC Curve (UAUC) as the core offline evaluation metric. Table [\[tab:metrics2\]](#tab:metrics2){reference-type="ref" reference="tab:metrics2"} presents the offline UAUC performance and SID quality metrics of $\textit{R}^\textit{3}$*-VAE* and baselines. It can be observed that $\textit{R}^\textit{3}$*-VAE* achieves the highest UAUC (0.6669) across all methods, which aligns with its optimal SID quality (highest SC=0.94, lowest PD=-1.980, lowest CR=1.033, and smallest Gini=0.0314).

### Online A/B Test

To quantify the actual gains of the $\textit{R}^\textit{3}$*-VAE* for online services, we conduct an A/B test of RQ-VAE, R-KMeans and $\textit{R}^\textit{3}$*-VAE*, with StayDuration/U (Average Stay Duration per User) and Cold-Start Click Volume as key metrics for Existing and New Users. Table [\[tab:industrial_online_results_din\]](#tab:industrial_online_results_din){reference-type="ref" reference="tab:industrial_online_results_din"} presents the results of the A/B test. The data demonstrate that the $\textit{R}^\textit{3}$*-VAE* achieves a 0.11% and 0.65% improvement in the StayDuration/U for existing and new users compared to R-KMeans, respectively. Meanwhile, the model also drives a significant increase in the click volume of cold-start content (with impression counts below 512), with respective lifts of 4.26% and 15.36% observed among existing and new users. These findings indicate that high-quality SID can bring substantial gains to industrial recommendation systems. Currently, our proposed $\textit{R}^\textit{3}$*-VAE* model has been fully deployed in production services.

## Correlation Between SID Metrics and Downstream Performance

To further explore the relationship between SID quality metrics and downstream performance, we conduct a Spearman rank correlation analysis between the SID metrics (our proposed Semantic Cohesion, Preference Discrimination, and Collision Rate [li2025semantic], Gini coefficient [fu2025forge]) and UAUC (the core downstream discriminative recommendation indicator) or Recall@10 (the core downstream GR indicator) in Table [\[tab:metrics2\]](#tab:metrics2){reference-type="ref" reference="tab:metrics2"}. The Spearman correlation coefficient quantifies the monotonic relationship between two variables, with values ranging from -1 (perfect negative correlation) to 1 (perfect positive correlation).

From the results in Table [\[tab:spearman2\]](#tab:spearman2){reference-type="ref" reference="tab:spearman2"}, we observe consistent yet scenario-adaptive correlation patterns between our proposed SID quality metrics and downstream recommendation performance across both industrial discriminative recommendation tasks (UAUC) and public dataset generative retrieval tasks (Recall@10). Specifically, Semantic Cohesion (SC) demonstrates a strong positive correlation with both UAUC ($\rho = 0.90$) and Recall@10 ($\rho = 0.94$). This confirms that higher intra-cluster semantic consistency of SID universally enhances recommendation accuracy, which aligns with $\textit{R}^\textit{3}$*-VAE* achieving the top SC values and leading downstream performance across all scenarios. Preference Discrimination (PD) exhibits strong negative correlations with both metrics ($\rho = -0.90$ for UAUC; $\rho = -0.75$ for Recall@10). A more negative PD value indicates larger inter-cluster preference divergence, which helps distinguish user preferences and thus improves recommendation relevance. Collision Rate (CR) shows a strong negative correlation with Recall@10 ($\rho = -0.93$) and a moderate negative correlation with UAUC ($\rho = -0.70$). Lower CR values mean fewer SID collisions (i.e., distinct items map to unique SID), reducing retrieval ambiguity and boosting performance---an effect that is more pronounced on public generative retrieval tasks. The Gini coefficient (a measure of codebook imbalance) presents moderate negative correlations with both UAUC ($\rho = -0.70$) and Recall@10 ($\rho = -0.64$), suggesting it has a relatively limited impact on downstream performance compared with SC, PD, and CR.

These unified results reveal that SC and PD are more effective SID quality proxies for industrial discriminative recommendation tasks, while SC and CR show stronger relevance to generative retrieval performance on public datasets. However, considering that PD can be optimized directly via end-to-end training, whereas CR typically requires additional post-processing strategies (e.g., codebook balancing strategy), we ultimately select SC and PD as the core optimization objectives and SID quality evaluation metrics for $\textit{R}^\textit{3}$*-VAE* from the perspective of engineering feasibility. Notably, $\textit{R}^\textit{3}$*-VAE* achieves the optimal combination of these key metrics across both industrial and public datasets, which explains its consistent superiority over baselines.

## Ablation Studies

### Impact of key components

To isolate the contribution of each core component of $\textit{R}^\textit{3}$*-VAE*, we evaluate several ablated variants on Beauty dataset:

- $\textit{R}^\textit{3}$*-VAE* w/o Reference Vector: Removes the reference vector projection layer; initial residual $\mathbf{e}^{(0)} = \mathbf{x}$.

- $\textit{R}^\textit{3}$*-VAE* w/o Rating Quantization: Replaces the dot product rating mechanism with STE (same as RQ-VAE's gradient approximation).

- $\textit{R}^\textit{3}$*-VAE* w/o SC/PD Regularization: Removes the metric-aware regularization term.

Table [\[tab:ablate\]](#tab:ablate){reference-type="ref" reference="tab:ablate"} shows the results. Removing the reference vector projection layer reduces Recall@10 by 10.3% and NDCG@10 by 9.2%, confirming its role in mitigating initialization sensitivity and aligning residuals with semantic structure. Replacing the rating quantization module with STE reduces NDCG@10 by 10.6%, verifying the rating mechanism's value for gradient preservation. Removing SC/PD regularization also weakens the downstream GR performance, highlighting the metrics' role in guiding SID quality.

### Regularization Weight

Table [\[tab:lambda\]](#tab:lambda){reference-type="ref" reference="tab:lambda"} shows Recall@10, NDCG@10, SC and PD as $\lambda$ increases from 0.001 to 0.1 (with $L=3$, $K=256$ fixed). $\lambda=0.01$ is the optimal choice in this scenario.

## Qualitative Analysis

To further validate the effectiveness of the reference vector projection layer in shaping embedding distributions for clustering, we visualize the embeddings before and after projection using two methods: Spherical Distribution (Figure [\[fig:3d_pca_vis\]](#fig:3d_pca_vis){reference-type="ref" reference="fig:3d_pca_vis"}) and Preference Discrimination Angle Distribution (Figure [\[fig:2d_ring_vis\]](#fig:2d_ring_vis){reference-type="ref" reference="fig:2d_ring_vis"}).

### Visualization Analysis

#### Spherical Distribution

Figure [\[fig:3d_pca_vis\]](#fig:3d_pca_vis){reference-type="ref" reference="fig:3d_pca_vis"} compares the 3D PCA projections of original embeddings (left) and projected embeddings (right). The original embeddings exhibit a compact, clustered distribution (concentrated in a small subregion of the PCA space), which limits the discriminability of clusters---similar points are overly aggregated, making it difficult for clustering algorithms to distinguish distinct groups. In contrast, the projected embeddings are spatially dispersed (spread across a broader range of the PCA space) while maintaining structural coherence. This dispersion aligns with the design goal of the reference vector projection layer: it expands the embedding space to enhance inter-cluster separability, a critical prerequisite for effective clustering.

#### Preference Discrimination Angle Distribution

To quantify the distribution of preference discrimination, we use a 2D ring projection (Figure [\[fig:2d_ring_vis\]](#fig:2d_ring_vis){reference-type="ref" reference="fig:2d_ring_vis"}), where points are colored by their angular position (rad) to reflect the distribution spread. For the original embeddings (left), the preference discrimination score is $-0.284$---the points are highly concentrated in a narrow angular range (e.g., red/yellow regions dominate), leading to severe overlap. After projection (right), the preference discrimination score drops to $-1.917$, and points are evenly distributed across all angular regions (covering red, yellow, green, blue, and purple zones). This dispersion ensures that embeddings of distinct clusters occupy non-overlapping subspaces, directly facilitating accurate clustering.

The visualizations in Figure [\[fig:3d_pca_vis\]](#fig:3d_pca_vis){reference-type="ref" reference="fig:3d_pca_vis"} and Figure [\[fig:2d_ring_vis\]](#fig:2d_ring_vis){reference-type="ref" reference="fig:2d_ring_vis"} collectively demonstrate that the reference vector projection layer transforms embeddings from a compact, overlapping distribution to a dispersed and clustering-friendly distribution. By expanding the embedding space and enhancing inter-cluster separability, this layer lays a robust foundation for downstream clustering tasks---addressing the core limitation of original embeddings (poor discriminability) and enabling more accurate and stable cluster assignments.

## Training Stability Analysis {#sec:train_stable}

To further validate the training stability of $\textit{R}^\textit{3}$*-VAE* (a key advantage of its gradient-preserving rating mechanism) and its insensitivity to initialization strategies, we compare the reconstruction loss and codebook usage curves of $\textit{R}^\textit{3}$*-VAE* and RQ-VAE (with/without K-Means initialization) during training, as shown in Fig. [\[fig:training_stability\]](#fig:training_stability){reference-type="ref" reference="fig:training_stability"}.

### Reconstruction Loss Behavior

The left subfigure depicts the reconstruction loss curve over training steps. It can be observed that $\textit{R}^\textit{3}$*-VAE* (both with/without K-Means initialization) shows consistently fast convergence and a tight loss gap between initialization strategies. In contrast, RQ-VAE exhibits a large performance discrepancy between initialization settings. This demonstrates that $\textit{R}^\textit{3}$*-VAE*'s training process is robust to initialization choices, avoiding the sensitivity that plagues traditional RQ methods. RQ-VAE (even with K-Means initialization) shows higher loss fluctuation and a final loss (0.00038) that is 19% higher than $\textit{R}^\textit{3}$*-VAE*.

### Codebook Usage Behavior

The right subfigure presents the codebook usage (proportion of active codewords) over training steps. $\textit{R}^\textit{3}$*-VAE* achieves near-full codebook usage (approaching 1.0) after  20,000 steps, and maintains stable usage throughout training. RQ-VAE with K-Means initialization only reaches  0.7 codebook usage, while RQ-VAE without K-Means initialization suffers from severe codebook collapse (usage drops to  0.05 and remains stagnant). $\textit{R}^\textit{3}$*-VAE* exhibits superior training stability in both loss convergence and codebook utilization, regardless of initialization strategy. This robustness stems from its core innovations (gradient-preserving rating mechanism and reference vector anchoring), which address the training instability bottlenecks of existing VQ-based methods.

# Conclusion

In this paper, we address two critical limitations of existing Semantic Identifier (SID) generation methods for generative recommendation: training instability caused by inadequate gradient propagation and inefficient SID evaluation that relies on costly downstream validation. We propose a novel framework named **Reference Vector-Guided Rating Residual Quantization VAE ($\textbf{R}^\textbf{3}$-VAE)** alongside two SID metrics: Semantic Cohesion and Preference Discrimination. Both metrics exhibit strong correlations with GR performance. Empirical results on six benchmarks demonstrate that $\textit{R}^\textit{3}$*-VAE* outperforms state-of-the-art methods, achieving an average improvement of 14.5% in Recall@10 and 15.5% in NDCG@10 across three public datasets (Beauty, Sports, and Toys). Experiments of the GR and CTR model on a large-scale industrial dataset from Toutiao further demonstrate that our new method exhibits excellent applicability and business value in real-world industrial recommendation scenarios.

# Contributions and Acknowledgments {#contributions}

2\
\
Qiang Wan\
Ze Yang\
Dawei Yang\
Ying Fan\
Xin Yan\
Siyang Liu\
\
\
\
Yicong Liu\
Chenwei Zhang\
Wei Xu\
Jiahao Qin\
Ke Wang\

