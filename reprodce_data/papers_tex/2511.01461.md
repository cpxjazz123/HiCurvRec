
\<ccs2012\> \<concept\> \<concept_id\>10002951.10003317.10003338\</concept_id\> \<concept_desc\>Information systems Retrieval models and ranking\</concept_desc\> \<concept_significance\>500\</concept_significance\> \</concept\> \</ccs2012\>

# Introduction

The evolution of E-commerce has positioned search systems as a pivotal tool for product discovery. In industrial settings, these systems typically adhere to a multi-stage paradigm as \"*semantic understanding - retrieval - ranking*\". Among these components, semantic understanding often hinges on query rewriting, which standardizes vague, misspelled, or synonym-filled user queries to improve retrieval performance. The quality of this foundational step is paramount, as subsequent stages rely heavily on these rewritten queries to function effectively.

<figure id="fig_intro" data-latex-placement="t">
<embed src="intro_cat.pdf" style="width:80.0%" />
<figcaption>An example of Category-Tree in E-commerce.</figcaption>
</figure>

Traditional query rewriting methods, which often rely on rule-based approaches or statistical models, struggle to effectively handle long-tail queries due to their limited ability to generalize. In contrast, LLM-based query rewriting methods [query_rewriting; @liu2024query] leverage the extensive world knowledge embedded in LLMs, significantly improving rewriting performance, particularly for long-tail queries. For instance, ambiguous queries like \"light meals\" are more likely to be expanded into meaningful alternatives (e.g., salad, fruit, whole-grain bread) with LLMs. However, despite these advancements, the decoupled nature of this approach inevitably leads to information loss. By separating semantic understanding from retrieval, potential contextual or intent nuances in the original query may be overlooked, limiting the overall effectiveness of the search system.

The emergence of Generative Retrieval (GR) offers a groundbreaking solution to these challenges by integrating the traditionally decoupled steps of understanding and retrieval into a unified process. Unlike conventional query rewriting methods, which may lead to information loss due to their segmented nature, GR directly retrieves DocIDs based on input queries, fully leveraging the semantic capabilities of LLMs. This approach eliminates the intermediate query rewriting step [dense_1; @dense_2], thereby minimizing potential information loss and addressing the limitations of traditional systems---particularly for ambiguous or complex queries---by tightly coupling query understanding with retrieval.

GR typically operates in two stages: semantic ID indexing and autoregressive generative retrieval. The first stage discretizes the continuous semantic embeddings of documents into token ID sequences, while the second stage autoregressively generates semantic ID tokens. The effectiveness of GR heavily depends on the semantic ID indexing stage, where the discretization process acts as a form of information quantization. High-quality semantic IDs enhance LLM memory and enable accurate retrieval, while poorly constructed IDs degrade performance. An effective semantic ID construction method must satisfy three key properties: ***(1) similar documents should have similar IDs; (2) dissimilar documents should have distinct IDs; and (3) semantic IDs of documents should be unique***.

Despite significant efforts [letter; @cost; @zhang2025hiergr; @zhang2025multi] to improve semantic representation, the use of hierarchical category information---crucial in E-commerce---remains underexplored. Most methods treat category labels as plain text during embedding, limiting their influence on semantic representations. However, hierarchical categories (as shown in Figure [1](#fig_intro){reference-type="ref" reference="fig_intro"}) encode domain-specific knowledge, reflecting expert insights: documents within the same category are naturally more similar than those across categories. Yet, embedding models often fail to fully leverage this structure. Methods like RQ-VAE [rqvae] attempt to capture hierarchy via unsupervised clustering but lack the reliability of expert-defined labels. Other approaches [hi-gen] impose rigid constraints by enforcing intra-category consistency, but this comes at the cost of ignoring global semantic relationships.

In contrast, integrating category information as a soft constraint offers a balanced solution. By treating category labels as guiding signals rather than rigid boundaries, this approach preserves local category-specific information and global semantic coherence, enhancing semantic representations and retrieval performance. To address these limitations, we propose **CA**tegory-**T**ree **I**ntegrated **D**ocument **ID**entifier (CAT-ID$^2$), a novel ID construction method that incorporates hierarchical category tree into the indexing process. Specifically, we use Residual Quantization Variation Encoder (RQ-VAE) [rqvae; @rq-image] to quantize semantic vectors and introduce three key losses: the Hierarchical Class Constraint Loss, which ensures intra-category compactness and inter-category separation; the Cluster Scale Constraint Loss, which prevents encoding collapse; and the Dispersion Loss, which promotes diversity among semantic IDs. These components enable CAT-ID$^2$ to generate IDs aligned with the semantic structure of e-commerce data, improving downstream LLM learning and retrieval performance. Our contributions are summarized as follows:

- We propose a novel ID construction method integrating hierarchical category tree labels, an essential but previously underutilized feature in E-commerce, into the document indexing process.

- We propose a novel combination of loss functions---Hierarchical Class Constraint Loss, Cluster Scale Constraint Loss, and Dispersion Loss---to construct IDs with key semantic properties.

- We conduct extensive offline and online experiments to demonstrate the effectiveness of CAT-ID$^2$.

# Related Work

**Sparse and Dense Retrieval.** Typical sparse retrieval methods [bm25; @tf-idf] calculate term-document matching scores based on sparse text representation but often face challenges like lexical mismatches. Dense Retrieval [dpr; @ance] encodes queries and documents into dense vectors and performs retrieval using Max Inner Product Search. Therefore, DR primarily focuses on improving encoding quality through approaches such as hard negative mining [hard_mining], knowledge distillation [kd], query enhancement with external knowledge [zhang2022mind], and utilizing more advanced encoders [reimers2019sentence].

**Generative Retrieval.** GR constructs IDs using lexical information such as titles [grgr] and urls [ultron] or hierarchical semantic structures [dsi; @lc-rec]. The former leverages the generation capabilities of LLMs but struggles to scale to large datasets, while the latter generates hierarchical IDs yet often overlooks hierarchical category labels. Hi-Gen [hi-gen] is the first to explicitly integrate category labels into ID generation but uses a rigid prefix-based approach that lacks flexibility and fails to capture global semantic relationships. Additionally, some studies [seal; @nci] propose constrained decoding to ensure generated IDs remain within the valid ID sequences.

<figure id="fig_method" data-latex-placement="t">
<img src="model_final.png" style="width:92.0%" />
<figcaption>Overall framework of CAT-ID<span class="math inline">\(^2\)</span>. It comprises two stages: DocID Learning and Generative Model Training. In the DocID Learning, Hierarchical Class Constraint Loss <span class="math inline">\(\mathcal{L}_\text{HCC}\)</span>, Cluster Scale Constraint Loss <span class="math inline">\(\mathcal{L}_\text{CSC}\)</span>, and Dispersion Loss <span class="math inline">\(\mathcal{L}_\text{Dis}\)</span> are introduced alongside the original residual quantinize loss <span class="math inline">\(\mathcal{L}_\text{rq}\)</span>. HCCL integrates prior category information, CSCL ensures uniform codebook utilization to prevent collapse, and Dispersion Loss enforces distinct semantic IDs for different documents.</figcaption>
</figure>

# Methodology

We briefly introduce the process of RQ-VAE. As shown in Figure [2](#fig_method){reference-type="ref" reference="fig_method"}, given a document set $\mathcal{D}=\{(d_1, C_1),\dots,(d_n, C_n)\}$, where $d_i$ represents the document-specific information and $C_i=\{c_{i}^1, \dots, c_{i}^H\}$ denotes its hierarchical category labels with $H$ as the category depth, the input data is first encoded. A sequence-to-sequence model (e.g., BERT [bert] or T5 [t5]) encodes the concatenation of $d_i$ and $C_i$ into a text embedding $\mathbf{d}$, which is then mapped to a latent representation $\mathbf{z}=E (\mathbf{d})$ using a DNN Encoder $E(\cdot)$. The quantization process involves $L$ quantizer layers, each equipped with a codebook $\mathcal{C}^l = \{\mathbf{e}^l_k\}_{k=1}^{K}$, where $K$ is the size of the codebook. At layer $l$, the residual vector $\mathbf{r}^l$ is compared with codebook vectors to compute a probability distribution $\mathbf{p}^l=\text{Softmax}(-\|\mathbf{r}^l-\mathbf{e}^l_k\|_2)$, and the quantization result is $c^l={\arg\max}_k \mathbf{p}^l$. After $L$ layers of quantization, a coarse-to-fine ID sequence $(c^0, \dots, c^{L-1})$ is generated.

The quantized representation $\hat{\mathbf{z}} = \sum_{l=0}^{L-1} \mathbf{e}_{c_l}$ is used to approximate the original latent representation $\mathbf{z}$. The training objective is defined as: 
$$
\mathcal{L}_{\text{recon}} = \|\mathbf{d} - D(\hat{\mathbf{z}})\|_2^2,

\mathcal{L}_{\text{rq}}\! =\!\sum_{l}^{L}\! \left( \|\text{sg}[\mathbf{r}_l]\! -\! \mathbf{e}_{c_l}^l\|_2^2 \!+\! \eta \|\mathbf{r}_l\! -\! \text{sg}[\mathbf{e}_{c_l}^l]\|_2^2 \right),

\mathcal{L}_{\text{RQ-VAE}}  = \mathcal{L}_{\text{recon}} + \mathcal{L}_{\text{rq}},
$$
 where $D(\cdot)$ is the Decoder and $\text{sg}[\cdot]$ denotes the stop-gradient operation.

## Hierarchical Class Constraint Loss

In E-commerce, hierarchical category information is both prevalent and crucial. Documents within the same category naturally exhibit higher similarity, making the hierarchical structure highly advantageous for semantic ID representation. As mentioned above, effective DocIDs ensure similar documents have similar IDs, while dissimilar ones are distinct. However, existing methods [dsi; @hi-gen] that rely on hard partitioning and intra-category clustering often sacrifice global semantic information. To address this, we propose the Hierarchical Class Constraint Loss (HCCL), which incorporates the InfoNCE [infonce] loss into the quantizer layers for contrastive learning. The loss function is defined as:

$$
\mathcal{L}^l_{\text{HCC}} = -\frac{1}{|B|}\sum_{\mathbf{r}^l_a\in B}  \log 
    \frac{\exp(\langle \mathbf{r}^l_{a}, \mathbf{r}^l_{p}\rangle / \tau)}
    {\sum\limits_{\mathbf{r}^l_n\in B} \exp(\langle 
 \mathbf{r}^l_a, \mathbf{r}^l_n\rangle / \tau)},
$$
 where $\mathbf{r}^l_a$, $\mathbf{r}^l_p$, and $\mathbf{r}^l_n$ represent the anchor, positive, and negative samples. $B$ is the data batch, $\tau$ is the temperature coefficient, and $\langle \cdot, \cdot \rangle$ refers to the cosine similarity. Each quantizer layer corresponds to a specific category depth, leveraging both global semantic information and category labels.

In our approach, documents within the same category are treated as positive examples, while those from different categories are treated as negative examples. To further enhance inter-category separability, starting from the second quantizer layer, we adopt a hard negative mining strategy. Specifically, we select negative examples that belong to the same category in the previous layer but fall into different subcategories in the current layer. This strategy effectively encourages semantically similar documents to cluster closer together while pushing apart dissimilar ones. It is worth noting that **the maximum depth $H$ of the category tree must be smaller than the maximum depth $L$ of the RQ-VAE**. This ensures that the model retains sufficient learning capacity and avoids collapsing into a simple category-tree structure.

## Cluster Scale Constraint Loss {#ps:collapse}

While HCCL effectively enforces hierarchical constraints, it may encounter a collapse issue during optimization. For instance, in the first layer, if the number of item categories $|C^1|$ is smaller than the number of codebook entries $K$, samples from each category might exclusively occupy a single codebook entry. While this satisfies the constraints of HCCL, it leads to inefficient utilization of the codebook. To address this, we propose the Cluster Scale Constraint Loss (CSCL), defined as:

$$
\mathcal{L}_{\text{CSC}}^l = \text{KL}(\frac{\sum\limits_{i}^{|B|}\mathbf{p}^l_i}{|B|}||\frac{1}{K}\cdot\mathbf{1})+\text{KL}(\frac{1}{K}\cdot\mathbf{1}||\frac{\sum\limits_{i}^{|B|}\mathbf{p}^l_i}{|B|}),
$$
 where $\text{KL}(\cdot)$ denotes the KL-divergence, $\mathbf{p}^l_i$ represents the probability distribution over codebook entries for the $i$-th document, and $\mathbf{1}$ is a vector of ones. The bidirectional KL-divergence in CSCL serves two purposes: the first term discourages the overuse of certain codebook entries, while the second penalizes unused entries. CSCL penalizes imbalanced assignments by encouraging the average distribution of samples across codebook entries to approach uniformity. Consequently, it significantly improves the utilization efficiency of the codebook.

## Dispersion Loss

Different documents should have distinct semantic IDs. To enhance the distinctiveness of generated IDs, we introduce the Dispersion Loss. The key idea is to encourage reconstructed embeddings $\hat{\mathbf{z}}$ to be as distinct as possible. This translates to maximizing the dissimilarity of $\hat{\mathbf{d}} = D(\hat{\mathbf{z}})$ across all data points. Therefore, we adopt the InfoNCE loss to achieve this, defined as:

$$
\mathcal{L}_{\text{dif}} = -\frac{1}{|B|}\sum_{\hat{\mathbf{z}}_i\in B}  \log 
    \frac{\exp(\langle \hat{\mathbf{z}}_i, \hat{\mathbf{z}}_i\rangle / \tau)}
    {\sum\limits_{\hat{\mathbf{z}}_j\in B} \exp(\langle 
 \hat{\mathbf{z}}_i, \hat{\mathbf{z}}_j\rangle / \tau)},
$$
 where $\hat{\mathbf{z}}_i$ denotes the reconstructed embedding of a sample, and $\hat{\mathbf{z}}_j$ represents other reconstructed embeddings in the same batch $B$. This loss pushes all reconstructed embeddings apart, enhancing distinctiveness. When combined with the reconstruction loss $\mathcal{L}_{\text{recon}}= \|\mathbf{d} - D(\hat{\mathbf{z}})\|_2^2$, which ensures $\hat{\mathbf{d}}$ closely approximates the original embedding $\mathbf{d}$, the overall objective balances two goals: making $\hat{\mathbf{d}}_i$ similar to its original embedding $\mathbf{d}_i$ while being dissimilar to embeddings of other samples $\mathbf{d}_j$ ($j \neq i$). We redefine this objective as the Dispersion Loss (DisL), expressed as:

$$
\mathcal{L}_{\text{Dis}}= -\frac{1}{|B|}\sum_{\hat{\mathbf{d}}_i\in B}  \log 
    \frac{\exp(\langle \hat{\mathbf{d}}_i, {\mathbf{d}}_i\rangle / \tau)}
    {\sum\limits_{{\mathbf{d}}_j\in B} \exp(\langle 
 \hat{\mathbf{d}}_i, {\mathbf{d}}_j\rangle / \tau)}.
$$

This loss can directly replace $\mathcal{L}_{\text{recon}}$. Interestingly, we note that the form of this loss is similar to a contrastive loss used in CoST [cost]. However, it is important to emphasize that our motivation is fundamentally different. The loss in CoST aims to capture essential neighborhood relationships for effective item modeling in recommender systems, whereas our DisL is specifically designed to ensure the distinctiveness of reconstructed embeddings for ID generation.

## Training & Inference

**ID Tokenization**. The model is trained by combining $\mathcal{L}_{\text{rq}}$ with the three constraint losses introduced earlier. The overall objective function is defined as:

$$
\mathcal{L}_{\text{ID}}=\mathcal{L}_{\text{rq}}+ %\!+\!
    \alpha\mathcal{L}_{\text{Dis}}+
    \beta\sum_l^L\mathcal{L}_{\text{HCC}}^l+ %\!+\!
    \gamma\sum_l^L\mathcal{L}_{\text{CSC}}^l, %\!+\!
$$
 where $\alpha$, $\beta$, and $\gamma$ are hyperparameters balancing different losses. For DocIDs that remain colliding after being generated by the RQ-VAE, we adopt the Sinkhorn algorithm [cuturi2013sinkhorn] as a post-processing step to reassign unique DocIDs.

**Sequence Modeling**. Following TIGER [tiger], we fine-tune the LLM using the generated ID sequences. New tokens are introduced into the LLM, and the model is optimized using the following objective:

$$
\mathcal{L}_\text{Seq} = -\sum_{t=1}^{T} \log P(y_t | y_{<t}, q),
$$
 where $y_t$ denotes the token at time step $t$, $y_{<t}$ represents all preceding tokens, and $q$ is the input query. This objective enables the model to learn the conditional probability distribution over ID sequences of a given query. During inference, Beam Search is used to generate multiple candidate document IDs for a given query $q$.

# Experiments

In this section, we analyze the effectiveness of our proposed model, CAT-ID$^2$, and address the following research questions. **RQ1**: How does CAT-ID$^2$ perform compared to other baselines? **RQ2**: What is the contribution of each module in CAT-ID$^2$ to the overall performance? **RQ3**: What is the quality of DocID generated by CAT-ID$^2$? **RQ4**: How do different hyperparameters affect CAT-ID$^2$? **RQ5**: What is the training efficiency of CAT-ID$^2$? **RQ6**: How does CAT-ID$^2$ perform in real-world deployment scenarios?

+-------------+---------+---------------------+---------------------+
| Dataset     | Docs    | Train               | Test                |
+:============+:=======:+:=======:+:=========:+:=======:+:=========:+
| 3-4 (lr)5-6 |         | Queries | Q-D Pairs | Queries | Q-D Pairs |
+-------------+---------+---------+-----------+---------+-----------+
| ESCI-us     | 386,392 | 20,001  | 341,460   | 5,800   | 29,351    |
+-------------+---------+---------+-----------+---------+-----------+
| ESCI-es     | 131,935 | 5,350   | 121,297   | 1,612   | 12,176    |
+-------------+---------+---------+-----------+---------+-----------+
| ESCI-jp     | 152,845 | 6,458   | 139,508   | 1,832   | 14,353    |
+-------------+---------+---------+-----------+---------+-----------+

: Statistics of processed ESCI datasets. {#tab:statics}

[]{#tab:statics label="tab:statics"}

## Settings

**Datasets.** We use the ESCI[^1] [esci], a publicly available multilingual large-scale E-commerce search dataset, including queries and product information in **English (us)**, **Spanish (es)**, and **Japanese (jp)**. Each query is associated with up to 40 potentially relevant products labeled by relevance levels: Exact (E), Substitute (S), Complement (C), and Irrelevant (I), and products include multi-level category information with depths ranging from 2 to 7. For preprocessing, we remove products whose category depth is less than 3. For those with a category depth greater than 3, we truncate the depth to 3. During sequence modeling, only query-document pairs with relevance levels of E and S are used for training. Additionally, all products in the test set are ensured to also appear in the training set. The dataset statistics are summarized in Table [1](#tab:statics){reference-type="ref" reference="tab:statics"}.

+-----------------+-----------------------------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------+
| Model           | **ESCI-us** (Recall)                                                                                            | **ESCI-es** (Recall)                                                                                      | **ESCI-jp** (Recall)                                                                                      |
+:===============:+:==================:+:====================:+:=====================:+:=====================:+:===================:+:==================:+:==================:+:===================:+:===================:+:===================:+:==================:+:==================:+:===================:+:===================:+:===================:+
| 2-16            | \@5                | \@10                 | \@20                  | \@50                  | \@100               | \@5                | \@10               | \@20                | \@50                | \@100               | \@5                | \@10               | \@20                | \@50                | \@100               |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| BM-25           | 3.35               | 5.68                 | 9.05                  | 14.69                 | 19.42               | 3.10               | 5.19               | 8.40                | 13.75               | 18.85               | 2.56               | 3.23               | 3.85                | 4.45                | 4.86                |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| DPR             | [3.84]{.underline} | **6.77**             | **10.88**             | **18.76**             | **26.34**           | 2.77               | 4.64               | 7.63                | 13.73               | 19.50               | 2.86               | 4.45               | 6.45                | 10.05               | 14.10               |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| Sen-T5          | 3.04               | 4.98                 | 8.32                  | 14.80                 | [23.47]{.underline} | --                 | --                 | --                  | --                  | --                  | --                 | --                 | --                  | --                  | --                  |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| MPNet           | 1.70               | 2.88                 | 4.62                  | 8.62                  | 13.08               | 1.69               | 3.04               | 4.94                | 8.00                | 11.69               | 0.57               | 0.85               | 1.19                | 1.65                | 2.07                |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| DSI~naive~      | 0.19               | 0.27                 | 0.38                  | 0.66                  | 1.05                | 1.22               | 2.22               | 3.66                | 6.09                | 8.84                | 1.05               | 1.76               | 2.91                | 5.07                | 6.73                |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| DSI~semantic~   | 1.29               | 2.09                 | 3.23                  | 5.31                  | 7.51                | 4.61               | 7.93               | 12.96               | 21.37               | 27.28               | 3.06               | 5.52               | 9.44                | 16.55               | 21.47               |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| Hi-Gen          | 1.82               | 2.93                 | 4.40                  | 7.00                  | 9.60                | 4.87               | 8.31               | 13.60               | 22.00               | 28.15               | 3.44               | 6.08               | 10.75               | 17.32               | 22.96               |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| NCI             | 2.67               | 4.55                 | 6.48                  | 10.59                 | 16.82               | 5.16               | 8.98               | 14.11               | 22.56               | 29.32               | 3.82               | 6.95               | 11.47               | 17.65               | 23.71               |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| TIGER           | 2.86               | 4.93                 | 7.86                  | 13.42                 | 18.59               | [5.70]{.underline} | [9.45]{.underline} | [15.31]{.underline} | [24.14]{.underline} | [31.08]{.underline} | [4.32]{.underline} | [7.64]{.underline} | [12.40]{.underline} | [20.21]{.underline} | [25.83]{.underline} |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| CAT-ID$^2$(256) | 3.64               | 5.86                 | 8.99                  | 15.17                 | 21.00               | **6.09**\*         | **10.14**\*        | **15.97**\*         | **24.79**\*         | **32.10**\*         | **4.90**\*         | 7.89               | 12.39               | 20.23               | 26.61               |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+
| CAT-ID$^2$(512) | **3.97**\*         | [6.54]{.underline}\* | [10.21]{.underline}\* | [16.75]{.underline}\* | 23.37\*             | 5.38               | 9.71               | 15.50               | 24.73               | 31.60               | 4.57               | **8.09**\*         | **13.06**\*         | **21.88**\*         | **28.14**\*         |
+-----------------+--------------------+----------------------+-----------------------+-----------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+--------------------+--------------------+---------------------+---------------------+---------------------+

[]{#tab:Main label="tab:Main"}

**Baselines**. To evaluate our model, we compare it against three baseline categories: sparse, dense, and GR models. For sparse retrieval, we use BM25 [bm25]. For dense retrieval, we include DPR [dpr], Sentence-T5 [sentence-t5], and Multilingual MPNet [song2020mpnet]. For GR models, we evaluate DSI [dsi], NCI [nci], Hi-Gen [hi-gen] and TIGER [tiger].

**Evaluation**. We use **Recall@k** for evaluation. Similar to prior works [genret; @hi-gen], we do not use NDCG because ranking performance is not the primary concern at the recall stage. **Recall@k** measures the proportion of relevant items retrieved within the top-k results, reflecting the model's capability to identify relevant candidates.

**Implementation Details.** We reproduce the baselines on the ESCI dataset using open-source code, with all experiments utilizing the T5-base model [t5] as the backbone for GR models. For RQ-VAE, we set the codebook to $L = 4$ layers and trained it for 300 epochs. We use $K = 256$ and $K = 512$ entries per layer. The batch size $|B|$ is set to 4096, and we use the AdamW optimizer. The hyperparameters are configured as $\alpha=0.1$, $\beta=0.0001$, and $\gamma=1.0$. All experiments are conducted on a platform with eight A100 80GB GPUs. Since a multilingual version of Sentence-T5 is not available, we only report results on ESCI-us.

## Overall Perfomance (RQ1)

Table [\[tab:Main\]](#tab:Main){reference-type="ref" reference="tab:Main"} presents the experimental results. Here, we derive the following observations: 1) CAT-ID$^2$ achieves the best performance among all GR methods. In addition, our model also outperforms all DR models on the ESCI-es and ESCI-jp datasets. This demonstrates the effectiveness of the proposed method, particularly in the GR paradigm. 2) Our model substantially improves upon TIGER, which itself surpasses DSI~semantic~. This hierarchy highlights that high-quality identifiers are a critical factor for enhancing model performance. 3) The optimal codebook size is dependent on the data scale. Larger datasets require bigger codebooks, while smaller datasets suffer performance loss from overly large ones. 4) Hi-Gen's performance is comparable to DSI-Semantic because it similarly relies on hierarchical K-means clustering. This approach **lacks the global semantic information captured by RQ-VAE-based methods, resulting in inferior performance** relative to TIGER and CAT-ID$^2$.

  Model                  R@10                 R@50                  R@100
  ---------------------- -------------------- --------------------- ---------------------
  \(0\) TIGER                                                       
  \(1\)   (0)+HCCL                                                  
  \(2\)   (0)+CSCL                                                  
  \(3\)   (1)+CSCL       [5.35]{.underline}   [14.69]{.underline}   [19.05]{.underline}
  \(4\)   (0)+DisL                                                  
  \(5\)   (1)+DisL                                                  
  \(6\)     CAT-ID$^2$   **5.86**             **15.17**             **21.00**

  : Ablation Study on ESCI-us. "+" indicates the addition of a specific module {#tab:ablation}

[]{#tab:ablation label="tab:ablation"}

## Ablation Study (RQ2)

To investigate the roles of different modules in CAT-ID$^2$, we conduct ablation studies on ESCI-us. The experimental results of several model variants are shown in Table [2](#tab:ablation){reference-type="ref" reference="tab:ablation"}, where "+" indicates the addition of a specific module to a variant. Based on these results, we draw the following conclusions: 1) Using HCCL or CSCL individually imposes overly strong constraints on specific model aspects, leading to degraded performance. 2) HCCL alone is prone to model collapse (as discussed in Section [3.2](#ps:collapse){reference-type="ref" reference="ps:collapse"}). However, combining it with either CSCL or DisL effectively alleviates this issue and improves performance, demonstrating the complementary nature of these loss functions. 3) The best performance is achieved when all three losses (HCCL, CSCL, and DisL) are applied together (CAT-ID$^2$). This is likely because DisL provides a strong stabilizing effect, enabling HCCL and CSCL to function as effective constraints without over-restricting the codebook distribution. This balanced interaction significantly enhances the model's performance.

As shown in Table [3](#cate_info){reference-type="ref" reference="cate_info"}, we also analyze the impact of removing explicit category information from the input (denoted as \"w/o cate info\"). This led to only a minor performance drop across all models, **confirming our hypothesis that the impact of category information would be limited due to the presence of other rich textual features in the embeddings**, reducing the model's reliance on this explicit feature. In particular, our model achieves the smallest drop in recall when category information is removed, highlighting its effectiveness.

+----------------+----------------------------------------------------------------------------------------------------------+
| **Model**      | **Recall**                                                                                               |
+:==============:+:==================:+:==================:+:==================:+:===================:+:===================:+
| 2-6            | \@5                | \@10               | \@20               | \@50                | \@100               |
+----------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| DSI-Semantic   | 1.29               | 2.10               | 3.24               | 5.31                | 7.51                |
+----------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| wo cate info   | 1.22               | 1.93               | 3.10               | 5.15                | 7.33                |
+----------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| TIGER          | 2.86               | 4.94               | 7.86               | 13.42               | 18.60               |
+----------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| wo cate info   | 2.70               | 4.85               | 7.69               | 13.27               | 18.23               |
+----------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| **CAT-ID$^2$** | **3.64**           | **5.87**           | **8.99**           | **15.17**           | **21.00**           |
+----------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| wo cate info   | [3.60]{.underline} | [5.79]{.underline} | [8.90]{.underline} | [15.13]{.underline} | [20.95]{.underline} |
+----------------+--------------------+--------------------+--------------------+---------------------+---------------------+

: Ablation study about category information. \"wo cate info\" denotes removing category information in embedding. {#cate_info}

[]{#cate_info label="cate_info"}

+-----------------+----------------------------------------------------------------------------------------------------------+---+
| **Model**       | **Recall**                                                                                               |   |
+:===============:+:==================:+:==================:+:==================:+:===================:+:===================:+:=:+
| 2-6             | \@5                | \@10               | \@20               | \@50                | \@100               |   |
+-----------------+--------------------+--------------------+--------------------+---------------------+---------------------+---+
| TIGER           | 2.86               | 4.93               | 7.86               | 13.42               | 18.59               |   |
+-----------------+--------------------+--------------------+--------------------+---------------------+---------------------+---+
| Random Sampling | [3.50]{.underline} | [5.61]{.underline} | [8.76]{.underline} | [14.78]{.underline} | [20.34]{.underline} |   |
+-----------------+--------------------+--------------------+--------------------+---------------------+---------------------+---+
| 1 level         | 3.19               | 5.33               | 8.34               | 13.99               | 19.00               |   |
+-----------------+--------------------+--------------------+--------------------+---------------------+---------------------+---+
| 2 level         | 3.28               | 5.46               | 8.57               | 14.24               | 19.21               |   |
+-----------------+--------------------+--------------------+--------------------+---------------------+---------------------+---+
| 2&3 level       | 3.46               | 5.57               | 8.68               | 14.49               | 19.96               |   |
+-----------------+--------------------+--------------------+--------------------+---------------------+---------------------+---+
| 3 level (Ours)  | **3.65**           | **5.87**           | **8.99**           | **15.17**           | **21.00**           |   |
+-----------------+--------------------+--------------------+--------------------+---------------------+---------------------+---+

: Ablation study on category depth. {#depth}

[]{#depth label="depth"}

<figure id="fig:layer1and2and3" data-latex-placement="t">
<figure id="fig:distribution_layer1">
<img src="category_visualization.png" />
<figcaption>The first category level.</figcaption>
</figure>
<figure id="fig:distribution_layer2">
<img src="category_visualization_l2.png" />
<figcaption>The second category level.</figcaption>
</figure>
<figure id="fig:distribution_layer3">
<img src="category_visualization_l3.png" />
<figcaption>The third category level.</figcaption>
</figure>
<figcaption>Layer distribution of IDs across the top 10 categories. Larger nodes indicate a greater number of samples within the corresponding codebook.</figcaption>
</figure>

<figure id="fig:tsne" data-latex-placement="t">
<figure id="fig:catid2_tsne">
<embed src="tsne_visualization_cat_l1_4.pdf" />
<figcaption>CAT-ID<span class="math inline">\(^2\)</span></figcaption>
</figure>
<figure id="fig:tiger_tsne">
<embed src="tsne_visualization_rq_l1_4.pdf" />
<figcaption>TIGER</figcaption>
</figure>
<figure id="fig:hccl_tsne">
<embed src="tsne_visualization_only_l1_4.pdf" />
<figcaption>Only HCCL</figcaption>
</figure>
<figcaption>Visualization of different documents under four categories: 1) Toy &amp; Games. 2) Clothing, Shoes &amp; Jewelry. 3) Arts, Crafts &amp; Sewing. 4) Cell Phones &amp; Accessories.</figcaption>
</figure>

## Analysis of Generated DocIDs (RQ3)

To better understand the distribution across different layers, we visualize the connections among DocID layers in Figure [6](#fig:layer1and2and3){reference-type="ref" reference="fig:layer1and2and3"}. Blue nodes represent distinct categories. Nodes in other colors correspond to the four layers of codebooks, with each layer containing 512 codebooks. Node size reflects the number of samples per codebook, and edge thickness denotes the degree of overlap between connections. The results demonstrate that CAT-ID$^2$ effectively achieves assigning similar IDs to documents within the same category. On the other hand, the distributions in the higher layers of DocIDs resemble those produced by TIGER, displaying a more dispersed and less clustered pattern. This highlights CAT-ID$^2$'s ability to generate DocIDs that are not only semantically meaningful but also distinct, leveraging document hierarchies in the process.

We further visualize document representations encoded by the RQ-VAE DNN encoder using t-SNE [van2008visualizing] (Figure [10](#fig:tsne){reference-type="ref" reference="fig:tsne"}). Within the same category, CAT-ID$^2$ produces more compact representations compared to TIGER, avoiding the issue of scattered points. However, when only HCCL is used, the intra-category distinguishability is insufficient. The introduction of CSCL and DisL effectively addresses this issue, achieving a balance where representations are relatively compact within categories without collapsing entirely. This ensures the clear distinguishability of different item IDs.

+--------------------------+----------------------------------------------------------------------------------------------------------+
| **Model**                | **Recall**                                                                                               |
+:========================:+:==================:+:==================:+:==================:+:===================:+:===================:+
| 2-6                      | \@5                | \@10               | \@20               | \@50                | \@100               |
+--------------------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| TIGER(3 layers)          | 2.88               | 4.87               | 7.44               | 12.64               | 17.38               |
+--------------------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| **CAT-ID$^2$(3 layers)** | 2.97               | 5.00               | 7.83               | 12.93               | 17.50               |
+--------------------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| TIGER(4 layers)          | 2.86               | 4.94               | 7.86               | 13.42               | 18.60               |
+--------------------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| **CAT-ID$^2$(4 layers)** | **3.64**           | **5.87**           | **8.99**           | **15.17**           | **21.00**           |
+--------------------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| TIGER(5 layers)          | 3.06               | 5.01               | 7.87               | 13.40               | 17.99               |
+--------------------------+--------------------+--------------------+--------------------+---------------------+---------------------+
| **CAT-ID$^2$(5 layers)** | [3.13]{.underline} | [5.12]{.underline} | [8.11]{.underline} | [13.68]{.underline} | [19.03]{.underline} |
+--------------------------+--------------------+--------------------+--------------------+---------------------+---------------------+

: Impact of the number of the layers of RQ-VAE. {#layers}

[]{#layers label="layers"}

<figure id="fig:hyper_parameter" data-latex-placement="t">
<figure id="fig:alpha_10">
<img src="alpha10_plot.png" />
<figcaption><span class="math inline">\(R@10\)</span> with <span class="math inline">\(\alpha\)</span></figcaption>
</figure>
<figure id="fig:alpha_100">
<img src="alpha100_plot.png" />
<figcaption><span class="math inline">\(R@100\)</span> with <span class="math inline">\(\alpha\)</span></figcaption>
</figure>
<figure id="fig:beta_10">
<img src="beta10_plot.png" />
<figcaption><span class="math inline">\(R@10\)</span> with <span class="math inline">\(\beta\)</span></figcaption>
</figure>
<figure id="fig:beta_100">
<img src="beta100_plot.png" />
<figcaption><span class="math inline">\(R@100\)</span> with <span class="math inline">\(\beta\)</span></figcaption>
</figure>
<figure id="fig:gamma_10">
<img src="gamma10_plot.png" />
<figcaption><span class="math inline">\(R@10\)</span> with <span class="math inline">\(\gamma\)</span></figcaption>
</figure>
<figure id="fig:gamma_100">
<img src="gamma100_plot.png" />
<figcaption><span class="math inline">\(R@100\)</span> with <span class="math inline">\(\gamma\)</span></figcaption>
</figure>
<figure id="fig:codebook">
<img src="codebook10_plot.png" />
<figcaption><span class="math inline">\(R@10\)</span> on codebook size</figcaption>
</figure>
<figure id="fig:codebook">
<img src="codebook100_plot.png" />
<figcaption><span class="math inline">\(R@100\)</span> on codebook size</figcaption>
</figure>
<figcaption>The impact of different loss weights (<span class="math inline">\(\alpha\)</span>, <span class="math inline">\(\beta\)</span>, <span class="math inline">\(\gamma\)</span>), codebook size, and category depth on model performance. </figcaption>
</figure>

## Hyperparameter Analysis (RQ4)

**Category Depth** We first analyze the impact of category depth, as shown in Table [4](#depth){reference-type="ref" reference="depth"}. Here, \"1 layer\", \"2 layer\", and \"3 layer\" refer to using category information with 1, 2, and 3 layers of depth, respectively. The \"2&3 layer\" setting refers to randomly selecting half of the third-layer categories, masking their third-layer information, and merging them using their corresponding second-layer category. The results demonstrate that model performance improves as the category depth increases, highlighting the advantage of utilizing a deeper category hierarchy. **The performance of the \"2&3 layer\" setting also indicates that our method remains effective even when the category paths are of unequal length, not just when all categories have the same depth**.

**Sampling Method** Furthermore, compare our hard negative sampling strategy against a global negative sampling baseline. In our approach, hard negatives are sourced from the same parent category as the positive sample. This method proves to be markedly superior. *The rationale is that distinguishing between a positive sample and its highly similar hard negatives compels the model to learn a more refined and robust feature space*. Consequently, this process enhances the separability between different categories.

<figure id="fig:wordcloud" data-latex-placement="htbp">
<figure id="fig:1">
<embed src="wordcloud_418_level1.pdf" />
<figcaption>First ID:<code>&lt;a_418&gt;</code></figcaption>
</figure>
<figure id="fig:2">
<embed src="wordcloud_418_54_level2.pdf" />
<figcaption>Second ID:<code>&lt;a_418&gt;&lt;b_54&gt;</code></figcaption>
</figure>
<figure id="fig:3">
<embed src="wordcloud_418_509_level2.pdf" />
<figcaption>Second ID:<code>&lt;a_418&gt;&lt;b_509&gt;</code></figcaption>
</figure>
<figure id="fig:7">
<embed src="wordcloud_312_level1.pdf" />
<figcaption>First ID:<code>&lt;a_312&gt;</code></figcaption>
</figure>
<figure id="fig:8">
<embed src="wordcloud_312_229_level2.pdf" />
<figcaption>Second ID:<code>&lt;a_312&gt;&lt;b_229&gt;</code></figcaption>
</figure>
<figure id="fig:9">
<embed src="wordcloud_312_454_level2.pdf" />
<figcaption>Second ID:<code>&lt;a_312&gt;&lt;b_454&gt;</code></figcaption>
</figure>
<figcaption>Case studies of word clouds on the generative DocIDs.</figcaption>
</figure>

**Layers of RQ-VAE** We examine the effect of varying the number of RQ-VAE layers, as presented in Table [5](#layers){reference-type="ref" reference="layers"}. Both TIGER and CAT-ID$^2$ show improved performance with more layers initially, followed by a decline. We attribute this trend to the following reasons: 1) With too few RQ-VAE layers, the codebook representation space is limited (e.g., $256^3$), resulting in higher codebook collisions and reduced discriminative power of the generated IDs. 2) Conversely, with too many layers, the representation space becomes excessively sparse (e.g., $256^5$), which hampers retrieval performance due to underutilization of the codebook and increases memory overhead for LLMs because of longer IDs. Crucially, CAT-ID$^2$ consistently outperforms TIGER across all metrics, regardless of the number of layers, highlighting its robustness and effectiveness.

**Loss Weights** The effects of different loss weights on $R@10$ and $R@100$ are illustrated in Figure [19](#fig:hyper_parameter){reference-type="ref" reference="fig:hyper_parameter"}. The weights $\alpha$, $\beta$, and $\gamma$ correspond to the Dispersion Loss, Hierarchical Class Constraint Loss, and Cluster Scale Constraint Loss, respectively. As shown in Figures [11](#fig:alpha_10){reference-type="ref" reference="fig:alpha_10"} and [12](#fig:alpha_100){reference-type="ref" reference="fig:alpha_100"}, increasing $\alpha$ initially improves the performance, but after reaching a certain point, the performance begins to decline. This occurs because an excessively large $\alpha$ forces the document representations to cluster too separately, disrupting their inherent relationships. On the other hand, setting $\alpha$ too small reduces the discriminability among documents, leading to performance degradation. Figures [13](#fig:beta_10){reference-type="ref" reference="fig:beta_10"} and [14](#fig:beta_100){reference-type="ref" reference="fig:beta_100"} show the results under different levels of category constraints, which similarly exhibit an initial increase in performance followed by a decline. We hypothesize that when $\beta$ is too large, the constraints are too strict, so the model just follows the original category tree and cannot learn extra information. Conversely, when $\beta$ is too small, the model introduces insufficient category information, resulting in suboptimal performance. The same reasoning applies to $\gamma$, as shown in Figures [15](#fig:gamma_10){reference-type="ref" reference="fig:gamma_10"} and [16](#fig:gamma_100){reference-type="ref" reference="fig:gamma_100"}. When $\gamma$ is too large, the codebook approaches an almost uniform distribution. On the other hand, when $\gamma$ is too small, it fails to balance the risk of collapse introduced by the category constraint.

**Codebook Size** We conduct experiments on the codebook size for both TIGER and CAT-ID$^2$, as shown in Figure [18](#fig:codebook){reference-type="ref" reference="fig:codebook"}. The performance of both models initially improves as the codebook size increases but then begins to decline. This is because a codebook that is too small lacks sufficient discriminability for ID differentiation, while an overly large codebook leads to overly dispersed distributions, which harms model performance. Notably, CAT-ID$^2$ consistently outperforms TIGER across different codebook sizes.

       Model          Total Training Time
  --------------- ----------------------------
    DSI~naive~        28.2H (one A100 80G)
   DSI~semantic~      15.7H (one A100 80G)
       TIGER          19.9H (one A100 80G)
        NCI           32.5H (one A100 80G)
      GenRet       35.1H (**eight** A100 80G)
    CAT-ID$^2$        24.8H (one A100 80G)

  : Comparison of different models over training time. Total time (Hours) includes the duration for both DocID learning and generative model training. {#tab:time}

[]{#tab:time label="tab:time"}

## Training Efficiency (RQ5)

Training efficiency is critical in industrial applications. To evaluate this, we compare the training time of different models in Table [6](#tab:time){reference-type="ref" reference="tab:time"}. As shown, the introduction of contrastive learning does lead to an increase in complexity compared to TIGER. However, the majority of the time consumption is concentrated on the training of the generative model, and the additional time required constitutes only a small fraction of the total duration. This increase is acceptable for practical applications.

\|c\|c\|c\|\>m3.4cm\|\>m3.6cm\|\>m3.6cm\| **Level 1** & **Level 2** & **Level 3** & **Title** & **semantic id (CAT-ID$^2$)** & **semantic id (TIGER)**\
& & & adidas Women's Ultraboost Running Shoe & \<c_205\>\<d_19\> & \<c_203\>\<d_133\>\
& & & Nike Women's Downshifter 9 Sneaker & \<c_32\>\<d_0\> & \<c_177\>\<d_164\>\
& & & DailyShoes Women's Embroidered Legend Toe\... & \<b_182\>\<c_67\>\<d_19\> & \<c_124\>\<d_23\>\
& & & Milumia Womens Vintage Boho Button Up Split Floral\... & \<c_205\>\<d_30\> & \<c_158\>\<d_22\>\
& & & REORIA Women's Sexy Sleeveless Racer Back\... & \<c_116\>\<d_238\> & \<c_121\>\<d_20\>\
& & & Costa Del Mar Women's Panga Square Sunglasses & \<b_225\>\<c_186\>\<d_105\> & \<c_135\>\<d_2\>\
& & & WERFORU No Buckle Stretch Belt For Women\... & \<b_181\>\<c_230\>\<d_4\> & \<c_39\>\<d_163\>\
& & & Chala Crossbody Cell Phone Purse - Women\... & \<b_140\>\<c_230\>\<d_0\> & \<c_166\>\<d_63\>\
& & & Nylon Travel Tote Cross-body Carry On Bag\... & \<b_200\>\<c_46\>\<d_96\> & \<b_85\>\<c_112\>\<d_170\>\
& & & Womens High Waist Yoga Pants Tummy Control\... & \<c_227\>\<d_9\> & \<b_188\>\<c_127\>\<d_81\>\
& & & DILANNI Women's High Waist Yoga Shorts\... & \<c_124\>\<d_0\> & \<b_169\>\<c_121\>\<d_0\>\

[]{#case label="case"}

     Query     Ave. Orders
  ----------- -------------
   Ambiguous    $+0.33\%$
   Precise_1    $+0.08\%$
   Precise_2    $+0.10\%$
   Long-tail    $+0.24\%$
    Overall     $+0.13\%$

  : Results of online A/B Test. We present the relative increase to the online production system. {#tab:A/B}

[]{#tab:A/B label="tab:A/B"}

## Online A/B Test (RQ6)

CAT-ID$^2$ was deployed in the recall stage of our online search system for a 10-day A/B test on the e-commerce platform. To address latency constraints, we combined methods from Hi-Gen [hi-gen] and GDR [gdr], truncating results based on intermediate node clusters and using Dense Retrieval (DR) scores as the truncation criterion. The results are summarized in Table [7](#tab:A/B){reference-type="ref" reference="tab:A/B"}.

The first column shows different query intents, with actual intent names anonymized for confidentiality. Query intents were determined using a rule-based approach after named entity recognition, following the priority order: Ambiguous → Precise_1 → Precise_2 → Long-tail. The key metric is the average number of orders per thousand users, which is critical in our business, where even a 0.1% improvement is significant. As shown in the table, compared to our existing recall system, CAT-ID$^2$ performed particularly well on Ambiguous and Long-tail queries, with improvements of 0.33% and 0.24%, respectively. For Precise_1 and Precise_2 queries, the gains were smaller but still meaningful, at +0.08% and +0.10%. Overall, CAT-ID$^2$ increased average orders by +0.13%.

It is worth noting that our recall system integrates multiple retrieval methods, including sparse and dense retrieval and LLM-based query rewriting. On this foundation, our GR model delivered better performance, demonstrating that the end-to-end GR paradigm effectively mitigates information loss caused by traditional decoupled query understanding. This highlights the strong potential of end-to-end GR as an emerging approach in real-world retrieval scenarios.

## Case Study

**Word clouds of product titles.** Figure [26](#fig:wordcloud){reference-type="ref" reference="fig:wordcloud"} uses word clouds to illustrate the hierarchical nature of our DocIDs. For instance, the top-level ID \<a_31\>(Figure [23](#fig:7){reference-type="ref" reference="fig:7"}) broadly covers connectivity devices (\"USB,\" \"Wi-Fi\"). Its sub-IDs refine this category into smart TVs with \"Dolby Vision\" (\<a_31\>\<b_229\>, Figure [24](#fig:8){reference-type="ref" reference="fig:8"}) and hardware adapters supporting \"SATA\" and \"HDMI\" (\<a_31\>\<b_454\>, Figure [25](#fig:9){reference-type="ref" reference="fig:9"}). Similarly, ID \<a_418\> (Figure [20](#fig:1){reference-type="ref" reference="fig:1"}) represents protective cases (\"iPhone,\" \"Case\"). This is further specialized into sub-IDs for AirPods cases ( \<a_418\>\<b_54\>, Figure [21](#fig:2){reference-type="ref" reference="fig:2"}) and iPhone cases (\<a_418\>\<b_509\>, Figure [22](#fig:3){reference-type="ref" reference="fig:3"}). These examples show that DocIDs effectively map the product hierarchy.

**DocIDs Comparison.** We compared DocIDs from CAT-ID$^2$ against those from TIGER in Table [\[case\]](#case){reference-type="ref" reference="case"}. The common prefixes for each model are highlighted in red (CAT-ID$^2$) and blue (TIGER). It can be observed that the DocIDs generated by CAT-ID$^2$ for documents within the same category have a longer common prefix. In contrast, TIGER performs poorly, often failing to assign even the same top-level ID to similar products. This indicates CAT-ID$^2$'s enhanced capability in capturing and representing category structure.

# Conclusion

In this paper, we proposed CAT-ID$^2$, a method that effectively utilizes Category-Tree information for hierarchical semantic ID construction while preserving global semantic context. CAT-ID$^2$ integrates three key loss functions: the Hierarchical Class Constraint Loss, which reflects the hierarchical structure by aligning representations within categories and separating those across categories; the Cluster Scale Constraint Loss, which prevents encoding collapse by balancing category sizes; and the Dispersion Loss, which ensures uniqueness and diversity of the IDs. By combining these components, CAT-ID$^2$ generates semantically meaningful IDs. Both online and offline experiments confirm the effectiveness of CAT-ID$^2$.

# Acknowledgments {#acknowledgments .unnumbered}

This work was supported by the National Key Research and Development Program of China under Grant No. 2024YFF0729003, the National Natural Science Foundation of China under Grant Nos. 62176014, 62206266, the Fundamental Research Funds for the Central Universities.

[^1]: <https://github.com/amazon-science/esci-data>
