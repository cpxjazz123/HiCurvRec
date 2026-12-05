[^1] [^2]

\<ccs2012\> \<concept\> \<concept_id\>10002951.10003317.10003347.10003350\</concept_id\> \<concept_desc\>Information systems Recommender systems\</concept_desc\> \<concept_significance\>500\</concept_significance\> \</concept\> \<concept\> \<concept_id\>10002951.10003317.10003331.10003271\</concept_id\> \<concept_desc\>Information systems Personalization\</concept_desc\> \<concept_significance\>500\</concept_significance\> \</concept\> \</ccs2012\>

# Introduction

Industrial recommender systems typically employ a retrieve-then-rank pipeline to serve online requests while adhering to strict response time requirements. In this pipeline, embedding-based retrieval plays a crucial role by efficiently retrieving highly relevant items from a large candidate pool for the subsequent fine-grained ranking stage. However, current embedding-based retrieval approaches are limited by either two-tower models [covington2016deep; @MNS; @CBNS; @EBR2] or graph networks [PinSage; @EGES; @LightSAGE; @UltraGCN], which rely on dot-product (or cosine) similarity for approximate nearest neighbor (ANN) search in a pre-computed vector store (e.g., Faiss [Faiss; @Faiss2]). While ANN search systems facilitate efficient top-k item retrieval, they constrain model capacity by using simple dot-product similarity and lead to disjoint optimization of embedding models and ANN indexes.

With the recent success of generative AI techniques, generative retrieval [GR; @tiger; @EAGER] has emerged as a new retrieval paradigm for recommendation, redefining item retrieval as a sequence generation problem. TIGER [tiger] exemplifies this approach with its two-stage model: semantic tokenization and autoregressive generation. As illustrated in Figure [1](#fig:overview){reference-type="ref" reference="fig:overview"}, in the tokenization stage, the model maps each item to a sequence of discrete semantic tokens (also known as semantic IDs or codes), aiming to capture and preserve item content semantics within these tokens. This ensures that semantically similar items are assigned similar tokens. In the generation stage, an encoder-decoder architecture is employed to encode historical item sequences and decode target item tokens autoregressively. During inference, by using beam search with token-to-item mapping, the model can directly generate top-k candidate item IDs. In this way, generative recommendation models like TIGER [tiger] and EAGER [EAGER] facilitate fine-grained token-level relevance matching between users and items while eliminating the need for non-differentiable, external ANN search systems.

<figure id="fig:overview" data-latex-placement="!t">
<embed src="Figure/fig1.pdf" />
<figcaption>A framework of generative recommendation including tokenization phase and generation phase.</figcaption>
</figure>

In this process, semantic tokenization plays a crucial role as a preliminary step for training generative recommendation models, reducing the vocabulary size from millions of item IDs to thousands of tokens, which enables more efficient decoding without the need for ANN indexes. To learn high-quality semantic tokens, existing work typically leverages textual descriptions of items with pretrained language models (e.g., Sentence-T5 [sentenceT5]) to derive their semantic embeddings. Subsequently, some techniques such as vector quantization [tiger; @betterSemantic; @VQSurvey] and hierarchical k-means clustering [tay2022transformer; @recforest; @EAGER] are applied to discretize semantic embeddings into semantic tokens (w.r.t. codes or clusters). Among them, RQ-VAE, first introduced in the TIGER framework [tiger], stands out as a leading approach for semantic tokenization. RQ-VAE employs a residual quantization-based autoencoder, optimized through reconstruction loss. However, its reliance on the autoencoder architecture, which compresses and discretizes semantic embeddings for each item independently, can result in a suboptimal distribution of the learned semantic token space when applied to generative recommendation models. For example, due to the long-tailed item distribution observed in practice, RQ-VAE often produces identical token sequences for similar items within the densest regions, making them difficult to differentiate. This thus motivates us to capture essential neighborhood relationships among items that are vital for recommendation models.

To achieve this goal, this paper introduces CoST, a [Co]{.underline}ntrastive quantization-based [S]{.underline}emantic [T]{.underline}okenization method, which not only captures the semantic information of items but also integrates their neighborhood relationships. Building on the RQ-VAE structure, CoST encodes semantic item embeddings and then uses an iterative residual quantization process in the latent space to assign these embeddings to the closest codes (i.e., tokens) from a learnable codebook (i.e., vocabulary). A decoder further reconstructs the item embeddings from their corresponding semantic codes and codebook embeddings. However, unlike the reconstruction-based RQ-VAE, which aims to precisely reconstruct item embedding vectors using MSE loss, CoST adopts a contrastive learning framework to capture neighborhood relationships among items during quantization. Specifically, we enforce that reconstructed vectors are closer to their corresponding input vectors than to other vectors within a batch. This method thus preserves the neighborhood information between the input embedding and its reconstructed counterpart while enhancing dissimilarity from other items, facilitating clearer differentiation between each item and its neighbors. Our approach relaxes the requirement for exact reconstruction and instead prioritizes pairwise similarities between items. By leveraging contrastive loss, which maximizes the top-one probability within a batch, we more effectively capture the underlying distribution of item similarities. This provides a key advantage for recommendation tasks compared to RQ-VAE.

To evaluate the effectiveness of our approach, we use TIGER [tiger] as the baseline generative recommendation model and assess CoST as a replacement for RQ-VAE during the semantic tokenization phase. Our experiments on multiple benchmark datasets highlight the significant impact of semantic tokenization on generative recommendation performance. Notably, on the MIND dataset [MIND], CoST achieves substantial improvements, with up to a 43% increase in Recall@5 and a 44% increase in NDCG@5 compared to the reconstruction-based RQ-VAE. These results underscore the pivotal role of semantic tokenization in generative recommendation and pave the way for future research in this direction.

# Related Work

**Generative AI for Recommendation.** With the recent success of generative AI, generative recommendation has emerged as a trending research topic. On one hand, researchers are exploring the application of sequence generation models for recommendation tasks. Among them, generative retrieval (GR) [GR] stands out as a promising technique for retrieving relevant documents from a database by reframing the retrieval process as a sequence generation problem. Unlike traditional embedding-based retrieval methods, which rely on two-tower models for embedding computation and external ANN search systems for top-k lookups, GR generates document tokens sequentially, including document titles, document IDs, or assigned semantic IDs [tay2022transformer]. Notably, GENRE [genre] pioneered the use of a transformer architecture for entity retrieval, generating entity names token-by-token based on a given query. DSI [tay2022transformer] and NCI introduced the concept of assigning structured semantic IDs to documents and training encoder-decoder models for generative document retrieval. Upon receiving a query, these models generate semantic IDs autoregressively to retrieve documents. Following this paradigm, TIGER [tiger] and EAGER [EAGER] were developed as generative item retrieval models for recommender systems. Additionally, there have been efforts to apply non-autoregressive generative models for tasks such as item list continuation [FANS] and item list re-ranking [NAGM]. On the other hand, some research explores leveraging the generation and reasoning capabilities of large language models (LLMs) for recommendation tasks. Examples include generating item embeddings [KAR; @NoteLLM], item descriptions [ItemLanguage], conversational responses [LLMCRS], explanations [LubosTFEL24], or summaries [GNR] to support recommendations.

**Semantic Indexing and Tokenization.** With the rising popularity of generative recommendation, how to index items in these models has become a key challenge. [p5index] conducts in-depth research on item indexing methods for LLM-based recommendation models, such as P5 [p5]. While simple indexing methods, such as random indexing and title indexing, are straightforward, they are not easily scalable to industrial-sized recommendation scenarios. To address this, research has focused on semantic indexing [tay2022transformer; @betterSemantic], which aims to index items based on coherent content information. Two primary techniques are used, including vector quantization [tiger; @betterSemantic; @VQSurvey] and hierarchical k-means clustering [tay2022transformer; @recforest; @EAGER]. Given their discrete nature and similarities to visual tokenization [VQVAE; @VisualTokenizer], this process is also referred to as semantic tokenization [LiuH0ZK024]. Specifically, TIGER [tiger] and LC-Rec [LC-Rec] apply residual quantization (RQ-VAE) to textual embeddings derived from item titles and descriptions for tokenization. Recforest [recforest] and EAGER [EAGER] utilize hierarchical k-means clustering on item textual embeddings to obtain cluster indexes as tokens. Furthermore, recent studies such as EAGER [EAGER], TokenRec [TokenRec], and LETTER [LETTER] explore integrating both semantic and collaborative information into the tokenization process. However, this work focuses on how to leverage contrastive quantization [ContrastiveQuant1; @ContrastiveQuant2] to enhance semantic tokenization.

# Approach

Figure [1](#fig:overview){reference-type="ref" reference="fig:overview"} illustrates the generative recommendation framework, which comprises two phases: semantic tokenization and autoregressive generation. In this section, we first introduce our proposed CoST approach for semantic tokenization, followed by a description of its integration with the generation task.

<figure id="fig:RQVAE" data-latex-placement="t">
<embed src="Figure/fig2.pdf" />
<figcaption>The vector quantization workflow trained via reconstructive quantization and contrastive quantization.</figcaption>
</figure>

## Contrastive Quantization-based Semantic Tokenization

As shown in Figure [1](#fig:overview){reference-type="ref" reference="fig:overview"}, we initially employ pretrained text encoders, such as Sentence-T5 [sentenceT5] and E5 [E5], to derive item embeddings from their textual content. For items with multiple textual fields, such as category, title, and description, we concatenate these fields using a prompt template, for example: \"Item category: \<category\>. Title: \<title\>. Description: \<description\>.\" Once the item embeddings are obtained, we utilize a residual-quantized variational autoencoder (RQ-VAE) [RQVAE_CV] structure to learn discrete tokens of items, a process illustrated in Figure [2](#fig:RQVAE){reference-type="ref" reference="fig:RQVAE"}.

Specifically, to tokenize an input vector $\mathbf{x}$, we employ an encoder $\mathrm{E}$ (e.g., MLP) to project $\mathbf{x}$ onto a low-dimensional latent representation $\mathbf{z} = \mathrm{E}(\mathbf{x})$. Residual quantization is an iterative process that quantizes the residual vector at each step, thereby generating a tuple of tokens. Initially, the residual is defined as $\mathbf{r}_0 = \mathbf{z}$. We then establish a set of codebooks $\mathbf{C}_i = \{\mathbf{e}^k_i | k=1,\ldots, K\}, \forall i \in [1, M]$, where $M$ represents the number of codebooks and $K$ denotes the size of each codebook. To approximate $\mathbf{r}_0$, we perform a nearest neighbor search using the first codebook $\mathbf{C}_1$, selecting the closest code vector with its index $c_1 = \arg \min_k \|\mathbf{r}_0 - \mathbf{e}^k_1\|_2$. Next, we compute the residual at the second level, $\mathbf{r}_1 = \mathbf{r}_0 - \mathbf{e}_1^{c_1}$, which captures the information not represented by the first code vector. This residual is then approximated using the second codebook $\mathbf{C}_2$. By iteratively repeating this procedure $M$ times, we generate a tuple of $M$ codes $(c_1,\dots,c_M)$, which are denoted as semantic tokens.

### Reconstructive Quantization

As illustrated in the lower left of Figure [2](#fig:RQVAE){reference-type="ref" reference="fig:RQVAE"}, existing work typically trains the quantizer by minimizing the reconstruction loss between the reconstructed vector and the input vector. Specifically, given the semantic tokens after quantization, we construct an approximated vector $\widehat{\mathbf{z}}$ by summing over $M$ code vectors: $\widehat{\mathbf{z}} = \sum_{i=1}^{M} \mathbf{e}_i^{c_i}$. This approximated vector $\widehat{\mathbf{z}}$ is then fed into a decoder (e.g., an MLP) to produce $\widehat{x}$, which serves as a reconstruction of the input $\mathbf{x}$. Similar to the popular VQ-VAE technique [VQVAE], the training loss function for reconstructive quantization is defined as: 
$$
\mathcal{L}_\text{re} = \mathcal{L}_\text{mse} + \mathcal{L}_\text{rq}
$$
 which consists of two main terms: $\mathcal{L}_\text{mse}$, which represents the MSE reconstruction loss and $\mathcal{L}_\text{rq}$, which denotes the quantization loss for codebook learning. 
$$
\begin{aligned}
 \mathcal{L}_\text{mse} &=& \|\mathbf{x}- \widehat{\mathbf{x}}\|_2^2  \\
 \mathcal{L}_\text{rq} &=& \sum\nolimits_{i=1}^M{\|\mathrm{sg}(\mathbf{r}_{i-1})- \mathbf{e}_i^{c_i}\|_2^2} + \beta\|\mathbf{r}_{i-1}- \mathrm{sg}(\mathbf{e}_i^{c_i})\|_2^2
\end{aligned}
$$
 where $\mathrm{sg}$ denotes the stop-gradient operation [stopgradient]. The loss term $\mathcal{L}_\text{rq}$ acts as a straight-through estimator for quantization, enabling end-to-end training of the encoder, decoder, and codebooks.

To prevent the codebook collapse issue [CodeCollapse], which refers to the under-utilization of codebook vectors, we employ an initialization approach based on k-means clustering [RQVAE_sound]. During the initial training batch, the k-means algorithm is applied, and the resulting centroids are used to initialize the codebook vectors.

### Contrastive Quantization

Reconstructive quantization aims for the precise reconstruction of each item embedding independently, which can lead to a suboptimal distribution of the learned semantic token space when applied to generative recommendation models. Unlike visual tokens, which require pixel-level decoding for image generation [VQVAE], generative retrieval tasks focus more on differentiating among items. Consequently, we introduce a contrastive quantization-based semantic tokenization method, CoST, to capture both semantic information of items and their neighborhood relationships.

Specifically, as shown in the lower right of Figure [2](#fig:RQVAE){reference-type="ref" reference="fig:RQVAE"}, we enforce the positive pair between the input vector $\mathbf{x}_0$ and the reconstructed vector $\widehat{\mathbf{x}_0}$ to be closer than other vectors $\{\widehat{\mathbf{x}_i} | i=1, \ldots, K\}$ within a batch. This is achieved using the following contrastive loss: 
$$
\mathcal{L}_{\text{cl}} = - \log \frac{\exp{\big(\langle \mathbf{x}_0, \widehat{\mathbf{x}_0}\rangle /\tau}\big)}{\sum_{i=0}^K \exp{\big(\langle \mathbf{x}_0, \widehat{\mathbf{x}_i}
 \rangle /\tau}\big)}~~,
$$
 where $\langle \cdot,\cdot\rangle$ denotes the cosine similarity between two vectors, and $\tau$ represents the temperature parameter that regulates the level of concentration. The $\mathcal{L}_{\text{cl}}$ loss relaxes the requirement for exact reconstruction and instead prioritizes pairwise similarities between items, thereby preserving the neighborhood information between the input embedding and its reconstructed counterpart while enhancing the dissimilarity from other items. This facilitates clearer differentiation between each item and the others. Finally, the loss function for contrastive quantization is defined as: 
$$
\mathcal{L}_\text{co} = \alpha \mathcal{L}_\text{cl} + \mathcal{L}_\text{rq}~~,
$$
 where $\alpha$ is a hyperparameter used to balance the two terms.

## Autoregressive Generation

Following the TIGER model [tiger], we employ an encoder-decoder transformer architecture for generative recommendation. Specifically, we tokenize each item into a tuple of tokens, resulting in a behavior sequence $\mathbf{s}=(\mathbf{c}_{1,1},\dots,\mathbf{c}_{1,M},\mathbf{c}_{2,1},\dots, \mathbf{c}_{2,M},\dots,\mathbf{c}_{N,1},\dots,\mathbf{c}_{N,M})$, where $N$ represents the sequence length of items. The model is then trained as a seq2seq learning task for autoregressive token generation. Given the token sequence of the first $i-1$ items, the model predicts the tokens $(\mathbf{c}_{i,1},\dots,\mathbf{x}_{i,M})$ for the $i$-th item $t_i$ autoregressively, rather than generating an item ID directly. After training, we use beam search to generate tokens and then lookup the token-item table to obtain the corresponding items for recommendation.

# Experiments

## Experimental Settings

We conducted experiments on two real-world datasets: MIND [MIND], and Amazon Office. The statistics of the preprocessed datasets are summarized in Table [\[dataset\]](#dataset){reference-type="ref" reference="dataset"}, including the range (Seq_Len), average, and median of behavior sequence lengths. For MIND, we followed the preprocessing steps in [recforest], retaining interactions with at least 15 users and capping sequence lengths at 70. For Amazon-Office, we filtered out users with fewer than 5 interactions. To investigate the impact of item quantity, we split the Office dataset into Office (S) and Office (L), containing 14,000 and 37,000 items, respectively. We extracted categories, sub-categories, and titles from the MIND dataset, while utilizing type, brand, title, and category from the Amazon dataset as textual fields. We used Sentence-T5 [sentenceT5] to obtain 768-dimensional semantic embeddings for each item.

The RQ-VAE model consists of three core components: an MLP encoder, a residual quantizer, and an MLP decoder. The encoder includes three hidden layers with dimensions \[512, 256, 128\], utilizing ReLU activations, and outputs a 96-dimensional latent representation. Each item is assigned a unique 3-tuple semantic token, with shared codebooks across the three levels, and the codebook size is set to 64. The hyperparameters are set as $\alpha=0.1$, $\beta=0.25$ and $\tau=0.1$. We utilize the Adam optimizer with a learning rate of 0.0001 and a batch size of 256 for codebook learning. For seq2seq transformer model training, we adopt the same structure as TIGER [tiger], setting the batch size to 512 and the learning rate to 0.001.

We employ the widely-used metrics, Recall@$k$ and NDCG@$k$, to evaluate the effectiveness of our proposed method. Following the standard leave-one-out evaluation protocol, we reserve the last item for testing, the penultimate item for validation, and use the remaining items for training.

+-------------------------------------+---------+---------------+---------------+---------------+---------------+
| Methods                             | Metrics | \@5           | \@10          | \@20          | \@40          |
+:===================================:+:=======:+:=============:+:=============:+:=============:+:=============:+
| Random                              | NDCG    | 0.0201        | 0.0265        | 0.0327        | 0.0390        |
|                                     +---------+---------------+---------------+---------------+---------------+
|                                     | Recall  | 0.0319        | 0.0519        | 0.0766        | 0.1075        |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+
| $\mathcal{L}_{re}$                  | NDCG    | 0.0363        | 0.0474        | 0.0594        | 0.0727        |
|                                     +---------+---------------+---------------+---------------+---------------+
|                                     | Recall  | 0.0560        | 0.0905        | 0.1384        | 0.2031        |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+
| $\mathcal{L}_{co}$                  | NDCG    | **0.0522**    | **0.0663**    | **0.0817**    | **0.0975**    |
|                                     +---------+---------------+---------------+---------------+---------------+
|                                     | Recall  | **0.0803**    | **0.1241**    | **0.1855**    | **0.2625**    |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+
| $\mathcal{L}_{re}+\mathcal{L}_{co}$ | NDCG    | 0.0444        | 0.0574        | 0.0710        | 0.0865        |
|                                     +---------+---------------+---------------+---------------+---------------+
|                                     | Recall  | 0.0677        | 0.1081        | 0.1621        | 0.2376        |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+
| Impr.                               | NDCG    | **43.76$\%$** | **39.90$\%$** | **37.52$\%$** | **34.10$\%$** |
|                                     +---------+---------------+---------------+---------------+---------------+
|                                     | Recall  | **43.34$\%$** | **37.21$\%$** | **34.05$\%$** | **29.24$\%$** |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+

: Experimental results on the MIND dataset. {#tab:MIND}

+-------------------------------------+---------+-------------------------------+-------------------------------+
| Methods                             | Metrics | Office (S)                    | Office (L)                    |
+:===================================:+:=======:+:=============:+:=============:+:=============:+:=============:+
| 3-4 (lr)5-6                         |         | \@10          | \@20          | \@10          | \@20          |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+
| $\mathcal{L}_{re}$                  | NDCG    | 0.0024        | 0.0032        | 0.0041        | 0.0053        |
|                                     +---------+---------------+---------------+---------------+---------------+
|                                     | Recall  | 0.0037        | 0.0068        | 0.0075        | 0.0123        |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+
| $\mathcal{L}_{co}$                  | NDCG    | 0.0034        | **0.0043**    | **0.0047**    | **0.0059**    |
|                                     +---------+---------------+---------------+---------------+---------------+
|                                     | Recall  | 0.0060        | 0.0094        | **0.0079**    | **0.0125**    |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+
| $\mathcal{L}_{re}+\mathcal{L}_{co}$ | NDCG    | **0.0035**    | 0.0042        | 0.0042        | 0.0052        |
|                                     +---------+---------------+---------------+---------------+---------------+
|                                     | Recall  | **0.0066**    | **0.0096**    | **0.0079**    | 0.0119        |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+
| Impr.                               | NDCG    | **43.80$\%$** | **31.06$\%$** | **15.11$\%$** | **10.53$\%$** |
|                                     +---------+---------------+---------------+---------------+---------------+
|                                     | Recall  | **80.95$\%$** | **41.03$\%$** | **5.38$\%$**  | **1.46$\%$**  |
+-------------------------------------+---------+---------------+---------------+---------------+---------------+

: Experimental results on the Office dataset. {#tab:office}

## Performance Comparison and Analysis

To validate our CoST method for semantic tokenization, we conducted experiments across various settings, including using random hashing and $\mathcal{L}_\text{re}$ as baselines, employing only $\mathcal{L}_\text{co}$, and combining $\mathcal{L}_\text{re}$ with $\mathcal{L}_\text{co}$. Table [1](#tab:MIND){reference-type="ref" reference="tab:MIND"} demonstrates that, on the MIND dataset, our CoST tokenization method outperforms these settings, showing significant improvements in both NDCG@k and Recall@k by approximately 38% and 36%, respectively. Table [2](#tab:office){reference-type="ref" reference="tab:office"} presents the results for the Office (S) and Office (L) datasets. For shorter sequences and fewer samples, the combination of $\mathcal{L}_\text{co}+\mathcal{L}_\text{re}$ slightly outperforms $\mathcal{L}_\text{co}$ alone, whereas for longer sequences and more samples, $\mathcal{L}_\text{co}$ excels. This underscores the effectiveness of our CoST approach in the context of generative recommendation.

To analyze how the temperature $\tau$ affects the training of CoST, we conducted experiments on the MIND dataset with $\tau$ set to $\{0.1, 0.5, 1.0\}$. CoST was trained for 20 and 100 epochs, respectively, yielding the best Recall@40 when $\tau=1.0$ and $\tau=0.1$, as shown in Figure [\[fig:Temperature\]](#fig:Temperature){reference-type="ref" reference="fig:Temperature"}. This indicates that the performance of CoST varies with $\tau$ within a specific range. Additionally, fixing $\tau=0.1$, we trained the model for 20, 50, and 100 epochs. As illustrated in Figure [\[fig:Temperature\]](#fig:Temperature){reference-type="ref" reference="fig:Temperature"}, with an increase in the number of training epochs, the loss steadily decreases, and the NDCG and Recall metrics consistently improve, demonstrating the effectiveness of CoST in training generative recommendation models.

The effectiveness of semantic tokenization can be influenced by key hyperparameters, such as the codebook size ($K$), the number of codebooks ($M$), and the embedding dimension ($d$) of code vectors. As illustrated in Figure [\[fig:codebook\]](#fig:codebook){reference-type="ref" reference="fig:codebook"}, as the codebook size and the number of codebooks increases, NDCG shows a consistent upward trend. This suggests that a larger token space allows for more effective representation of each item, leading to more precise tokenization. Additionally, as the embedding dimension increases from 32 to 96, the model's capability to represent items improves, leading to enhancements across various metrics. However, increasing the dimension to 256 results in a slight performance degradation due to overfitting.

# conclusion

In this work, we delve deeper into semantic tokenization as a crucial preliminary step for generative recommendation tasks. To overcome the limitations of reconstruction quantization-based RQ-VAE, we introduce contrastive quantization into the tokenization process, resulting in the CoST method. By leveraging contrastive loss, which maximizes the top-one probability within a batch, CoST more effectively captures the underlying distribution of item similarities, providing a key advantage for recommendation tasks. Our experimental results demonstrate the effectiveness of CoST in enhancing generative recommendation performance. While CoST currently focuses on top-one neighborhood alignment, future work could extend this to consider top-k nearest neighbors. Looking ahead, we anticipate that further advancements in semantic tokenization, potentially incorporating multimodal information or user behavior data, will continue to improve the efficacy of generative recommender systems.

We gratefully acknowledge the partial support of MindSpore (<https://www.mindspore.cn>) for this work, which is a new deep learning computing framework.

[^1]: $^*$ Equal contribution. The work was done during Mengqun's internship at Huawei.

[^2]:  Corresponding author.
