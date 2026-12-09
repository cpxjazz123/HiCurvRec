
\<ccs2012\> \<concept\> \<concept_id\>10002951.10003317.10003347.10003350\</concept_id\> \<concept_desc\>Information systems Recommender systems\</concept_desc\> \<concept_significance\>500\</concept_significance\> \</concept\> \</ccs2012\>

# Introduction

Sequential recommendation has been widely used in online applications, such as e-commerce websites, advertising networks, streaming services, and social media, to deliver personalized, timely recommendations tailored to users' interests. However, traditional sequential recommendation models often rely on unique item identifiers (IDs) to represent items [IDvsModality; @MMRecSurvey], which presents several key limitations. First, ID-based item representation can suffer from overfitting due to the typically sparse and imbalanced nature of the training data. Second, it fails to adequately leverage item content information, which is crucial for improving recommendations for long-tailed and cold-start items.

<figure id="fig:comparison" data-latex-placement="t">
<img src="Assets/Figures/Comparison" />
<figcaption>Illustrations of the generative recommendation paradigm, previous RQ-VAE based semantic tokenization approach, and our proposed <span class="smallcaps">LAMIA</span> framework.</figcaption>
</figure>

To address these limitations, semantic tokenization has recently emerged as a promising solution and quickly gained attention within the community [semanticids; @tiger; @uist; @CoST]. Instead of representing each item with a unique ID embedding, semantic tokenization encodes each item's semantic representation into a compact sequence of *discrete tokens*, namely *semantic identifier or semantic tokens*. These tokens can be shared across items, allowing the similarity between two items to be roughly estimated by the Hamming distance between their token sequences. The semantic identifiers can be obtained without the need for training on downstream recommendation tasks. As shown in Figure [1](#fig:comparison){reference-type="ref" reference="fig:comparison"}(a), once these semantic identifiers are generated, they can be utilized for generative recommendation [tiger]. Consequently, semantic tokenization effectively addresses the aforementioned challenges and has demonstrated significant potential [tiger; @semanticids].

<figure id="fig:case" data-latex-placement="t">
<embed src="Assets/Figures/Case.pdf" />
<figcaption>A case study on a news recommendation dataset, i.e., MIND. Under RQ-VAE, () is classified alongside () in the science (food) category, failing to capture the shared environmental theme of and . In contrast, <span class="smallcaps">LAMIA</span> captures news semantics from multiple aspects, correctly grouping and in the second aspect.</figcaption>
</figure>

Most existing methods [tiger; @letter] utilize RQ-VAE [rq-vae], a residual vector quantizer, for semantic tokenization. This approach uses a differentiable hierarchical clustering mechanism to convert item representations into discrete semantic identifiers. As illustrated in Figure [1](#fig:comparison){reference-type="ref" reference="fig:comparison"}(b), the initial layer captures broad, coarse-grained semantic information, while subsequent layers refine this by quantizing residual vectors to capture fine-grained details.

However, RQ-VAE presents several critical limitations. Primarily, it focuses on capturing only the dominant semantic aspect of an item, determined by the clustering in the first layer. The subsequent layers merely enhance the details of this primary aspect. While this approach can be effective for certain datasets, it falls short in representing the complex, multifaceted nature of items, such as those involving diverse functionalities or varied topics. Figure [2](#fig:case){reference-type="ref" reference="fig:case"} illustrates an example. , centered on science and environment, is classified to the science category

, whereas , concerning food and environment, is assigned to the food category

. Clearly, this approach fails to reveal that both articles also belong to the environment category, resulting in significant information loss during the tokenization process. Secondly, the training of RQ-VAE is quite sensitive and prone to code collapse issues [CodeCollapse3; @CodeCollapse2; @CodeCollapse]. Additionally, existing methods often use embeddings from pretrained encoders (e.g., LLMs) directly for quantization. This approach fails to capture domain-specific knowledge and data distribution, resulting in the generation of ineffective semantic identifiers by RQ-VAE.

In this work, we introduce a novel framework for semantic tokenization via learning multi-aspect item palette (LAMIA). This framework, as illustrated in Figure [1](#fig:comparison){reference-type="ref" reference="fig:comparison"}(c), is orthogonal to RQ-VAE and is specifically designed to address the limitations of methods based on RQ-VAE. Instead of quantizing multi-level residual vectors, we propose learning an "item palette," a collection of vectors for a single item designed to capture its multi-aspect information. This structure is trained using a text-based reconstruction task, which minimizes information loss---unlike RQ-VAE, which relies on an embedding-based reconstruction task. Additionally, a contrastive learning task is employed to ensure the learning of independent, multi-aspect information for each item. The learned multi-aspect item representations are then quantized to generate multiple semantic codes using simple clustering algorithms, effectively bypassing the training challenges associated with RQ-VAE. As illustrated in Figure [2](#fig:case){reference-type="ref" reference="fig:case"}, the news pairs (, ) and (, ), categorized respectively under science and food themes, share an identical third-aspect code. Additionally, the environmental theme shared by and is represented in the second aspect, aligning them both within category

.

In summary, our LAMIA framework offers these advantages:

**Parallel semantic identifier:** We present a novel approach for learning a multi-aspect palette -- a set of mutually exclusive, equally weighted, and semantically parallel embeddings that collectively capture distinct facets of item content.

**Text-based reconstruction approach:** Standard RQ-VAE methods rely on embedding-based reconstruction, which depends on high-quality embeddings from pretrained LLMs and may suffer from information loss due to data distribution shifts. In contrast, our domain-adaptive strategy uses text-level reconstruction with domain-specific tuning, thereby reducing information loss.

**Improved accuracy in generative recommendation:** Extensive experiments on three real-world datasets -- MIND for news recommendation, CDs for music recommendation, and H&M for fashion recommendation -- demonstrate that LAMIA achieves superior performance compared with RQ-VAE based methods across multiple recommendation scenarios, highlighting its effectiveness.

# Related Work

## LLMs for Recommendation

Generally, the emerging techniques of LLMs for enhancing recommender systems can be grouped into three paradigms, namely pre-training, prompting, and fine-tuning [zhao2024recommender].

#### **Pre-training.**

 [prec; @wu2020ptum; @cui2022m6; @p5; @greenrec] Research in this paradigm typically involves tasks designed to model diverse user behaviors and aims to develop a fundamental recommendation model. For instance, PTUM [wu2020ptum] employs two pre-training tasks: masked behavior prediction and next K behavior prediction. Similarly, Cui et al. [cui2022m6] introduce M6, which utilizes an auto-regressive generation task and a text-infilling objective. Additionally, Geng et al. [p5] propose P5, a model that integrates multiple recommendation tasks within a unified framework to pre-train a foundational recommendation model.

+---------------------------------------------+---------------------------------------------------------------------+--------------------------------+--------------------------------------------------------------------------+
| **Method**                                  | **Embedder**                                                        | **Quantizer**                  | **Recommender**                                                          |
+:===========================================:+:=================================:+:===============================:+:==============================:+:==================================:+:===================================:+
|                                             | **Semantic**                      | **Collaborative**               | **Model**                      | **Model**                          | **Alignment Task**                  |
+---------------------------------------------+-----------------------------------+---------------------------------+--------------------------------+------------------------------------+-------------------------------------+
| TIGER [tiger]                              | SentenceBERT                      | N/A                             | RQ-VAE                         | Transformer                        | $\times$                            |
+---------------------------------------------+-----------------------------------+---------------------------------+--------------------------------+------------------------------------+-------------------------------------+
| LC-Rec [lc-rec]                            | Llama1-7B                         | N/A                             | RQ-VAE                         | Llama1-7B                          | $\checkmark$                        |
+---------------------------------------------+-----------------------------------+---------------------------------+--------------------------------+------------------------------------+-------------------------------------+
| CoST [CoST]                                | SentenceT5                        | N/A                             | RQ-VAE                         | Transformer                        | $\times$                            |
+---------------------------------------------+-----------------------------------+---------------------------------+--------------------------------+------------------------------------+-------------------------------------+
| [EAGER]{style="color: gray"} [eager]       | [SentenceT5]{style="color: gray"} | [DIN]{style="color: gray"}      | [K-Means]{style="color: gray"} | [Transformer]{style="color: gray"} | [$\times$]{style="color: gray"}     |
+---------------------------------------------+-----------------------------------+---------------------------------+--------------------------------+------------------------------------+-------------------------------------+
| [LETTER [letter]]{style="color: gray"}     | [Llama1-7B]{style="color: gray"}  | [SASRec]{style="color: gray"}   | [RQ-VAE]{style="color: gray"}  | [Transformer]{style="color: gray"} | [$\times$]{style="color: gray"}     |
+---------------------------------------------+-----------------------------------+---------------------------------+--------------------------------+------------------------------------+-------------------------------------+
| [TokenRec [tokenrec]]{style="color: gray"} | [N/A]{style="color: gray"}        | [LightGCN]{style="color: gray"} | [MQ-VAE]{style="color: gray"}  | [Llama1-7B]{style="color: gray"}   | [$\checkmark$]{style="color: gray"} |
+---------------------------------------------+-----------------------------------+---------------------------------+--------------------------------+------------------------------------+-------------------------------------+
| LAMIA                         | OPT-350M                          | N/A                             | K-Means                        | OPT-350M                           | $\checkmark$                        |
+---------------------------------------------+-----------------------------------+---------------------------------+--------------------------------+------------------------------------+-------------------------------------+

#### **Prompting.**

 [xi2023towards; @wang2023zero; @once] Instead of pre-training an LLM, some studies aim to directly integrate LLMs into the recommendation pipeline without parameter updates, typically through feature augmentation. For instance, Xi et al. [xi2023towards] propose utilizing LLMs to infer user preferences and factual knowledge about items. Similarly, Wang et al. [wang2023zero] employ LLMs to model user preferences.

#### **Fine-tuning.**

This line of research seeks to leverage the capabilities of existing powerful LLMs with fine-tuning. Fine-tuning is a critical step in aligning LLMs with various downstream recommendation tasks. Related studies either adopt full-model fine-tuning [friedman2023leveraging; @shen2023towards] or employ parameter-efficient fine-tuning techniques [bao2023tallrec; @wu2024exploring], such as LoRA [lora], to reduce computational resource requirements.

## Generative Recommendation

Generative recommenders bypass filtering or ranking by directly generating recommendations from user interactions or sequential patterns [li2023large]. Traditional models such as SASRec [sasrec] and BERT4Rec [bert4rec], along with language model--based recommenders like P5 [p5] and VIP5 [vip5], represent items with unique identifiers and predict the next item by selecting the most probable candidate.

To incorporate item content knowledge, TIGER [tiger] introduced semantic identifiers that can be shared across items, replacing unique identifiers. This concept has been refined by subsequent semantic tokenization approaches [lc-rec; @jin2023language; @uist] (see Table [\[tab:comparison\]](#tab:comparison){reference-type="ref" reference="tab:comparison"}). Notably, methods in gray (EAGER [eager], LETTER [letter], and TokenRec [tokenrec]) also integrate collaborative features from simple recommenders into identifiers, though they rely on rich interactions and tend to be unstable in practice.

The resulting semantic identifiers are used in generative recommenders, shifting the training objective from next-item to next-code prediction. This shift constrains the search space for each position, thereby enhancing inference performance.

However, existing methods either depend on differentiable vector quantization -- which is challenging to train -- or on hierarchical clustering schemes (e.g., EAGER's hierarchical K-Means), which are ill-suited for real-world scenarios where items exhibit multi-aspect information. Given these limitations, this paper reevaluates and refines the standard semantic tokenization framework.

<figure id="fig:tokenizer" data-latex-placement="ht">
<embed src="Assets/Figures/Tokenizer.pdf" />
<figcaption>Detailed architecture of <span class="smallcaps">LAMIA</span>. For each item, an item palette is learned with a text-based generative (reconstruction or prediction) task and a contrastive learning task. </figcaption>
</figure>

# Preliminaries

Traditional recommender systems use unique item identifiers mapped to learnable vectors (embeddings) to represent items during training, leading to the challenges mentioned earlier. Recent studies [tiger; @lc-rec; @uist] have shown that semantic tokenization is becoming an increasingly popular approach for embedding item content into identifiers. In this section, we focus on two key aspects: i) generating semantic identifiers using standard approaches, and ii) utilizing these semantic identifiers in downstream recommendation models.

## Semantic Tokenization

Semantic tokenization approaches aims to generate the semantic identifier, a combination of discrete tokens, that can represent items, and can be shared and linked across different items, based on item content or collaborative insights. As illustrated in Table [1](#fig:comparison){reference-type="ref" reference="fig:comparison"}, the standard semantic tokenization pipeline [tiger; @lc-rec] consists of an embedder, a quantizer, and a recommender.

The embedder, typically a pretrained language model such as SentenceBERT [sentencebert] or LLaMA [llama], is often used because textual features are the primary modality in most recommendation scenarios. Leveraging the rich knowledge from pretrained corpora, these embedders extract a robust item embedding $\mathbf{e} \in \mathrm{R}^{d}$ based on the corresponding text content with variable length.

Next, a residual quantizer [rq-vae] is used to discretize each item embedding $\mathbf{e}$ into structure-aware discrete tokens, using multi-layer ($L$) codebooks, with each codebook containing $K$ code vectors. Each item is (expected to be) mapped to a combination of codes with a length of $L$, where each position is selected from the corresponding codebook. Theoretically, the representation space for $L$-layer codebooks is $K^L$, which means that even a much smaller $K$ and $L$ can effectively represent a total of $N$ items, even when $N \gg K$. Consequently, the substantial memory required for item embeddings in traditional recommenders, i.e., $N \times D$ where $D$ is the embedding dimension, can be compressed into a significantly smaller, logarithmic space, i.e., $K \times L \times D$.

## Downstream Recommenders

Once the semantic codes are obtained, they can be integrated into various recommendation models. In sequential recommendation [tiger; @eager], the user sequence is replaced by a flattened sequence of semantic codes, shifting the task from next-item prediction to next-code prediction. Alternatively, these codes can enhance the recommendation ability of large language models by integrating collaborative knowledge [lc-rec; @tokenrec].

# Proposed Approach: LAMIA

The standard semantic tokenization framework frequently utilizes RQ-VAE technology to discretize item embeddings from a singular perspective. Key challenges include training deficiencies such as codebook collapse in differentiable vector quantization and a reliance on item embeddings from pretrained language models that are misaligned with the pertinent recommendation contexts. These limitations necessitate a critical reevaluation of the framework. In this section, we introduce a novel LAMIA framework designed to overcome these challenges.

<figure id="fig:attention" data-latex-placement="t">
<embed src="Assets/Figures/Attention.pdf" />
<figcaption>Hierarchical attention masking scheme. The value at the intersection of the <span class="math inline">\(i\)</span>-th row and <span class="math inline">\(j\)</span>-th column indicates the participation mode of the <span class="math inline">\(j\)</span>-th column block in the attention computation for the <span class="math inline">\(i\)</span>-th row block. Values where <span class="math inline">\(i = j\)</span> represent the inner-block masking, while those with <span class="math inline">\(i &lt; j\)</span> are defined as inter-block masking.</figcaption>
</figure>

**Initially**, we developed a multi-aspect item palette to store and interpret item content knowledge. This matrix, consisting of several embeddings, compresses variable-length item content through domain-specific text-level reconstruction tasks, allowing the language model to adapt to the pertinent recommendation scenario. Unlike RQ-VAE, which discretizes only a single embedding, our approach enriches the training process with a broader array of reconstructable item content information, thereby minimizing information loss. **Moreover**, the inherently multiple embeddings of our item palette leverage a training-free clustering algorithm to determine semantic identifiers for each embedding, circumventing the technical challenges posed by differentiable vector quantization. **Lastly**, our item palette embeddings are independent, mutually exclusive, semantically parallel and equitable, free from hierarchical constraints. This enhanced representational freedom surpasses RQ-VAE and enables the articulation of multi-perspective features of items.

## Architecture of LAMIA

To enable the compression of variable-length text content into fixed-length item palettes, we introduce the LAMIA, compatible with any decoder-only large language model. This model harnesses a block-wise input scheme, hierarchical attention masking, self-supervised generative tasks, and auxiliary contrastive tasks, inspired by the gisting framework [gist] which condenses prompts into concise tokens to optimize inference in natural language processing.

**Block-wise input scheme.** The input sequence is structured into four blocks: content, learnable palette (LaP), learned palette (LdP), and task. For an item $\mathbf{x}$, such as a news article with $m$ attributes ${\mathbf{a}_1, \mathbf{a}_2, \cdots, \mathbf{a}_m}$, we select the first $r \leq m$ attributes for the content block, formulated as: 
$$
\texttt{<content>} = [\mathbf{a}_1; \mathbf{a}_2; \cdots, \mathbf{a}_r],
$$
 where $[;]$ signifies concatenation. For instance, a typical article with three ($m=3$) attributes (title, abstract, category) may utilize title and abstract ($r=2$) for the content block. One possible content block can be "[`title:`]{style="color: 555555"} [`Yellowstone tourist injured ...`]{style="color: 555555"} [`abstract:`]{style="color: 555555"} [`A tourist suffered severe burns ...`]{style="color: 555555"}".

The learnable palette block (LaP) consists of $L$ predefined tokens: 
$$
\texttt{<LaP>} = [\texttt{\textcolor[HTML]{914444}{<LaP1>}}, \texttt{\textcolor[HTML]{70A03D}{<LaP2>}}, \texttt{\textcolor[HTML]{3D7C91}{<LaP3>}}].
$$
 For the simplicity, $L$ is set to 3 in Figure [3](#fig:tokenizer){reference-type="ref" reference="fig:tokenizer"}. These tokens possess learnable yet randomly initialized embeddings that facilitate the integration of item content into actionable insights via a transformer network. **Item Palette is the output embeddings of the LaP.**

A learned palette block (LdP) mirrors the LaP in length but initially contains placeholder tokens: 
$$
\texttt{<LdP>} = [\texttt{\textcolor[HTML]{914444}{<LdP1>}}, \texttt{\textcolor[HTML]{70A03D}{<LdP2>}}, \texttt{\textcolor[HTML]{3D7C91}{<LdP3>}}.
$$
 It will replaced with output embeddings from the LaP before processing. This arrangement supports text-level reconstruction, ensuring the task block leverages the item palette for text generation from the first transformer layer.

The task block concludes the sequence with a token specific to the task and the answer sequence: 
$$
\texttt{<task>} = [t_i; \mathbf{a}_i],
$$
 where $t_i$ denotes a task, varying based on the attribute index, aimed at either reconstructing (when $0 < i \leq r$) the attribute used in the content block or predicting (when $r < i \leq m$) unseen attributes. Two possible examples can be: ``` `` ```[`<reconstruct_title>:`]{style="color: 847E35"}` `[`title:`]{style="color: 555555"}` `[`Yellowstone tourist injured ...`]{style="color: 555555"}`''` when $i=1$ and ``` `` ```[`<predict_category>:`]{style="color: 847E35"}` `[`category:`]{style="color: 555555"}` `[`travel`]{style="color: 555555"}`''` when $i=3$.

**Hierarchical Attention Masking.** Decoder-only large language models typically employ causal attention masks, which restrict each token to only attend to preceding tokens and itself, excluding future tokens. This traditional design does not suit scenarios where **only** the item palette is allowed to influence task output generation. Consequently, we implement a hierarchical attention masking scheme that encompasses both inner-block and inter-block masking.

As depicted in the diagonal of Figure [4](#fig:attention){reference-type="ref" reference="fig:attention"}, *inner-block masking* maintains causal attention to ensure sequential knowledge retention. In contrast, *inter-block masking* permits configurations of either unrestricted or no attention: the content block fully engages with the learnable palette block, while the learned palette block entirely focuses on the task block. All other inter-block attentions are disabled.

## Learning Multi-aspect Item Palette

We will perform domain-adaptive tuning on a decoder-only large language model to compress variable-length item content knowledge into a multi-aspect item palette. Our training objectives are designed to optimize the item palette's functionality: First, it should capture and retain ample item content information to facilitate accurate content reconstruction and minimize information loss. Second, each embedding in the item palette should be as independent and mutually exclusive as possible to ensure minimal redundancy. Therefore, we devise the following self-supervised training tasks.

**Generative Reconstruction or Prediction.** To fully incorporate content knowledge into the item palette, we create distinct input samples for each item by iterating through task ID $t_i$, ranging from $1$ to $m$. Each task ID corresponds to a unique reconstruction or prediction challenge as discussed before. Utilizing the specialized LAMIA architecture, the language model undergoes tuning with the next-token prediction task: 
$$
\mathcal{L}_\text{gen} = -\log P(a_{i,j+1} | a_{i,1}, a_{i,2}, \dots, a_{i,j}),
$$
 which is optimized using cross-entropy loss, where $a_{i,j}$ denotes the $j$-th token of the attribute $\mathbf{a}_i$.

To facilitate the transfer of item palette embeddings to the learned palette block, we employ *dual forward propagation*: during the initial forward pass, we capture the item palette embeddings, subsequently populate the LdP block, and deduce the task output based on the populated LdP block.

**Contrastive Learning.** *[Intra-Palette Contrastive Loss.]{style="color: intrac"}* Since the palette embeddings of each item at the same order capture specific perspectives of the item content and are intended for subsequent clustering, it is crucial that the embeddings of different orders for the same item are mutually exclusive and contain minimal redundant information. This ensures that the clustering results are independent of each other. To achieve this, we introduce the intra-palette contrastive learning task, which aims to decrease the similarity between palette embeddings of different orders. Specifically, we use Hinge Loss to restrict the similarity of the palette embeddings within each sample to remain within a certain threshold $\alpha_\text{intra}$, which can be formulated as: 
$$
\begin{aligned}
\bar{\mathbf{B}}_{i,j} = \frac{\mathbf{B}_{i,j}}{\|\mathbf{B}_{i,j}\|_2}, \\
\mathcal{L}_\text{intra} = \sum_{i=1}^{B} \sum_{j=1}^{L} \sum_{k=1, k \neq j}^{L} \max(0, \mathbf{s}(\bar{\mathbf{B}}_{i,j}, \bar{\mathbf{B}}_{i,k}) - \alpha_\text{intra})^2,
\end{aligned}
$$
 where $\mathbf{B} \in \mathrm{R}^{B \times L \times d}$ ($B$ and $L$ represent batch size and the palette size, respectively) is a batch of palette embeddings, $\bar{\mathbf{B}}_{i,j}$ represents the normalized palette embedding of the $j$-th item in the $i$-th order. $\mathbf{s}$ denotes the cosine similarity function.

*[Inter-Palette Contrastive Loss.]{style="color: interc"}* Furthermore, to address the code collision problem -- where multiple item palettes may collapse to the same semantic identifier -- we introduce a contrastive loss between embeddings of item palettes at the same order, encouraging them to remain semantically distinct. Specifically, we treat all other samples within the batch as negative samples for the current sample. We use Hinge Loss to restrict the similarity of the palette embeddings of the same order between negative sample pairs to remain within a certain threshold $\alpha_\text{inter}$, which can be formulated as: 
$$
\begin{aligned}
\mathcal{L}_\text{inter} = \sum_{i=1}^{B} \sum_{k=1, k \neq i}^{B} \sum_{j=1}^{L} \max(0, \mathbf{s}(\bar{\mathbf{B}}_{i,j}, \bar{\mathbf{B}}_{k,j}) - \alpha_\text{intra})^2.
\end{aligned}
$$

Therefore, the final training task of LAMIA is optimized by: 
$$
\mathcal{L}_\text{LAMIA} = \mathcal{L}_{\text{gen}} + \gamma \mathcal{L}_{\text{cl}} = \mathcal{L}_{\text{gen}} + \gamma \left( \mathcal{L}_{\text{intra}} + \mathcal{L}_{\text{inter}}\right),
$$
 where $\gamma$ is the hyperparameter that balances the contribution of the generative and contrastive loss.

![image](Assets/Figures/CodeTree.pdf){width=".8\\linewidth"}

## Quantization Using A Simple Clustering Algorithm

Unlike standard pipeline that employ complex, hard-to-train differentiable vector quantization techniques to segment item content embeddings into discrete tokens, our dense tokenizer efficiently maps item content features into reconstructable embeddings -- termed item palette -- that encapsulate domain-specific content. Hence, these dense vectors can be discretized into cluster indices using a training-free clustering approach. We first aggregate the output of the item palette embeddings for all items as follows: 
$$
\mathbf{E} = \begin{bmatrix}
        \mathbf{\textcolor[HTML]{957137}{e}}_{1,1} & \mathbf{\textcolor[HTML]{957137}{e}}_{1,2} & \cdots & \mathbf{\textcolor[HTML]{957137}{e}}_{1,n} \\
        \mathbf{\textcolor[HTML]{2E5D86}{e}}_{2,1} & \mathbf{\textcolor[HTML]{2E5D86}{e}}_{2,2} & \cdots & \mathbf{\textcolor[HTML]{957137}{e}}_{2,n} \\
        \vdots & \vdots & \ddots & \vdots \\
        \mathbf{e}_{v, 1} & \mathbf{e}_{v, 2} & \cdots & \mathbf{e}_{v, n}
    \end{bmatrix},
$$
 where $n$ denotes the number of items, and $\mathbf{e}_{i,j}$ represents the $i$-th item palette embedding of the $j$-th item with $D$ dimensions.

Next, we apply the principal component analysis (PCA) technique [pca] to reduce the high-dimensional $D$ vectors (over 1024 dimensions) to a lower dimension $d$, such as 32. The principal components are denoted by $\mathbf{\hat{e}}_{i,j}$ for each reduced embedding of $\mathbf{e}_{i,j}$.

Finally, we apply a simple, training-free clustering algorithm, such as K-Means [kmeans], to each row of the matrix, denoted as $\mathbf{\hat{E}}[i,:] = [\mathbf{\hat{e}}_{i,1}, \mathbf{\hat{e}}_{i,2}, \cdots, \mathbf{\hat{e}}_{i,n}]$. The resulting cluster indices are organized into a matrix: 
$$
\mathbf{C} = \begin{bmatrix}
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc1, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_{1,1}$}};
    \end{tikzpicture}
 & 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc1, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_{1,2}$}};
    \end{tikzpicture}
 & \cdots & 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc1, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_{1,n}$}};
    \end{tikzpicture}
 \\
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc2, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_{2,1}$}};
    \end{tikzpicture}
 & 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc2, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_{2,2}$}};
    \end{tikzpicture}
 & \cdots & 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc2, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_{2,n}$}};
    \end{tikzpicture}
 \\
        \vdots & \vdots & \ddots & \vdots \\
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=white, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_{L,1}$}};
    \end{tikzpicture}
 & 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=white, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_{L,1}$}};
    \end{tikzpicture}
 & \cdots & 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=white, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_{L,n}$}};
    \end{tikzpicture} 
    \end{bmatrix},
$$
 where $1 \leq c_{i,j} \leq k$ represents the cluster indices, and $k$ is the number of clusters. Thus, each item can be represented by $L$ discrete tokens: $\mathbf{c}_j= [c_{1,j}, c_{2,j}, \ldots, c_{v,j}]$.

<figure id="fig:recommender" data-latex-placement="t">
<embed src="Assets/Figures/Recommender.pdf" />
<figcaption>Instruction templates for tuning large language models as generative recommenders. The upper instruction outlines the primary training task of next-item prediction, while the lower instruction details an auxiliary text-token alignment task.</figcaption>
</figure>

## Generative Recommender

Like other item tokenization approaches, the item semantic identifiers, or discrete tokens, generated by the clusterer can be utilized in generative retrieval (or sequential recommendation). We can use both the traditional deep learning based recommendation models (DLRMs) or large language models (LLM as RS) for the generative recommendation training and inference. When using large language models as recommenders, we can additionally design the text-token alignment task to enhance the token comprehension capabilities, following LC-Rec [lc-rec], as illustrated in Figure [5](#fig:recommender){reference-type="ref" reference="fig:recommender"}.

**Training.** Given a user behavior sequence in which each item is represented by semantic tokens, this sequence is formalized as: 
$$
\mathrm{u} = [
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc1, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$u_{1,1}$}};
    \end{tikzpicture}
, 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc2, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$u_{1,2}$}};
    \end{tikzpicture}
, \ldots, 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=white, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$u_{1,v}$}};
    \end{tikzpicture}
, 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc1, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$u_{2,1}$}};
    \end{tikzpicture}
, 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc2, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$u_{2,2}$}};
    \end{tikzpicture}
, \ldots].
$$

When employing either DLRMs or LLMs as sequential recommendation backbones, the next-item prediction task is always a principal task, which can be roughly formalized as follows: 
$$
\mathcal{L}_\text{nip} = -\sum_{i=1}^{l} \sum_{j=1}^{L} \log P(u_{i,j+1} | u_{1,k}, \cdots, u_{i-1, k}, u_{i, 1}, \dots, u_{i,j}),
$$
 where $l$ denotes the number of items in the user sequence, and $0 < k \leq L$.

When employing a LLM as the backbone, the user sequence is concatenated using natural language; however, the loss computation exclusively considers semantic tokens, disregarding the natural language components. Additionally, we employ a text-token alignment task as a supplementary training object for the LLM. Following the instructions presented in Figure [5](#fig:recommender){reference-type="ref" reference="fig:recommender"}, the sequence can be structured as: $\mathrm{s} = [s_1, \cdots, s_l, 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc1, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_1$}};
    \end{tikzpicture}
, 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc2, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_2$}};
    \end{tikzpicture}
, \cdots, 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=white, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_L$}};
    \end{tikzpicture}
]$. Therefore, the alignment task can be formalized as: 
$$
\mathcal{L}_\text{align} = -\sum_{i=1}^{v} \log P(c_{i+1} | s_k, \cdots, 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=pc1, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_1$}};
    \end{tikzpicture}
, \dots, 
    \begin{tikzpicture}[baseline=-0.6ex]
        \node[fill=white, draw=black, text=black, rectangle, rounded corners=3pt, inner sep=2pt, draw, font=\scriptsize] {\texttt{$c_i$}};
    \end{tikzpicture}
),
$$
 where $l$ is the length of the natural language, and $0 < k \leq l$ represents any tokens in the language sequence.

**Inference.** The recommender will generate the semantic tokens for the next item in an autoregressive manner. Following previous work [tiger; @lc-rec], beam search [beamsearch] is applied to maintain top-K token combination.

                         **MIND**   **CDs**   **H&M**
  ---------------------- ---------- --------- ---------
  #Items                 25,634     19,684    15,889
  #Users                 45,000     45,000    45,000
  #Finetune              40,000     40,000    40,000
  #Test                  5,000      5,000     5,000
  Avg. User Length       11.78      5.19      8.67
  Avg. Item Appearance   20.69      11.70     22.44

  : Dataset statistics. {#tab:dataset}

# Experiments

## Experimental Setup

**Datasets.** We conduct experiments on three real-world content-based recommendation dataset, i.e., MIND (news), Amazon CDs (music), and H&M (fashion). The dataset statistics are summarized in Table [1](#tab:dataset){reference-type="ref" reference="tab:dataset"}.

**Baseline models.** We benchmark our proposed LAMIA framework against unique ID-based recommenders (GRU4Rec [gru4rec], Caser [caser], SASRec [sasrec], Bert4Rec [bert4rec], and P5 [p5]) and semantic code-based recommenders (TIGER [tiger] and LC-Rec [lc-rec], CoST [CoST], and EAGER [eager]). It is important to note that comparing other methods with EAGER is not equitable, as EAGER learns semantic identifiers based on both item content and behavioral knowledge. All code-based recommenders, i.e., TIGER, LC-Rec, CoST, and our LAMIA, represent each item using four codes ($v=4$), with a fixed code vocabulary of 256 at each position.

**Evaluation Metrics.** We follow the common practice [tiger; @tokenrec] to evaluate the effectiveness of sequential recommenders with the widely used metrics, i.e., Recall and NDCG [ndcg]. In this work, we use Recall@1, Recall@5, Recall@10, Recall@20, NDCG@1, NDCG@5, NDCG@10, and NDCG@20 for evaluation.

**Implementation Details.** *i) LAMIA.* We utilize the pretrained OPT-350M [opt] as the backbone LLM to learn item palette. Optimization is performed using the Adam [kingma2014adam] optimizer with a learning rate of 1e-4, a batch size of 128, a LoRA rank of 128, a palette size $L$ of 4, intra-/inter-palette contrastive margins $\alpha_\text{intra}$ and $\alpha_\text{inter}$ of 0.1 and 0.25, palette contrastive weights $\gamma$ of 0.1. *ii) Self-supervised generative tasks.* For the MIND dataset ($m=4$, $k=2$), we use news title and abstract to form the content block, and four generative tasks are designed: generating title, abstract, category and subcategory for the MIND dataset. For the H&M dataset ($m=k=7$), we use fashion description, product type, product group, appearance name, color master name, color value name, and index name to form the content block, and each attribute will correspond to a generation task. *iii) Clusterer.* We apply PCA [pca] to reduce 1024-dimensional item embeddings to 64 components, subsequently clustering each position into 256 groups. We set the similarity threshold of the Hinge Loss in Eq. (8) to 0.25 and the loss weight balancing hyperparameter $\gamma$ to 0.1. *iv) Item Collision.* We use an additional index token to ensure items will be mapped into different semantic identifier. *v) Generative recommender.* We set the maximum length of user history sequence to 20 and we use the last item in the sequence as the prediction target. We use the same pretrained OPT-base as the backbone with a learning rate of 5e-4, a batch size of 64 and a LoRA rank of 128. For LLM based recommender, the training starts with the joint learning of generative recommendation task and text-token alignment task. After model convergence, the model will further be tuned by the single generative recommendation task. Early stopping mechanism is used with patience of 5. All the experiments are conducted on a single NVIDIA A100 device with 80GB memory. We release all our code and data for other researches to reproduce our work. We employ the RecBench benchmark [recbench] for evaluating the recommendation abilities of large language models, for most of our experiments.

##  Main Results

<figure id="fig:length" data-latex-placement="t">

<figcaption>Performance comparison of <span class="smallcaps">LAMIA</span> and RQ-VAE based on different semantic identifier lengths. Experiments are conducted on the MIND dataset. The RQ-VAE curve is produced by the TIGER model.</figcaption>
</figure>

<figure id="fig:t-SNE" data-latex-placement="t">

<figcaption>Visualization for the semantic identifiers produced by RQ-VAE (TIGER <span class="citation" data-cites="tiger"></span>) and our <span class="smallcaps">LAMIA</span> on the MIND dataset. Each point represents an item, with points of the same color indicating items assigned the same automatically generated category label. Spatial proximity between points reflects a close semantic relationship as defined by ground-truth information within each subfigure. Categories are <strong>RANDOMLY</strong> selected. Our <span class="smallcaps">LAMIA</span> is designed to generate multi-aspect semantic tokens, with each token at different positions capturing a distinct aspect of item semantics. This design is reflected in the clustering behavior observed within certain categories.</figcaption>
</figure>

Table [\[tab:big-table\]](#tab:big-table){reference-type="ref" reference="tab:big-table"} provides an overview of the performance across 11 baselines over two datasets. Drawing from the results, we can derive the following observations:

**Firstly**, within the SASRec series, performance generally improves with an increasing number of attention layers, reflecting the scaling behavior of conventional sequential recommenders. Semantic identifier-based methods outperform unique identifier-based ones on the MIND and CDs datasets. However, in the H&M dataset, the latter performs better -- likely due to low-quality content features, where similar item descriptions (e.g., clothing) correspond to different labels (e.g., color, type), making effective tokenization challenging.

**Secondly**, for the TIGER-Transformer series, increasing the number of transformer layers generally leads to improved performance. Notably, replacing TRM$_\text{12L}$ with a 12-layer BERT$_\text{base}$ as the generative recommender results in a significant performance boost. This highlights the value of pretrained language models in capturing rich semantic information and user intent, even when such capabilities are implicitly encoded in semantic IDs.

**Thirdly**, LC-Rec, which extracts item content embeddings using LLaMA-1$_\text{7B}$, underperforms compared to TIGER's SentenceBERT-based model. Although LLaMA-1 possesses broader world knowledge, SentenceBERT--specifically pretrained for sentence representation--achieves better results across all three datasets. This suggests that BERT's domain knowledge is sufficient for content understanding in this context.

**Fourthly**, our proposed LAMIA with parallel semantic IDs outperforms the traditional hierarchical semantic ID approach, achieving the best results on two datasets and competitive performance on H&M, second only to SASRec$_\text{12L}$. These results demonstrate the effectiveness of our model design.

## Ablation Studies

Here, we study the effectiveness of various components within our framework. Based on the results from Table [\[tab:ablation\]](#tab:ablation){reference-type="ref" reference="tab:ablation"}, we can make the following observations:

**Firstly**, the first row (RQ-VAE-BERT$_\text{base}$) adheres to the conventional RQ-VAE semantic tokenization pipeline, utilizing the same pretrained OPT-base model as our LAMIA. Our LAMIA outperforms this variant, showcasing the advantages of domain-adaptive tuning and the incorporation of a multi-aspect item palette.

**Secondly**, LAMIA without $\mathcal{L}_{cl}$ lacks the auxiliary contrastive task that is designed to augment the separability of item palette embeddings. Consequently, this configuration may lead to redundant storage of similar item content features within different embeddings, thereby complicating the clustering process. The suboptimal performance of this model variant relative to our fully implemented LAMIA underscores the efficacy of incorporating a palette contrastive task.

**Thirdly**, LAMIA without $\mathcal{L}_{align}$, trained solely with the sequential recommendation task (i.e., next-item prediction), performs less effectively compared to our LAMIA. Introducing the text-token alignment task is crucial for bridging the gap between text and tokens, forcing the LLMs to learn the real semantics behind the discrete tokens (semantic identifiers), thereby enhancing the semantic understanding of user sequences.

## Effect of Semantic Identifier Length

We also explore the effect of semantic identifier length (or item palette) on performance, as illustrated in Figure [6](#fig:length){reference-type="ref" reference="fig:length"}. The analysis reveals that for both RQ-VAE and our LAMIA, performance improves as the identifier length increases up to 6. Beyond this point, performance for RQ-VAE declines, whereas LAMIA continues to show slight improvements when the length reaches 8. This divergence in performance is attributed to the hierarchical and residual discretization method employed by RQ-VAE, where later discrete tokens tend to contain less information than earlier ones, diminishing their utility and adversely affecting overall performance. Conversely, our LAMIA adopts a multi-aspect item palette approach, treating each palette embedding equitably, with each embedding encapsulating a segment of the item's content. Therefore, increasing the length of the palette enhances the granularity and richness of the representation.

## Visualization

Finally, we visualize semantic identifiers from both RQ-VAE and our LAMIA using the t-SNE [tsne] technique to project item content embeddings extracted by SentenceT5 [sentenceT5] into two dimensions. Shorter distances between points in subfigures suggest closer semantic relationships between items. Each semantic token in our study has 256 potential categories, from which we randomly selected five for visualization in Figure [7](#fig:t-SNE){reference-type="ref" reference="fig:t-SNE"}, revealing distinct clustering behaviors. **Firstly**, RQ-VAE's initial token clustering reflects its use of hierarchical techniques that group items based on their original embeddings, but residual influences cause dispersion in subsequent layers. **Secondly**, our LAMIA displays focal clusters for each token (e.g., Category 197 in Figure [\[fig:our-1\]](#fig:our-1){reference-type="ref" reference="fig:our-1"}, Category 5 in Figure [\[fig:our-2\]](#fig:our-2){reference-type="ref" reference="fig:our-2"}), illustrating that primary item semantics, as deduced by t-SNE, are represented across different tokens, each corresponding to distinct aspects, necessitating diverse token positions for comprehensive semantic learning.

# Conclusion

In this paper, we introduce LAMIA, a novel semantic tokenization framework designed for generative recommendation. Unlike existing methods that primarily rely on pretrained embeddings and RQ-VAE techniques, our LAMIA framework focuses on learning a multi-aspect item palette through text-based reconstruction. This approach not only generates more diverse semantic tokens but also avoids the training instabilities associated with RQ-VAE. Our experimental results demonstrate the effectiveness of LAMIA, showing significant improvements in generative recommendation metrics.

While LAMIA provides a new perspective for learning parallel and comprehensive semantic tokens, the self-supervised fine-tuning of large language models using a text-level reconstruction task can be time-consuming. In the future, we plan to explore strategies to expedite the multi-aspect palette learning process.

# GenAI Usage Disclosure {#genai-usage-disclosure .unnumbered}

ChatGPT was utilized during the preparation of this paper to assist with text refinement and proofreading, enhancing the clarity and coherence of the writing. The content and research of this paper were developed independently, without the use of GenAI tools.

[^1]: <https://anonymous.4open.science/r/LAMIA/>
