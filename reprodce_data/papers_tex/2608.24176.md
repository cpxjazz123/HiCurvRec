
\<ccs2012\> \<concept\> \<concept_id\>10002951.10003317.10003338\</concept_id\> \<concept_desc\>Information systems Retrieval models and ranking\</concept_desc\> \<concept_significance\>300\</concept_significance\> \</concept\> \</ccs2012\>

# Introduction

Traditional recommender systems often assign a random ID embedding to each item, with learning embeddings as the model's core objective. However, embeddings learned by ID-based models (GNNs [wang2019neural], RNNs [hidasi2015session], or self-attention [kang2018self; @zhou2018deep]) are completely independent of one another, so the number of parameters grows linearly with the number of items, limiting model capacity in practical online recommender systems. Moreover, the cold-start issue is another significant drawback, *i.e.*, the model struggles to recommend new items with few interaction records.

Inspired by the training paradigm of large language models, some studies now tokenize items based on their semantic embeddings to generate a sequence of discrete token IDs (also called semantic IDs) [rajput2023recommender; @hou2025generating; @hou2023learning], creating a globally shared token vocabulary. Sequential recommendation models then learn token embeddings by decoding the token IDs of the next item. This approach relies on token embeddings to model atomic information in the semantic space of all items, effectively constraining the model's parameter size while naturally resolving the cold-start issue. A representative work, TIGER [rajput2023recommender], uses residual-quantized variational auto-encoder (RQ-VAE) [zeghidour2021soundstream] as its tokenizer, applying hierarchical encoding to semantic embeddings. This creates strong correlations between codebooks, so decoding the next token ID relies on previously decoded IDs, causing an efficiency bottleneck: the number of inference steps must equal the number of codebooks. Moreover, the codebook collapse and conflicts common in RQ-VAE [kuai2024breaking] make its industrial application require substantial experience and expertise [zhou2025onerec]. Pursuing independent tokenization to enable efficient parallel decoding is thus a natural next step, and this decoding-efficiency advantage over RQ-VAE-based sequential decoding has been empirically validated in [hou2025generating]. Existing methods using product quantization (PQ) [jegou2010product] directly partition semantic embeddings and encode each part independently [hou2023learning], but still face two critical challenges:

- **Dimension correlations**. The correlations between the dimensions of the semantic embeddings violate the dimensional-independence assumption required for independent tokenization. Although optimized product quantization (OPQ) [ge2013optimized] alleviates this by decomposing the raw space into subspaces via an orthogonal transformation, dimensions within each subspace remain correlated [hou2025generating]. When dimensions are correlated, embeddings lie on a complex, skewed manifold, but independent quantization imposes a grid-like structure over it, leading to poor quantization [zhang2022anisotropic].

- **Complex embedding distribution**. The unknown, complex distribution harms the semantic representational ability of embeddings [li2020sentence] and causes large quantization errors when tokenized directly. Specifically, these embeddings are often highly anisotropic, occupying a non-uniform cone rather than being evenly spread [jegou2010product], making standard quantization codebooks an inefficient fit, especially in cross-domain or multi-modal scenarios where embeddings from diverse sources form distinct, separated clusters.

In this work, we propose **Tlow, a flow-based item tokenizer that transforms raw semantic embeddings into latent embeddings conforming to a standard normal distribution**. Compared to the raw, correlated, and anisotropic embedding space, the transformed latent space better satisfies the dimensional-independence assumption underlying PQ-based independent quantization [jegou2010product; @ge2013optimized], mitigating the quantization error induced by correlated and skewed distributions. The resulting latent embeddings combine dimensional independence with distributional simplicity, facilitating more accurate tokenization and more semantically distinct token embeddings. Specifically, Tlow processes semantic embeddings with a multi-scale architecture [kingma2018glow], built from basic units called "A Step of Flow", each comprising three layers: Activation Normalization (ActNorm), Invertible Linear, and Affine Coupling. We apply PQ on the latent embeddings to generate token IDs for each item. Figure [1](#fig:intro){reference-type="ref" reference="fig:intro"} compares 16-bit (*i.e.*, 16-part) OPQ and Tlow tokenization on the "CDs and Vinyl" dataset from Amazon Reviews [mcauley2015image], showing albums sharing the same first-position token ID. Although these albums are all related to the "Pop" genre, OPQ groups in many albums of different genres (*e.g.*, "Metal", "British Invasion", "Jazz"), whereas Tlow's tokenization yields distinct, clear semantics, with most albums genuinely "Pop". Tlow also exhibits significantly lower genre diversity than OPQ, as indicated by fewer categories and lower entropy. We then use user behavioral data to train the sequential recommendation model and the globally shared token embeddings, introducing a novel codebook guidance that aligns the token embedding space with the codebook space so token embeddings capture distinct semantics and atomic information.

We conduct extensive experiments on four Amazon Reviews datasets from different commodity categories. Tlow significantly improves recommendation performance given the same sequential model, validating the effectiveness of tokenization within a standard normal distribution space; ablation studies further confirm the importance of the latent embeddings' semantic information and the codebook guidance. Performance gains in cross-domain and multi-modal recommendations further support Tlow's effectiveness in simplifying complex semantic embedding distributions, although the improvement is not uniformly largest across every domain and modality metric. On China's largest social media platform WeChat, we conduct online A/B testing for a multi-modal picture[^1] retrieval task, where replacing item IDs with Tlow's token IDs yields significant gains in conversion metrics, especially for newly published pictures.

<figure id="fig:intro" data-latex-placement="t">
<embed src="figs/intro.pdf" style="width:86.0%" />
<figcaption>A Comparison of semantic clarity of token IDs generated by OPQ and Tlow tokenization.</figcaption>
</figure>

# Tlow

In this work, we formulate the task as sequential recommendations. Specifically, based on each user's historical interaction sequence $\{i_1, i_2, \cdots, i_T\}$, the recommendation model aims to predict the next interaction item $i_{T+1}$, where $T$ is the sequence length. Traditional ID-based models assign a random ID for each item and learn ID embeddings through sequential models like Transformer decoder. However, ID-based models suffer from inherent problems of cold-start issues, excessive parameters, and so on. Item tokenizer leverages the semantic embedding $\mathbf{x}$ to transform each item into a sequence of token IDs, where $\mathbf{x}$ is obtained from pre-trained models with item features (*e.g.*, title, cover image) as the input. In this way, tokenization-based sequential models have the objective of decoding token IDs of the next item, similar to the training paradigm of large language models. This approach overcomes the aforementioned fundamental problems by learning a shared set of token embeddings.

## Overview

As stated in the introduction, dimensional correlations and complex distribution of semantic embeddings lead to challenges of independent tokenization. In this work, we propose Tlow with a multi-scale architecture [kingma2018glow] to transform semantic embedding $\mathbf{x}\in \mathbb{R}^{d_s}$ into latent embedding $\mathbf{z}\in \mathbb{R}^{d_s}$ conforming to a standard normal distribution, where $d_s$ is the embedding dimension. We can perform more accurate independent tokenization on $\mathbf{z}$, generating token IDs with clearer semantics. Like all flow-based models, Tlow's log-likelihood objective is also to minimize: 
$$
\mathcal{L}_f = -\frac{1}{\vert \mathcal{X}\vert}\sum_{\mathbf{x}\in \mathcal{X}}\log p_{\boldsymbol{\theta}}(\mathbf{x}),
$$
 where $\mathcal{X}$ denotes the set of semantic embeddings of all the items and $\boldsymbol{\theta}$ are learnable model parameters. The probability density function of Tlow can be further written as: 
$$
\log p_{\boldsymbol{\theta}}(\mathbf{x}) = \log p_{\boldsymbol{\theta}}(\mathbf{z}) + \log\vert\det(\text{d}\mathbf{z}/\text{d}\mathbf{x})\vert,
$$
 where $\text{d}\mathbf{z}/\text{d}\mathbf{x}$ is the Jacobian matrix of the transformation from $\mathbf{x}$ to $\mathbf{z}$, and $\det(\cdot)$ denotes the matrix determinant.

Tlow contains multiple blocks, each consisting of a multi-step flow where each step includes three transformation layers, *i.e.*, ActNorm, Invertible Linear, and Aﬃne Coupling layer. Figure [2](#fig:tlow){reference-type="ref" reference="fig:tlow"} illustrates the model architecture of Tlow.

<figure id="fig:tlow" data-latex-placement="t">
<embed src="figs/model.pdf" style="width:90.0%" />
<figcaption>The illustration of Tlow Architecture with <span class="math inline">\(N=3\)</span> blocks and <span class="math inline">\(M=2\)</span> flows, where the dimension of semantic embedding is <span class="math inline">\(d_s = 4\)</span> (left). An example of “A Step of Flow” processing embedding with the dimension <span class="math inline">\(d=4\)</span> (right).</figcaption>
</figure>

## A Step of Flow

A step of flow consists of the following three transformation layers:

- **ActNorm Layer**. For the input $\mathbf{x}_0\in \mathbb{R}^{d}$, this layer performs activation normalization for stable training as follows, 
$$
\mathbf{x}_1 = \mathbf{s}\odot (\mathbf{x}_0 + \mathbf{t}),
$$
 where $\odot$ denotes the element-wise product and $\mathbf{s}, \mathbf{t}\in \mathbb{R}^{d}$ are learnable scale and bias parameters, respectively. The log-determinant of this layer is: 
$$
\log\vert\det(\text{d}\mathbf{x}_1/\text{d}\mathbf{x}_0)\vert = \sum_{j=1}^d\log\vert \mathbf{s}_j \vert.
$$

- **Invertible Linear Layer**. For the input $\mathbf{x}_1$, this layer learns an invertible linear transformation to allow the dimensions of the embedding to influence one another: 
$$
\mathbf{x}_2 = \mathbf{W}\mathbf{x}_1 = (\mathbf{P}\mathbf{L}\mathbf{U})\mathbf{x}_1.
$$
 The linear matrix $\mathbf{W}\in \mathbb{R}^{d\times d}$ is decomposed into the product of a permutation matrix $\mathbf{P}$, a lower triangular matrix $\mathbf{L}$, and an upper triangular matrix $\mathbf{U}$ to facilitate the computation of the determinant. We keep the diagonal elements of $\mathbf{L}$ as ones, while making the diagonal of $\mathbf{U}$ a set of learnable parameters $\mathbf{w}\in \mathbb{R}^d$. In this way, the log-determinant of this layer is: 
$$
\begin{aligned}
      \log\vert\det(\text{d}\mathbf{x}_2/\text{d}\mathbf{x}_1)\vert &= \log\vert\det(\mathbf{W})\vert \\
      &= \log\vert\det(\mathbf{P})\vert + \log\vert\det(\mathbf{L})\vert + \log\vert\det(\mathbf{U})\vert \\
      &= \sum_{j=1}^d\log\vert \mathbf{w}_j \vert.
  \end{aligned}
$$

- **Aﬃne Coupling Layer**. For the input $\mathbf{x}_2$, this layer first divides it into two halves $\mathbf{x}_2^a$ and $\mathbf{x}_2^b$, and performs the transformation as follows: 
$$
\begin{aligned}
      &\mathbf{x}_3 = [\mathbf{x}_2^a, \mathbf{s}^b\odot (\mathbf{x}_2^b + \mathbf{t}^b)], \\
      &[\mathbf{s}^b, \mathbf{t}^b] = g(\mathbf{x}_2^a),
  \end{aligned}
$$
 where $g: \mathbb{R}^{\frac{d}{2}} \rightarrow \mathbb{R}^d$ is a MLP to generate scale and bias parameters based on $\mathbf{x}_2^a$ to transform $\mathbf{x}_2^b$. The log-determinant of this layer is: 
$$
\log\vert\det(\text{d}\mathbf{x}_3/\text{d}\mathbf{x}_2)\vert = \sum_{j=1}^{d/2}\log\vert \mathbf{s}_j^b \vert.
$$

Combining these three layers together, the log-determinant of a step of flow is: 
$$
\Delta = \log\vert\det(\text{d}\mathbf{x}_1/\text{d}\mathbf{x}_0)\vert + \log\vert\det(\text{d}\mathbf{x}_2/\text{d}\mathbf{x}_1)\vert + \log\vert\det(\text{d}\mathbf{x}_3/\text{d}\mathbf{x}_2)\vert.
$$

## Flow-based Tokenizer

Tlow contains $N$ blocks and each block consists of $M$ steps of flow. For the $n$-th block, the output $\mathbf{z}_n\in \mathbb{R}^{\frac{d_s}{2^{n-1}}}$ is divided into two halves $\mathbf{z}_n^a\in \mathbb{R}^{\frac{d_s}{2^{n}}}$ and $\mathbf{z}_n^b\in \mathbb{R}^{\frac{d_s}{2^{n}}}$, which serve as the input of the next block and partial output (*i.e.*, partial $\mathbf{z}$) of Tlow, respectively. We estimate the log-likelihood of $\mathbf{z}_n^b$ as follows: 
$$
\begin{aligned}
    &\log p(\mathbf{z}_n^b) = \log \mathcal{N}(\mathbf{z}_n^b; \boldsymbol{\mu}_n, \boldsymbol{\sigma}_n^2), \\
    &[\boldsymbol{\mu}_n, \boldsymbol{\sigma}_n^2] = h(\mathbf{z}_n^a),
\end{aligned}
$$
 where $h: \mathbb{R}^{\frac{d_s}{2^n}} \rightarrow \mathbb{R}^{\frac{d_s}{2^{n-1}}}$ is an MLP module to predict the mean $\boldsymbol{\mu}_n$ and variance $\boldsymbol{\sigma}_n^2$ of $\mathbf{z}_n^b$ based on $\mathbf{z}_n^a$. Combining the outputs of all the blocks, we obtain final output of Tlow $\mathbf{z} = [\mathbf{z}_1^b, \mathbf{z}_2^b, \cdots, \mathbf{z}_N^b] \in \mathbb{R}^{d_s}$. Note that $\mathbf{z}_N^b = \mathbf{z}_N$ since we do not need to divide the output of the last block. Moreover, the input of the first block is $\mathbf{x}$. We then formulate: 
$$
\log p_{\boldsymbol{\theta}}(\mathbf{z}) = \sum_{n=1}^N \log p(\mathbf{z}_n^b).
$$
 In addition, the log-determinant of Tlow is calculated as follows: 
$$
\log\vert\det(\text{d}\mathbf{z}/\text{d}\mathbf{x})\vert = \sum_{n=1}^N \sum_{m=1}^M \Delta_{n,m},
$$
 where $\Delta_{n,m}$ denotes the log-determinant of the $m$-th step of flow in the $n$-th block. After training Tlow with the log-likelihood objective $\mathcal{L}_f$, the semantic embedding $\mathbf{x}$ is transformed into a latent embedding $\mathbf{z}$ conforming to a standard normal distribution, where the dimensions are independent of each other.

For item tokenization, we perform the PQ on $\mathbf{z}$ to obtain $C$ token IDs. Specifically, $\mathbf{z}$ is divided into $C$ parts $[\mathbf{z}_1, \mathbf{z}_2, \cdots, \mathbf{z}_C]$, each of which is independently encoded using K-means to obtain a corresponding codebook $\mathcal{C}_k = \{\mathbf{c}_k^1, \mathbf{c}_k^2, \cdots, \mathbf{c}_k^S\}$. Here, $\mathbf{c}_k^j\in \mathbb{R}^{\frac{d_s}{C}}$ is the $j$-th quantized codeword and $S$ denotes the codebook size. For the $k$-th tokenization, the token ID is defined as: 
$$
c_k = \mathop{\mathrm{arg\,min}}_{j\in \{1, 2, \cdots, S\}}\Vert \mathbf{z}_k - \mathbf{c}_k^j\Vert^2.
$$
 In this way, Tlow tokenizes each item into discrete IDs $[c_1, c_2, \cdots, c_C]$.

## Token IDs for Recommendation

Given token IDs of all the items, a sequential model (*e.g.*, Transformer decoder) aims to generate the IDs of the next item, with a set of token embeddings learned. Specifically, there is a one-to-one correspondence between the token embeddings $\mathbf{E}\in \mathbb{R}^{C\times S\times d_m}$ and codebooks $\mathbf{C}\in \mathbb{R}^{C\times S\times \frac{d_s}{C}}$, where $d_m$ denotes the dimension of token embeddings. Traditional ID embedding can be replaced with the aggregated token embeddings $\mathbf{e}\in \mathbb{R}^{d_m}$ for each item: 
$$
\mathbf{e} = \frac{1}{C}\sum_{k=1}^C \mathbf{E}_{k, c_k}.
$$
 The sequential model further encodes the user's historical embedding sequence $\left[\mathbf{e}_{i_1}, \mathbf{e}_{i_2}, \cdots\right]$ and outputs a final hidden state $\mathbf{h}\in \mathbb{R}^{d_m}$. Following [hou2025generating], we predict the log-likelihood of interaction with the target item $i_t$ with token IDs $\left[c_1^t, c_2^t, \cdots, c_C^t\right]$ as follows: 
$$
\log p(i_t\vert \mathbf{h}) = \sum_{k=1}^C\log p\left(c_k^t\vert \mathbf{h}\right) = \sum_{k=1}^C\log \frac{\exp{\left(\mathbf{E}_{k, c_k^t}^\top g_k(\mathbf{h})/\tau\right)}}{\sum_{j=1}^S\exp{\left(\mathbf{E}_{k, j}^\top g_k(\mathbf{h})/\tau\right)}},
$$
 where $\tau$ is the temperature hyperparameter. The $k$-th project head $g_k: \mathbb{R}^{d_m} \rightarrow \mathbb{R}^{d_m}$ decodes the $k$-th token ID of the next item. This decoding approach owes to the independence between different parts of the latent embedding $\mathbf{z}$. Furthermore, the training loss for recommendation can be formulated as: 
$$
\mathcal{L}_{rec} = -\sum_{(\mathbf{h}, i_t)} \log p(i_t\vert \mathbf{h}).
$$

## Learning Token Embeddings with Codebook Guidance

Since Tlow tokenizes items based on latent embeddings, the quantized codebooks imply clearer semantics contained in the whole set of items. In other words, each codeword in a codebook encodes atomic information derived from the decomposition of items' semantics, as the illustration in Figure [1](#fig:intro){reference-type="ref" reference="fig:intro"}. Therefore, learning token embeddings with the codebook guidance will help enhance recommendations. Unlike independent alignment for each item or behavior sequence used in existing works [wang2024learnable; @liu2024generative], we propose to directly align two latent spaces spanned by token embeddings and codebooks. The token space $\mathbf{\Phi}\in \mathbb{R}^{C\times S\times S}$ and codebook space $\mathbf{\Psi}\in \mathbb{R}^{C\times S\times S}$ are defined based on cosine similarities between token embeddings and codewords as follows: 
$$
\mathbf{\Phi}_{k,i,j} = \frac{\mathbf{E}_{k, i}^\top \mathbf{E}_{k, j}}{\Vert\mathbf{E}_{k, i}\Vert\cdot \Vert\mathbf{E}_{k, j}\Vert},
    \mathbf{\Psi}_{k,i,j} = \frac{\mathbf{C}_{k, i}^\top \mathbf{C}_{k, j}}{\Vert\mathbf{C}_{k, i}\Vert\cdot \Vert\mathbf{C}_{k, j}\Vert}.
$$
 Furthermore, we implement the codebook guidance as a simple but effective MSE loss: 
$$
\mathcal{L}_{sim} = \text{MSE}\left(\vert\mathbf{\Phi} - \mathbf{\Psi}\vert\right).
$$
 Finally, the sequential model and token embeddings are learned by training the combined loss $\mathcal{L} = \mathcal{L}_{rec} + \lambda\mathcal{L}_{sim}$, where $\lambda$ is the degree of codebook guidance.

# Experiments

We conduct experiments under three scenarios to evaluate the effectiveness of our proposed Tlow, including general, cross-domain, and multi-modal sequential recommendation.

## Experimental Setup

### Datasets

We use four commodity categories in Amazon Reviews dataset [mcauley2015image] for experiments, including "Sports and Outdoors (Sports), "Beauty", "Toys and Games (Toys)", and "CDs and Vinyl (CDs)". Following existing works [hou2025generating; @hou2023learning; @rajput2023recommender], users' reviews are regarded as item interactions and arranged chronologically as historical item sequences. We also use a processed dataset "Cloth-Sports" from a state-of-the-art (SOTA) work [liu2025bridge] for cross-domain sequential recommendation. This dataset is collected from "Clothing Shoes and Jewelry" and "Sports and Outdoors" categories in Amazon dataset. Most of the users in this dataset overlap across two categories. The statistics of used datasets are shown in Table [1](#tab:dataset){reference-type="ref" reference="tab:dataset"}, where Avg. Length means the length of historical sequence averaged over all the users.

The last item in a historical sequence is used for testing and the second-to-last item for validation, which is the widely adopted leave-one-out evaluation protocol in existing works [kang2018self; @hou2025generating; @zhao2022revisiting].

+--------------+------------+------------+-------------------+-----------------+
| **Datasets** | **#Users** | **#Items** | **#Interactions** | **Avg. Length** |
+:============:+:==========:+:==========:+:=================:+:===============:+
| **Sports**   | 35,598     | 18,357     | 260,739           | 8.32            |
+--------------+------------+------------+-------------------+-----------------+
| **Beauty**   | 22,363     | 12,101     | 176,139           | 8.87            |
+--------------+------------+------------+-------------------+-----------------+
| **Toys**     | 19,412     | 11,924     | 148,185           | 8.63            |
+--------------+------------+------------+-------------------+-----------------+
| **CDs**      | 75,258     | 64,443     | 1,022,334         | 14.58           |
+--------------+------------+------------+-------------------+-----------------+
| **Cloth**    | 9,933      | 3,278      | 97,741            | 10.71           |
+--------------+------------+------------+-------------------+                 |
| **Sports**   | 4,263      | 1,021      | 11,879            |                 |
+--------------+------------+------------+-------------------+-----------------+

: Statistics of used datasets. {#tab:dataset}

### Baselines

We compare Tlow with two types of baselines following existing works [hou2025generating; @liu2024generative; @rajput2023recommender]. ***Traditional ID-based models*** include Caser [tang2018personalized], GRU4Rec [hidasi2015session], HGN [ma2019hierarchical], BERT4Rec [sun2019bert4rec], SASRec [kang2018self], FDSA [zhang2019feature], and S$^3$-Rec [zhou2020s3], which adopt different neural architectures (*e.g.*, CNNs, RNNs, and Transformers) to model user behavior sequences with randomly assigned item IDs. ***Tokenization-based models*** include VQRec [hou2023learning], TIGER [rajput2023recommender], ETEGRec [liu2024generative], RecJPQ [petrov2024recjpq], HSTU [zhai2024actions], and RPG [hou2025generating], which leverage various quantization techniques (*e.g.*, PQ, RQ-VAE, and OPQ) to tokenize item semantic embeddings for generative recommendation.

### Evaluation Metrics

We use widely adopted ranking metrics Recall@$k$ (R@$k$) and NDCG@$k$ (N@$k$) for performance evaluation, where $k$ is set as $5$ and $10$ following [hou2025generating; @rajput2023recommender]. All the items are included for full ranking to avoid sampling bias when calculating evaluation metrics [krichene2020sampled].

### Implementation Details

We implement our Tlow with Pytorch. All the experimental setups for training and evaluation follow RPG [hou2025generating], thus we use baseline results from the original paper and rerun RPG. For a fair comparison, all the models use the extracted item semantic embeddings by the text encoder `sentence-t5-base` [ni2021sentence], leading to $d_s = 768$. We set the number of blocks and the steps of flow in Tlow as $N = 4$ and $M = 4$. In fact, the recommendation performance is not sensitive to the number of blocks and flows, because Tlow can easily transform the semantic embeddings into latent embeddings conforming to a standard normal distribution. The number of codebooks $C\in \{16, 32, 64, 96, 128\}$ and the codebook size $S$ is fixed as $256$ following RPG. The temperature $\tau\in \{0.03, 0.05, 0.07\}$ when decoding token IDs. For the hyperparameters of the sequential model, we keep them consistent with those of RPG to ensure a similar number of model parameters: a 2-layer GPT-2 with the token embedding dimension of $d_m = 448$. Since Tlow decodes all $C$ token IDs of the next item independently within a single forward pass (Eq. [\[eq:pmodel\]](#eq:pmodel){reference-type="ref" reference="eq:pmodel"}), in the same manner as RPG, it retains the same decoding parallelism as RPG and thus the same decoding-efficiency advantage over RQ-VAE-based sequential decoding (*e.g.*, TIGER) that has already been empirically validated in [hou2025generating]; we therefore do not repeat separate latency/throughput benchmarking in this work.

## Overall Performance

The overall performance comparison is shown in Table [\[tab:overall\]](#tab:overall){reference-type="ref" reference="tab:overall"}. It is obvious that tokenization-based models using item semantics significantly outperform purely ID-based models. These results prove the effectiveness of item tokenization for more accurate modeling of user behaviors. Moreover, Tlow performs best on all the metrics across four datasets, demonstrating better tokenization in the transformed latent space through a flow-based model. It is worth noting that when using the same semantic embeddings generated by `sentence-t5-base`, RPG with its independent tokenizer does not outperform TIGER consistently. This also demonstrates the crucial role of Tlow's tokenization on latent embeddings conforming to a standard normal distribution.

## Ablation Study

We conduct further experiments to validate the effectiveness of two critical modules in Tlow: the transformed latent embeddings $\mathbf{z}$ and the codebook guidance.

- **Random** $\mathbf{z}$. Latent embeddings $\mathbf{z}$ are sampled directly from a standard normal distribution instead of being transformed from semantic embeddings by Tlow.

- **w/o** $\mathcal{L}_{sim}$. The codebook guidance is removed by setting its corresponding degree $\lambda = 0$.

The results in Table [\[tab:ablation\]](#tab:ablation){reference-type="ref" reference="tab:ablation"} demonstrate the effectiveness of codebook guidance for enhanced recommendation through learning a semantically clearer latent space of token embeddings. Furthermore, the tokenization based on randomly sampled $\mathbf{z}$ leads to a significant performance drop. This confirms that Tlow retains rich semantic information necessary for behaviors modeling when transforming the embedding $\mathbf{x}$.

## Cross-domain and Multi-modal Recommendation

In this section, we further validate the necessity and effectiveness of transforming semantic embeddings from different distributional spaces into a unified space for tokenization.

### Cross-domain Recommendation

We choose the current SOTA cross-domain model LLM4CDSR [liu2025bridge] as our baseline, which leverages LLMs to bridge the domain gap with item semantic embeddings and hierarchical user profiling. Besides, RPG is also included to demonstrate the effectiveness of Tlow when tokenizing items from different domains. For the implementation of RPG and Tlow, we directly use the mixed item sequences merged from two domains for model training.

The results in Table [\[tab:cross-domain\]](#tab:cross-domain){reference-type="ref" reference="tab:cross-domain"} demonstrates the significant improvement of Tlow over both LLM4CDSR and RPG. It is effective for two reasons: first, tokenizing items to create a shared vocabulary of token IDs and training their embeddings naturally bridges the cross-domain gap. Second, Tlow's ability to transform embedding distributions is highly effective for improving recommendations across different domains.

### Multi-modal Recommendation

We chose the current SOTA multi-modal model HM4SR [zhang2025hierarchical] as our baseline, which leverages interactive and temporal mixture of experts to capture user dynamic interests. Since HM4SR utilizes a large amount of additional side-information (including interaction timestamp, item category, semantic embeddings as additional input), we replace the ID embeddings in HM4SR with the token embeddings $\mathbf{e}$ generated by Tlow and RPG to directly compare the effectiveness of tokenization.

We conduct experiments on the "Sports" dataset and generate additional image embeddings using the advanced CLIP model `OpenCLIP ViT-H/14` [radford2021learning], where the image is downloaded from product URLs of each item. The tokenization on text and image embeddings are performed independently, and both token IDs are merged as final token IDs. The results in Table [\[tab:multi-modal\]](#tab:multi-modal){reference-type="ref" reference="tab:multi-modal"} show that RPG's tokenization brings limited and inconsistent gains over HM4SR in this setting with combined text-image distributions (*e.g.*, it ties HM4SR on R@5 and underperforms on N@5 and N@10). In contrast, Tlow consistently improves over both baselines on all four metrics after performing the distribution transformation, although the absolute margin over HM4SR (*e.g.*, R@10 from 0.0469 to 0.0521) is moderate in this single-domain multi-modal setting; we expect larger gains with richer or more heterogeneous modalities.

## Cold-Start Recommendation {#subsec:coldstart}

Focusing on item semantics, tokenization-based models inherently have an advantage in cold-start recommendation. Therefore, we further investigate whether Tlow's tokenization can enhance recommendation performance in cold-start scenarios. We conduct our validation from both user and item perspectives. Specifically, users are grouped by their number of historical interactions (interaction depth), while items in the test set are grouped by their frequency in the training set (popularity). We then evaluate the recommendation performance for these different groups on the largest "CDs" dataset.

Figure [3](#fig:cold){reference-type="ref" reference="fig:cold"} shows the performance comparison between Tlow and RPG, where Tlow performs significantly better across all the groups. It indicates that due to Tlow's ability to transform any embeddings (including long-tail ones) into a standard normal distribution, its tokenization on items across all popularity levels is more comprehensive. This further leads to more accurate behavioral modeling for users with varying interaction depths.

<figure id="fig:cold" data-latex-placement="!t">
<p><embed src="figs/user_group_ndcg10.pdf" style="width:49.0%" /> <embed src="figs/item_group_ndcg10.pdf" style="width:49.0%" /></p>
<figcaption>Performance comparison under different user and item groups.</figcaption>
</figure>

## Online Experiments

### Online Setup

We verify Tlow's online performance on China's largest social media platform WeChat, in the picture recommendation scenario involving image-text multi-modal features, comparing sequential models that use Tlow's tokenized embeddings $\mathbf{e}$ against those using randomly assigned item-ID embeddings. We construct users' behavior sequences of length 500 with their recently clicked items, and feed the sequence of item embeddings into a 12-layer Transformer decoder to predict the user's interaction tendency toward the next item. Both sequential models are integrated as retrieval pathways in addition to the primary DSSM-based real-time retrieval method, and the online serving scheme is shown in Figure [4](#fig:ind){reference-type="ref" reference="fig:ind"}. During the online serving phase, user embeddings and item embeddings are stored in dedicated embedding servers. Upon user access, the corresponding user embedding is retrieved via a real-time lookup operation, and candidate pictures with the highest similarity scores are then dynamically identified by the Similarity Server [faiss2024] to construct the retrieval results. We conduct both single-domain and cross-domain online experiments:

- **Single-domain**: Only users' clicked pictures are used to construct behavior sequences for model training.

- **Cross-domain**: Both users' clicked pictures and articles are mixed to construct behavior sequences for model training. This is to verify the effectiveness of Tlow's tokenization in cross-domain scenarios.

### Training and Inference

In the stage of training Tlow, we find that the model converges after training on embeddings of approximately 1 million items (pictures and articles). Then Tlow can generate token IDs for other unseen items by performing semantic tokenization. As a result, the training time of Tlow is negligible, and the inference efficiency is such that tokenization for tens of millions of newly published items per day can be completed in just a few minutes on a single GPU. In the deployment, we set the number of codebooks $C = 16$ and codebook size $S = 256$. Therefore, the number of token embeddings that the Tlow-based sequential model needs to learn is only $C \times S = 4096$, far fewer than the tens of millions of item embeddings in the baseline model. The Tlow-based sequential model is initialized with all parameters of the baseline model except the item-ID embeddings. Before being deployed for online A/B test, both models are trained for two weeks on identical datasets with more than 70 and 200 million interaction records per day in single-domain and cross-domain scenarios, respectively.

### Online Performance

After deploying the aforementioned Tlow-based and ID-based models as supplemental retrieval pathways, we evaluate the conversion efficacy of both pathways across the entire picture corpus and specifically on cold-start pictures exposed on the same day as publication. The following metrics are reported:

- CTR (Click-Through Rate) measures the click-through rate of items exposed via this specific retrieval pathway.

- UCTR (User Click-Through Rate) averages all the users' click-through rate of items exposed via this pathway.

Results are shown in Table [\[tab:online\]](#tab:online){reference-type="ref" reference="tab:online"}. Due to privacy considerations, we report only the relative difference for all metric comparisons between the models. As we can see, the sequential model employing Tlow's tokenization demonstrates $4.79\%$ and $6.23\%$ higher CTR compared to the one using random IDs in single-domain and cross-domain scenarios, respectively. Furthermore, we observe a more substantial improvement of $10.32\%$ and $7.20\%$ in UCTR, indicating its effectiveness in retrieving potentially relevant content to a broader user base. These findings validate Tlow's powerful capabilities on multi-modal and cross-domain embedding transformation in large-scale industrial recommender systems. To further validate Tlow's effectiveness on cold-start recommendations, we perform evaluations exclusively on newly published pictures each day. The results reveal that the advantages of Tlow become markedly more pronounced when evaluated solely on these cold-start pictures, since random ID embeddings require extensive user interaction data for training, whereas Tlow utilizes inherent semantic features available immediately upon a picture's publication.

<figure id="fig:ind" data-latex-placement="!t">
<embed src="figs/kdd26-ind.pdf" style="width:92.0%" />
<figcaption>Online serving of Tlow’s tokenization.</figcaption>
</figure>

Beyond pathway comparisons, core online metrics from A/B testing also improve significantly: in the single-domain scenario, 24-hour overall and newly-published picture CTR increase by $0.78\%$ and $1.94\%$, respectively; in the cross-domain scenario, per-capita picture CTR improves by $1.05\%$, accompanied by a $1.15\%$ decrease in top-tier accounts' exposure share, indicating that Tlow substantially benefits long-tail picture exposure.

# Related Work

## ID-based Recommendation

ID-based recommendation originates from collaborative filtering, evolving from matrix factorization [koren2009matrix] to GNN-based models [wang2019neural]. For sequential recommendation, various architectures have been explored, including Markov Chains [rendle2010factorizing], RNNs and CNNs [tang2018personalized; @hidasi2015session; @xu2019recurrent; @yan2019cosrec], and self-attention mechanisms [zhou2018deep; @kang2018self; @zhang2025hierarchical]. Multi-modal information such as text and images has also been incorporated to enrich item representations [zhang2025hierarchical; @tao2020mgat].

## Tokenization-based Recommendation

TIGER [rajput2023recommender] pioneers the use of RQ-VAE to tokenize item semantic embeddings, followed by works that introduce alignment strategies to enhance tokenization quality [wang2024learnable; @liu2024generative; @wang2024eager]. However, the hierarchical nature of RQ-VAE leads to low decoding efficiency due to codebook correlations. To enable parallel decoding, PQ-based independent tokenization methods have been proposed [hou2023learning; @hou2025generating], while parameter-free tokenizers based on heuristic algorithms remain limited in performance [hua2023index; @petrov2023generative; @si2024generative]. Despite this progress, existing independent tokenizers still face challenges from non-independent embedding dimensions and complex embedding distributions, which motivates our flow-based approach.

# Conclusion

We propose Tlow, a flow-based item tokenizer that transforms semantic embeddings into a standard normal distribution space, achieving dimensional independence and distributional simplicity for more accurate independent tokenization. Tlow significantly improves recommendation performance across general, cross-domain, multi-modal, and cold-start scenarios in both offline and online experiments.

This work is supported by the National Natural Science Foundation of China under U24B20180.

[^1]: A typical user post consists of a few pictures and a brief caption.
