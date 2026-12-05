# Introduction

!Top: Given a vector ${\boldsymbol{x}}$, RQ iteratively quantizes the residuals of previous quantization steps, using a single codebook ${\boldsymbol{C}}^m$ for each step $m=1,\dots,M$. [QINCo extends RQ by using data-dependent codebooks that are implicitly parameterized via a neural network $f_{\theta_m}$ that takes as input a base-codebook $\bar{{\boldsymbol{C}}}^m$ and partial reconstruction $\hat{{\boldsymbol{x}}}^m$ of the data vector ${\boldsymbol{x}}$. Bottom: Toy data example with $M\!=\!2$ quantization steps, each with $K\!=\!2$ centroids. In RQ, codebook centroids in the $2^{\text{nd}}$ level are independent of the $1^{\text{st}}$ level centroids, while QINCo adapts $2^{\text{nd}}$ level centroids to the residuals, reducing the mean-squared-error (MSE) by 35%. ](figs/architecture.pdf){#fig:architecture width="\\linewidth"}

Vector embedding is a core component of many machine learning systems for tasks such as analysis, recognition, search, matching, and others. Part of the utility of vector embeddings is their adaptivity to different data modalities, such as text [schwenk2017learning; @devlin2018bert; @izacard2021contriever] and images [radford21clip; @pizzi2022self; @ypsilantis2023towards]. In similarity search and recommender systems [paterek2007improving], representing entities as vectors is efficient as it enables simple vector comparison. Many techniques and libraries have, nowadays, been developed to search through large collections of embedding vectors [malkov2018hnsw; @guo2020accelerating; @Morozov2019UnsupervisedSearch; @douze2024faiss].

Vector embeddings can be extracted in different ways, *e.g*.. by taking the feature representation of a deep learning model. After extraction, embeddings are typically compressed into fixed-length codes to improve efficiency for storage, transmission, and search. However, a fundamental trade-off exists, where shorter codes introduces higher distortion [cover91eit], measured as the difference between the initial vector and its decoded approximation. In our work we focus on this vector compression process, and consider the data embedding approach itself as fixed.

A widespread technique to compress embeddings is vector quantization (VQ) [gray1984vector], which consists of representing each vector with a nearby "prototype" vector. Effective quantizers adapt to the data distribution by learning a codebook of centroids from a representative set of training vectors. The number of distinct centroids grows exponentially with the code size. The k-means VQ algorithm represents all centroids of the codebook explicitly. It tends to be near-optimal, but it does not scale to codes larger than a few bytes because of this exponential growth. Multi-codebook quantization (MCQ) represents centroids as combinations of several codebook entries to avoid the exponential growth. Seminal MCQ techniques ---such as product quantization (PQ), residual quantization (RQ), and additive quantization (AQ)--- are based on clustering and linear algebra techniques [jegou2010product; @chen2010approximate; @babenko2014additive; @martinez2016revisiting; @{martinez2018lsq++}], while more recent approaches rely on deep neural networks [yu2018product; @liu2018deep; @Morozov2019UnsupervisedSearch; @wang2022contrastive; @Niu2023ResidualSearch].

Conventional RQ [chen2010approximate], being a special case of AQ, iteratively quantizes the residual between the original vector and its reconstruction from the previous quantization steps. Standard RQ methods use a fixed codebook for each quantization step. This is sub-optimal, as the data distribution for the residuals is dependent on previous steps. To address this, we propose a neural variant of RQ. Our method adapts the codebooks at each quantization step using a neural network, leading to large reductions in error rates for the final compressed vectors. We call our method QINCo for **Q**uantization with **I**mplicit **N**eural **Co**debooks. [1](#fig:architecture){reference-type="ref+Label" reference="fig:architecture"} shows the conceptual difference between RQ and QINCo.

In contrast to earlier neural MCQ methods [Morozov2019UnsupervisedSearch; @Zhu2023RevisitingQuantization], QINCo transforms the codebook vectors, rather than the vectors to be quantized. The similarity of QINCo to a standard RQ enables combining it with inverted file indexes (IVF) [jegou2010product] and re-ranking techniques for fast approximate decoding, making QINCo, as well, suitable for highly accurate large-scale similarity search. Our contributions are as follows:

- We introduce QINCo, a neural residual vector quantizer that --- instead of using fixed codebooks --- adapts quantization vectors to the distribution of residuals. It is stable to train and has few hyperparameters.

- QINCo sets state-of-the-art performance for vector compression on multiple datasets and rates, and thanks to its compatibility with fast approximate search techniques, it also beats state-of-the-art similarity search performance for high recall operating points.

- QINCo codes can be decoded from the most to the least significant byte, with prefix codes yielding accuracy on par with codes specifically trained for that code length, making QINCo an effective multi-rate codec.

Code can be found at <https://github.com/facebookresearch/QINCo>.

# Related Work {#sec:related}

**Vector quantization.** A vector quantizer maps a vector ${\boldsymbol{x}}\in \mathbb{R}^D$ to a vector taken from a finite set of size $K$ [gray1984vector]. This set is called the codebook, and each codebook entry is referred to as "centroid", or "codeword". The objective is to minimize the distortion between ${\boldsymbol{x}}$ and its quantization. Lloyd's algorithm, a.k.a. k-means, produces a set of codewords, leading to codes of size $\lceil \log_2(K)\rceil$ bits. K-means, however, only scales well up to a few million centroids, resulting in code lengths in the order of 20 bits, which is too coarse for many applications.

**Multi-codebook quantization.** To scale beyond the inherent limitations of k-means, MCQ uses *several* k-means quantizers, for which various approaches exist. PQ slices vectors into sub-vectors that are quantized independently [jegou2010product]. AQ, on the other hand, represents each vector as a sum of multiple codebook entries [babenko2014additive; @martinez2016revisiting; @{martinez2018lsq++}], and RQ progressively quantizes residuals [chen2010approximate]. We build upon RQ, using neural networks to improve its accuracy by adapting codebooks to residual distributions.

**Neural quantization.** Neural quantization has been explored to learn discrete data representations, which can be used in discrete sequence models for the generation of images [VandenOordDeepMind; @esser2021taming; @Lee_2022_CVPR; @chang22cvpr] and audio [copet2023simple]. Instead, in this work we focus on discrete representation learning for the purpose of compression and retrieval. Previous works have combined existing MCQ approaches, *e.g*.. PQ, with neural encoders for improving compression and/or retrieval of specific data modalities, like images [Agustsson2017; @liu2018deep; @yu2018product; @klein2019end; @jang2021self; @wang2022contrastive; @El-Nouby2022], audio [defossez2023high; @kumar2023high] and graph networks [he2023semisupervised]. Improvements in these works typically arise from adjustments in the learning objective or improving the optimization of MCQ using regularizers or relaxations, while not fundamentally changing the MCQ procedure itself. On the contrary, in this work, we focus on a fundamental new approach for MCQ, while assuming data embeddings are readily available and fixed.

Most similar to our work are UNQ [Morozov2019UnsupervisedSearch] and DeepQ [Zhu2023RevisitingQuantization], who also focus on improving MCQ for already-embedded vectors, using neural networks. Both models include a trainable data transformation that precedes the non-differentiable quantization step and, therefore, model the selected quantization vector as a sample from a categorical distribution, for which gradient estimators exist. DeepQ leverages the REINFORCE estimator [glynn1990likelihood; @williams1992simple] with additional control variates to reduce its variance, and UNQ uses the straight-through-Gumbel-Softmax estimator [Jang2017; @Maddison2017] with carefully initialized and trainable Boltzmann temperatures [huijben2022review]. Both models use the nearest centroids, rather than a sampled centroid, for encoding after training. Opposed to UNQ and DeepQ, QINCo transforms the codebooks, rather than the data to be quantized, and thus encodes in the data space directly without leveraging a trainable transformation before quantization. This omits the need for gradient estimation. Moreover, it prevents posterior collapse after which all transformed embeddings are projected on the same centroid, something that requires additional regularization in training of UNQ and DeepQ.

**Re-ranking.** It is common practice to accelerate large-scale nearest neighbor search with approximation techniques that rely on a cheap distance measure to select a "shortlist" of nearest neighbors, which are subsequently re-ordered using a more accurate measure. This re-ordering can, *e.g*.., be done using a finer quantizer [jegou2011searching] ---or in the limit without quantizer [guo2020accelerating]--- compared to the one used for creating the shortlist. It is also possible to *re-interpret* the same codes with a more complex decoding procedure. For example, polysemous codes [douze2016polysemous] can be compared both as binary codes with Hamming distances, similar to [he2013kmeanshashing], and as PQ codes. UNQ [Morozov2019UnsupervisedSearch] uses a fast AQ for search and re-ranks with a slower decoding network. It has also been shown that in some cases, given a codec, it is possible to train a neural decoder that improves the accuracy [Amara2022NearestPerspective], and use the trained decoder to re-rank the shortlist. To enable fast search with QINCo, we also create a shortlist for re-ranking with a less accurate but faster linear decoder for which ---given the QINCo encoder--- a closed-form solution is available in the least-squared sense [babenko2014additive]. On top of the approximate decoding, an inverted file structure (IVF) can direct the search on a small subset of database vectors. UNQ was extended in this way by @noh2023disentangled. We show that the IVF structure integrates naturally with QINCo.

**Other connections.** In our work a network is used to dynamically parameterize residual quantization codebooks. This is related to weight generating networks, see *e.g*..[ma2020weightnet], and in a more remote manner to approaches that use one network to perform gradient-based updates of another network, see *e.g*..[andrychowicz16nips].

# RQ with Implicit Neural Codebooks {#sec:method}

We first briefly review RQ to set some notation; for more details see, *e.g*.., @chen2010approximate. We use ${\boldsymbol{x}}\in \mathbb{R}^D$ to denote vectors we aim to quantize using $M$ codebooks of $K$ elements each. Let $\hat{{\boldsymbol{x}}}^m$ for $m=1,\dots, M$ be the reconstruction of ${\boldsymbol{x}}$ based on the first $m-1$ quantization steps, with $\hat{{\boldsymbol{x}}}^1:=\mathbf{0}$. For each step $m$, RQ learns a codebook ${\boldsymbol{C}}^m\in\mathbb{R}^{D\times K}$ to quantize the residuals ${\boldsymbol{r}}^m={\boldsymbol{x}}-\hat{{\boldsymbol{x}}}^m$. We denote the centroids in the columns of ${\boldsymbol{C}}^m$ as ${\boldsymbol{c}}^m_k$ for $k=1,\dots,K$. To encode ${\boldsymbol{x}}$, at each step the selected centroid is ${\boldsymbol{c}}^m_{i^m}$, where $i^m={\arg\min}_{k=1,\dots,K} \left\lVert{\boldsymbol{r}}^m - {\boldsymbol{c}}_k^m\right\rVert^2_2$. The $M$ quantization indices ${\boldsymbol{i}}=(i^1,\dots,i^M)$ are finally stored to represent ${\boldsymbol{x}}$ using $M\lceil\log_2(K)\rceil$ bits. To decode ${\boldsymbol{i}}$, the corresponding codebook elements are summed to obtain the approximation $\hat{{\boldsymbol{x}}} = \sum_{m=1}^M {\boldsymbol{c}}^m_{i^m}$.

## Implicit neural codebooks

At each step of the previously-described RQ scheme, all residuals are quantized with a single step-dependent codebook ${\boldsymbol{C}}^m$. This is sub-optimal, as in general the distribution of residuals differs across quantization cells. In theory, one could improve upon RQ by using a different specialized codebook for each hierarchical Voronoi cell. In practice, however, as the number of hierarchical Voronoi cells grows exponentially with the number of quantization steps $M$, training and storing such local codebooks is feasible only for very shallow RQs. For example, for short 4-byte codes with $M\!=\!4$ and $K\!=\!256$ we already obtain over four billion centroids. Since training *explicit* specialized codebooks is infeasible, we instead make these codebooks *implicit*: they are generated by a neural network. The trainable parameters are not the codebooks themselves, but included in the neural network that generates them.

For each quantization step $m$ we train a neural network $f_{\theta_m}$ that produces specialized codebook ${\boldsymbol{C}}^m$ for the residuals ${\boldsymbol{r}}^m$ in the corresponding hierarchical Voronoi cell. We condition $f_{\theta_m}$ upon the reconstruction so far $\hat{{\boldsymbol{x}}}^m$, and a base codebook $\bar{{\boldsymbol{C}}}^m$, and use it for improving the $K$ vectors in the $m^{\text{th}}$ codebook in parallel: ${\boldsymbol{c}}_k^m=f_{\theta_m}(\hat{{\boldsymbol{x}}}^m,\bar{{\boldsymbol{c}}}_k^m)$. Base codebooks $\bar{{\boldsymbol{C}}} = 
(\bar{{\boldsymbol{C}}}^1,\dots,\bar{{\boldsymbol{C}}}^M)$ are initialized using a pre-trained conventional RQ, and $f_{\theta_m}$ contains residual connections [he16cvpr] that let the base codebook pass-through, while allowing trainable multi-layer perceptrons (MLPs) to modulate the codebook. This architecture prevents spending many training cycles to achieve RQ baseline performance. The base codebooks are made trainable parameters themselves as well, so that $\bar{{\boldsymbol{C}}}^m \subset \theta_m$. See [1](#fig:architecture){reference-type="ref+label" reference="fig:architecture"} for an overview of QINCo and its relation to RQ.

More precisely, for all $K$ centroids in the $m^{\text{th}}$ codebook, $f_{\theta_m}$ first projects the concatenation of $\bar{{\boldsymbol{c}}}_k^m$ and $\hat{{\boldsymbol{x}}}^m$ using an affine transformation: $\mathbb{R}^{2D} \rightarrow \mathbb{R}^D$, after which $L$ residual blocks are used, each containing a residual connection that sums the input to the output of an MLP with two linear layers (ReLU-activated in between): $\mathbb{R}^D\rightarrow\mathbb{R}^h\rightarrow\mathbb{R}^D$. Since $\hat{{\boldsymbol{x}}}^1=\mathbf{0}$ by construction, it does not provide useful context for conditioning, so we simply set $f_{\theta_1}$ to identity, resulting in ${\boldsymbol{C}}^1 = \bar{{\boldsymbol{C}}}^1$. Therefore, the number of trainable parameters $|\theta| = \sum_{m}|\theta_m
|$ in QINCo equals: 
$$
|\theta| = M\underbrace{KD}_{\bar{{\boldsymbol{C}}}^m} + (M-1)\big[\underbrace{\big(2D^2+D\big)}_{\text{concat. block}} + \underbrace{2LDh}_{\text{residual-MLPs}}\big].
$$

## Encoding, decoding and training

Encoding a vector into a sequence of quantization indices proceeds as in conventional RQ encoding, with the only difference that QINCo constructs the $m^{\text{th}}$ codebook via $f_{\theta_m}$, instead of using a fixed codebook per step.

As for decoding, unlike conventional RQ, QINCo follows a sequential process, as codebook-generating network $f_{\theta_m}$ requires partial reconstruction $\hat{{\boldsymbol{x}}}^m$. Given code ${\boldsymbol{i}}$, for each quantization step $m=1,\dots,M$ reconstruction follows: $\hat{{\boldsymbol{x}}}^{m+1} \leftarrow \hat{{\boldsymbol{x}}}^m + f_{\theta_m}(\hat{{\boldsymbol{x}}}^m,\bar{{\boldsymbol{c}}}_{i^m}^m)$, with $\hat{{\boldsymbol{x}}} := \hat{{\boldsymbol{x}}}^{M+1}$ being the final reconstruction.

To train parameters $\theta=(\theta_1,\dots,\theta_M)$ we perform stochastic gradient decent to minimize the mean-squared-error (MSE) between each residual and the selected centroid. For each quantization step, we optimize the following elementary training objective, defined per data point as: 
$$
\mathcal{L}^m (\theta) = %
    \min_{k=1,\dots,K} \left\lVert{\boldsymbol{r}}^m - f_{\theta_m}(\hat{{\boldsymbol{x}}}^m,\bar{{\boldsymbol{c}}}_k^m)\right\rVert^2_2.
    %
$$
 Note that both ${\boldsymbol{r}}^m$ and $\hat{{\boldsymbol{x}}}^m$ implicitly depend on parameters $(\theta_1,\ldots,\theta_{m-1})$. Therefore, gradients from later quantization steps propagate back to earlier ones as well. Combining this loss for all $M$ steps yields the final loss: 
$$
\mathcal{L}_\textrm{\text{QINCo}}(\theta) =  
    %
   %
   \sum_{m=1}^M \mathcal{L}^m (\theta).
    %
\vspace{-0.1cm}
$$

# Large-scale Search with QINCo {#sec:search}

For nearest-neighbor search in billion-scale datasets it is prohibitive to exhaustively decompress all vectors with QINCo, and compute distances between the query and the decompressed vectors. The resemblance of QINCo to conventional MCQ enables the use of existing methods to speed up similarity search. To this end, we introduce a fast search pipeline, referred to as IVF-QINCo, that includes IVF ([4.1](#sec:ivfqinco){reference-type="ref+label" reference="sec:ivfqinco"}), approximate decoding (see [4.2](#sec:LSdecoder){reference-type="ref+label" reference="sec:LSdecoder"}), and re-ranking with the QINCo decoder. This pipeline gradually refines the search, and concentrates compute on the most promising database vectors.

## Inverted file index (IVF) {#sec:ivfqinco}

A common technique in large-scale search consists of partitioning the database in ${K_\mathrm{IVF}}$ buckets using k-means, and maintaining for each bucket a list of assigned vectors [jegou2010product]. Given a query, only data in the ${P_\mathrm{IVF}}\ll {K_\mathrm{IVF}}$ buckets corresponding to the ${P_\mathrm{IVF}}$ centroids closest to the query are accessed to speed up search. In addition, since a database vector is assigned to a bucket, this means that the nearest centroid is the bucket centroid. This prior is used to make the codec more accurate [noh2023disentangled]. IVF integrates naturally with QINCo: each database vector is assigned to one IVF bucket $i^{\mathrm{IVF}}$, and that bucket's centroid is then used as the first estimate $\hat{{\boldsymbol{x}}}^1={\boldsymbol{c}}_{i^{\mathrm{IVF}}}$ (instead of $\mathbf{0}$) of the QINCo code. Thus, in contrast to vanilla QINCo, the first codebook $\bar{{\boldsymbol{C}}}^1$ is not fixed but generated by (non-identity) $f_{\theta_1}$. The subsequent QINCo coding steps remain the same.

## Approximate decoding {#sec:LSdecoder}

Searching with IVF reduces the number of distance computations by a factor ${K_\mathrm{IVF}}/ {P_\mathrm{IVF}}$. However, compared to PQ and RQ, this does not result in competitive search times when combined with QINCo. This is because PQ and RQ, in addition to being cheaper to decode, can benefit from pre-computation of inner products between the query and all codebook elements. Distance computation between the query and a compressed database vector then reduces to summing $M$ pre-computed dot-products per database vector, which amounts to $M$ look-ups and additions [jegou2010product]. Note that, for RQ, when using $\ell_2$ distances instead of dot-products for search, the norm of the vectors must also be stored [babenko2014additive].

QINCo codebooks are not fixed, so this speed-up by table look-ups can not be applied directly. However, it is possible to fit an additive decoder with fixed and explicit codebooks per quantization level, using codes from the QINCo encoder. This returns approximate distances that can be used to create a short-list of database vectors for which the more accurate QINCo decoder is applied. More precisely, let ${\boldsymbol{G}}=({\boldsymbol{G}}^1,\dots,{\boldsymbol{G}}^M)$ denote a set of $M$ explicit codebooks, and let ${\boldsymbol{g}}^m_k \in \mathbb{R}^D$ denote the $k^{\text{th}}$ element in the $m^{\text{th}}$ codebook. The MSE, defined per data point ${\boldsymbol{x}}$, yields: 
$$
\mathcal{L}_\mathrm{MSE} ({\boldsymbol{G}}) = ||{\boldsymbol{x}}- \sum_{m=1}^M {\boldsymbol{g}}^m_{i^m} ||_2^2  ,
\vspace{-0.05cm}
$$
 where $\sum_{m=1}^M {\boldsymbol{g}}^m_{i^m}$ is the reconstruction of ${\boldsymbol{x}}$ using code ${\boldsymbol{i}}$ from the QINCo encoder. This optimization can be solved in closed form [babenko2014additive]. We refer to this approximate decoder as "AQ decoder".

## Implementation

We implement IVF-QINCo in Faiss [douze2024faiss], starting from a standard IVF index with AQ encoding. For each query, we use HNSW [malkov2018hnsw] to search the ${P_\mathrm{IVF}}$ nearest centroids [baranchuk2018revisiting] and do compressed-domain distance computations in the corresponding inverted lists (note that, similar to RQ, this requires one additional byte per vector to encode the norms). We retrieve the top-$n_\mathrm{short}$ nearest vectors with approximate distances from the AQ decoder. Then we run QINCo decoding on the shortlist to compute the final results. See [7.1](#app:ivfimplem){reference-type="ref+label" reference="app:ivfimplem"} for more implementation details.

# Experiments {#sec:experiments}

## Experimental setup

**Datasets and metrics.** We leverage datasets that vary in dimensionality ($D$) and modality: Deep1B ($D$=96) [babenko2016efficient] and BigANN ($D$=128) [jegou2011searching] are widely-used benchmark datasets for VQ and similarity search that contain CNN image embeddings and SIFT descriptors, respectively. Facebook SimSearchNet++ (FB-ssnpp; $D$=256) [simhadri2022results] contains image embeddings intended for image copy detection that were generated using the SSCD model [pizzi2022self] for a challenge on approximate nearest neighbor search. It is considered challenging for indexing, as the vectors are spread far apart. SIFT1M ($D$=128) [jegou2010product] is a smaller-scale dataset of SIFT descriptors used for vector search benchmarks. For all datasets, we use available data splits that include a database, a set of queries and a training set, and we hold out a set of 10k vectors from the original training set for validation, except for the smaller SIFT1M dataset for which we use 5k of the 100k vectors as validations vectors. Lastly, we introduce a new *Contriever* dataset that consists of 21M 100-token text passages extracted from Wikipedia, embedded ($D$=768) using the Contriever model [izacard2021contriever]. This model is a BERT architecture [devlin2018bert] fine-tuned specifically for text retrieval. We randomly split the embeddings in 1M database vectors, 10k queries, and 20M training vectors, of which we use 10k as a hold-out validation set.

We report compression performance using MSE on 1M database vectors. To evaluate search performance we additionally report the nearest-neighbor recall percentages at ranks 1, 10 and 100 using 10k non-compressed queries and 1M or 1B compressed database vectors. For resource consumption we focus on parameter counts: since QINCo contains essentially linear layers, the decoding time is proportional to this count, making it a good proxy for run time.

**Baselines.** We compare QINCo to widely-adopted baselines OPQ [ge2013optimized], RQ [chen2010approximate], and LSQ [{martinez2018lsq++}], for which we use implementations in the Faiss library with default settings[douze2024faiss]. We also compare to state-of-the-art neural baselines UNQ [Morozov2019UnsupervisedSearch], RVPQ [Niu2023ResidualSearch], and DeepQ [Zhu2023RevisitingQuantization]. RVPQ slices vectors into chunks like PQ and subsequently performs RQ separately in each block rather than using a single quantizer per block. For UNQ, RVPQ and DeepQ we quote performance from the original papers. For UNQ we also reproduced results using the author's public code, and run additional experiments, see [7.2](#app:experiments_with_UNQ){reference-type="ref+label" reference="app:experiments_with_UNQ"} for more details.

[]{#tab:best_db1Mresults label="tab:best_db1Mresults"}

**Training details.** We train models on 500k or 10M vectors (except for SIFT1M, that contains only 95k training vectors), and perform early stopping based on the validation loss. During training, all data is normalized by dividing the vector components by their maximum absolute value in the training set. [7.3](#app:training_details){reference-type="ref+Label" reference="app:training_details"} provides additional training details.

The number of trainable parameters in QINCo scales linearly with the number of residual blocks $L$ and the hidden dimension $h$ of the residual-MLPs. Preliminary experiments showed that the performance gain of increasing either $L$ or $h$ by the same factor, was very similar, see [8.1](#app:L_vs_h){reference-type="ref+label" reference="app:L_vs_h"}. Therefore, to vary the capacity of QINCo, we varied the number of residual blocks $L$, and fixed the hidden dimension to $h=256$. For most experiments we use $M\in\{8,16\}$ quantization levels and vocabulary size $K=256$, which we denote as "8 bytes" and "16 bytes" encoding.

[]{#tab:T100k_db1Mresults label="tab:T100k_db1Mresults"}

## Quantization performance {#sec:results}

In [\[tab:best_db1Mresults\]](#tab:best_db1Mresults){reference-type="ref+label" reference="tab:best_db1Mresults"} we compare QINCo against the baselines on four datasets. For Contriever we report QINCo with $L\!=\!12$, for the other datasets we report $L\!=\!16$. QINCo outperforms all baselines on all datasets with large margins. On BigANN for example, QINCo reduces the MSE by 26% and 44% for 8 and 16 bytes encodings respectively, and search recall (R@1) is improved by more than 10 points for both encodings. In general we find that QINCo optimally uses all codewords without explicitly enforcing this using regularization during training, see [8.2](#app:entropy){reference-type="ref+label" reference="app:entropy"}. Note that the methods that we compare have different numbers of parameters and training set sizes, and also vary in encoding and decoding speed. These factors are analyzed in [\[sec:search_exp,sec:additional_analyzes\]](#sec:search_exp,sec:additional_analyzes){reference-type="ref+Label" reference="sec:search_exp,sec:additional_analyzes"}.

To compare to reported results for DeepQ [Zhu2023RevisitingQuantization] and RVPQ [Niu2023ResidualSearch], we train a smaller QINCo($L\!=\!4$) on 100k vectors for Deep1B and 95k vectors for SIFT1M. [\[tab:T100k_db1Mresults\]](#tab:T100k_db1Mresults){reference-type="ref+Label" reference="tab:T100k_db1Mresults"} shows that QINCo substantially outperforms these methods as well on both datasets.

[2](#fig:MSE_perM){reference-type="ref+Label" reference="fig:MSE_perM"} shows that QINCo gains accuracy with respect to the base RQ in all quantization steps, but the relative improvement is larger in the deeper ones. An explanation is that for deeper quantization steps, the residual distributions tend to become more heterogeneous across cells, so specialized codebooks predicted by QINCo become more useful.

## Search performance {#sec:search_exp}

! MSE (mean $\pm$ std. dev.) on BigANN1M across 16 quantization steps before training of [QINCo($L\!=\!16$), and after training on 10M samples. ](figs/MSE_perM.pdf){#fig:MSE_perM width="1.\\columnwidth"}

[]{#tab:complexity label="tab:complexity"}

In [\[tab:complexity\]](#tab:complexity){reference-type="ref+label" reference="tab:complexity"} we report the complexity and corresponding encoding/decoding times of QINCo and baselines. All timings are performed on 32 threads of a 2.2 GHz E5-2698 CPU with appropriate batch sizes. In particular for encoding, QINCo is slower than the competing methods both in terms of complexity and timings. Given the encoding complexity of QINCo on CPU, we run encoding on GPU for all QINCo experiments not related to timing. The encoding time for the same QINCo model on a Tesla V100 GPU is 28.4 $\mu$s per vector.

Since the search speed depends on the decoding speed of the model, we experiment with approximate decoding for QINCo, as described in [4.2](#sec:LSdecoder){reference-type="ref+label" reference="sec:LSdecoder"}. For each query we fetch $n_\mathrm{short}$ results using the approximate AQ decoding and do a full QINCo decoding on these to produce the final search results. [1](#tab:reranking){reference-type="ref+Label" reference="tab:reranking"} shows that the R@1 accuracy of the approximate AQ decoding is low compared to decoding with QINCo(and compared to RQ). However, re-ranking the top-1000 results (*i.e*.., 0.1% of the database) of the AQ decoder with QINCo brings the recall within 0.3% of exhaustive QINCo decoding.

+-------------------------+--------------------+--------------------+
|                         | **BigANN1M**       | **Deep1M**         |
+:========================+:=======:+:========:+:=======:+:========:+
| 2-3(lr)4-5              | 8 bytes | 16 bytes | 8 bytes | 16 bytes |
+-------------------------+---------+----------+---------+----------+
| AQ                      | 12.7    | 15.6     | 11.9    | 17.6     |
+-------------------------+---------+----------+---------+----------+
| $n_\mathrm{short}=10$   | 30.5    | 43.1     | 25.3    | 40.3     |
+-------------------------+---------+----------+---------+----------+
| $n_\mathrm{short}=100$  | 38.9    | 62.8     | 30.3    | 53.0     |
+-------------------------+---------+----------+---------+----------+
| $n_\mathrm{short}=1000$ | 40.1    | 67.2     | 31.2    | 54.9     |
+-------------------------+---------+----------+---------+----------+
| QINCo     | 40.2    | 67.5     | 31.1    | 55.0     |
+-------------------------+---------+----------+---------+----------+

: Search accuracy (R@1) using the approximate AQ decoder only (row 1), AQ in combination with QINCo(with $L\!=\!2$) to re-rank a shortlist of size $n_\mathrm{short}$ obtained using the AQ decoder (rows 2, 3, 4), and QINCo to decode the full database (row 5). {#tab:reranking}

[]{#tab:reranking label="tab:reranking"}

Only using approximate decoding to create a shortlist does not yield competitive search speeds yet. As such, we experiment with IVF-QINCo on billion-scale datasets, which combines AQ approximate decoding with IVF (see [4](#sec:search){reference-type="ref+label" reference="sec:search"}). We use IVF-QINCo with ${K_\mathrm{IVF}}$=$10^6$ buckets. In terms of pure encoding (*i.e*.. without AQ decoding), IVF-QINCo already improves the MSE of regular QINCo thanks to the large IVF quantizer, see [2](#tab:qinco_vs_ivfqinco){reference-type="ref+label" reference="tab:qinco_vs_ivfqinco"}.

                  **8 bytes**        **16 bytes**
  ----------- ------------------- -------------------
  QINCo        $1.24\times 10^4$   $3.77\times 10^3$
  IVF-QINCo    $0.78\times 10^4$   $2.74\times 10^3$

  :  MSE of QINCo and IVF-QINCo for 8- and 16-byte codes on BigANN1M for $L\!=\!4$. {#tab:qinco_vs_ivfqinco}

[]{#tab:qinco_vs_ivfqinco label="tab:qinco_vs_ivfqinco"}

! Speed-accuracy trade-off in terms of queries per second (QPS) and recall@1 for [IVF-QINCo, on BigANN1B ($10^9$ vectors), compared to IVF-PQ and IVF-RQ. ](figs/IVF_3sz.pdf){#fig:IVFplot width="1.05\\columnwidth"}

!Performance of [QINCo of residual blocks $L$ and a training set size $T$ of 500k (open) or 10M (solid). ](figs/scaling_sweep.pdf){#fig:scaling_sweep width="100%"}

In [3](#fig:IVFplot){reference-type="ref+label" reference="fig:IVFplot"} we plot the speed-accuracy trade-offs obtained on BigANN1B (database of size $10^9$) using IVF-QINCo, IVF-PQ and IVF-RQ. We report IVF-RQ results and IVF-QINCo with two settings of build-time parameters (number of blocks $L$ for IVF-QINCo and beam size $B$ for IVF-RQ) that adjust the trade-off between search time and accuracy. There are three search-time parameters: ${P_\mathrm{IVF}}$, $\mathrm{efSearch}$ (a HNSW parameter) and $n_\mathrm{short}$. For each method we evaluate the same combinations of these parameters and plot the Pareto-optimal set of configurations. We observe that there is a continuum from IVF-PQ, via IVF-RQ to IVF-QINCo: IVF-PQ is fastest but its accuracy saturates quickly, IVF-RQ is a bit slower but gains about 5 percentage points of recall; IVF-QINCo is again slower but results in 10 to 20 percentage points of recall above IVF-RQ. The impact of the build-time parameters is significant but does not bridge the gap between the methods. For the operating points where IVF-QINCo is interesting, it can still sustain hundreds to thousands of queries per second. This is the order of speeds at which hybrid memory-flash methods operate [subramanya2019diskann], except that QINCo uses way less memory. [8.3](#app:fast_search){reference-type="ref+Label" reference="app:fast_search"} presents additional analyses on fast search with IVF-QINCo.

## Further analyses {#sec:additional_analyzes}

**Scaling experiments.** To investigate the interaction between training set size and model capacity, we train QINCo on both 500k and 10M vectors for codes of 8 and 16 bytes, and vary the number of residual blocks $L$. [4](#fig:scaling_sweep){reference-type="ref+Label" reference="fig:scaling_sweep"} shows that in all cases the accuracy significantly improves with more training data, and that given enough training data it keeps improving with larger model capacity $L$. For less training data (500k vectors), increasing the capacity too much can degrade the accuracy, due to overfitting.

To test whether baselines benefit similarly from more training data, we train OPQ, RQ and LSQ on 10M training vectors. [\[tab:scaling_training_vecs_FAISSbaselines\]](#tab:scaling_training_vecs_FAISSbaselines){reference-type="ref+Label" reference="tab:scaling_training_vecs_FAISSbaselines"} in [8.4](#app:scaling_unq){reference-type="ref+label" reference="app:scaling_unq"} shows that these algorithms hardly benefit from more training data. UNQ was originally trained on 500k training vectors using shallow encoder and decoder designs: both only contained a two-layer MLP with $h'\!=\!1024$ hidden dimensions. By increasing either the depth ($L'$) or width ($h'$) of these MLPs, while training on 500k vectors, we found that UNQ suffered from overfitting and test performance decreased (also when deviating from the hyperparameter settings given by the authors). However, training UNQ on 10M vectors improved the MSE for deeper (larger $L'$) and wider (higher $h'$) MLPs. However, when evaluating the number of trainable parameters against MSE performance, [11](#fig:scaling_unq){reference-type="ref+label" reference="fig:scaling_unq"} in [8.4](#app:scaling_unq){reference-type="ref+label" reference="app:scaling_unq"} shows that the Pareto front of these better-performing UNQ models remains far from QINCo's performance.

**Dynamic Rates.** We evaluate whether a QINCo model trained for long codes can be used to generate short codes, or equivalently, whether partial decoding can be performed by stopping the decoding after $m<M$ steps. [5](#fig:cropping_codes){reference-type="ref+Label" reference="fig:cropping_codes"} shows the MSE per quantization step on BigANN1M for both the 8- and 16-byte models ($L\!=\!16$), which is almost identical for $m\leq8$. This has several benefits: compressed domain rate adjustment (vectors can be approximated by cropping their codes); amortized training cost by only training for the largest $M$; and simple model management (only a single model is required). This also implies that the loss at step $m$ hardly influences the trainable parameters in steps $<m$. [8.5](#app:cropping_codes){reference-type="ref+Label" reference="app:cropping_codes"} shows similar graphs for Deep1M and the R@1 metric for both datasets. They show that with 12 bytes and more, QINCo outperforms 16-byte-UNQ's R@1=59.3% for BigANN1M and R@1=47.9% for Deep1M.

![ The MSE after the $m^\text{th}$ quantization step is very similar for the 8 bytes and 16 bytes models for BigANN1M.](figs/crop_codes_BigANN_mse.pdf){#fig:cropping_codes width="\\columnwidth"}

**Integration with product quantization.** For efficiency when generating large codes, RQ is often combined with PQ to balance sequential RQ stages with parallel PQ coding [Babenko2015TreeClassification; @Niu2023ResidualSearch]. In this setup, the vector is divided into sub-vectors, and an RQ is trained on each sub-vector. QINCo can equivalently be combined with PQ. We train QINCo and PQ-QINCo($L\!=\!2$) on 10M vectors of FB-ssnpp for 32-byte encoding. [6](#fig:PQQINCo_fbssnpp){reference-type="ref+Label" reference="fig:PQQINCo_fbssnpp"} shows the trade-off between number of parameters and performance for PQ-QINCo and QINCo. Interestingly, using more PQ blocks deteriorates performance until a turning point, where performance improves again. Vanilla PQ [jegou2010product] has 65.5k trainable parameters (way fewer than the PQ-QINCo variants) and obtains MSE=55.7k (much worse than PQ-QINCo). Compared to QINCo, PQ-QINCo speeds up encoding and search in high-rate regimes, at the cost of accuracy.

!Comparing 32 byte encodings of FB-ssnpp for [QINCo and PQ-QINCo. The setting $16\times2\times8$ means we use 16 PQ blocks, $M\!=\!2$ residual steps and $K\!=\!2^8\!=\!256$ centroids. ](figs/PQQINCO_L2.pdf){#fig:PQQINCo_fbssnpp width="0.8\\columnwidth"}

****QINCo variant for high-dimensional data.**** The number of trainable parameters in QINCo scales in $\mathcal{O}(D^2)$, see [\[eq:nr_parameters\]](#eq:nr_parameters){reference-type="ref+label" reference="eq:nr_parameters"}. For high-dimensional embeddings, we propose QINCo-LR, a variant of QINCo that contains an additional low-rank (LR) projection: for each QINCo step, we replace the first affine layer $\mathbb{R}^{2D} \rightarrow \mathbb{R}^{D}$ by two linear layers that map $\mathbb{R}^{2D} \rightarrow \mathbb{R}^{h} \rightarrow \mathbb{R}^{D}$. QINCo-LR scales in $\mathcal{O}(hD)$. We fix $h\!=\!256$ (same as the residual blocks) and observe that QINCo-LR (8 bytes; $L\!=\!4$) trained on 10M Contriever embeddings achieves a database MSE of 1.46 with 16.71M trainable parameters, as compared to an MSE of 1.45 for vanilla QINCo with 20.85M parameters. QINCo-LR is thus 20% more parameter-efficient, while barely loosing performance, making QINCo-LR interesting for even larger embeddings, as more than 1,000 dimensions is not uncommon [devlin2018bert; @oquab2023dinov2].

**Allocating bits.** Given a fixed bits budget $M\log_2(K)$, PQ and additive quantizers are more accurate with a few large codebooks (small $M$, large $K$) than with many small codebooks (large $M$, small $K$), as the latter setting has a lower capacity (fewer trainable parameters). To investigate whether QINCo behaves similarly, we trained QINCo($T=500\text{k},L\!=\!4$, and a base learning rate of $10^{-3}$) on BigANN1M with $M\!=\!10$ codebooks with the default $K\!=\!2^8$; and $M\!=\!8$ codebooks with $K\!=\!2^{10}$. [\[tab:10x8_vs_8x10\]](#tab:10x8_vs_8x10){reference-type="ref+Label" reference="tab:10x8_vs_8x10"} shows that these two modes of operation are more similar, *i.e*.. only 2.1% decrease in MSE, than for RQ and LSQ, for which MSE decreased 11.1% and 6.5%, respectively.

The reason for this different behavior of QINCo with respect to additive quantizers, is that the relation between $M$, $K$ and the number of trainable parameters in QINCo depends on the number of residual blocks $L$. For increasing $L$, the two modes of operation (small $M$, large $K$ vs small $K$, large $M$) get closer in terms of trainable parameters, which reduces the gap in performance.

[]{#tab:10x8_vs_8x10 label="tab:10x8_vs_8x10"}

**Additional ablations studies.** Finally, we summarize main findings from more ablations presented in [8.6](#app:ablations){reference-type="ref+label" reference="app:ablations"}.

\(i\) QINCo can be trained using only the MSE loss after the last quantization step, *i.e*..$\mathcal{L}^M(\theta)$, instead of summing the $M$ losses from all quantization steps as in [\[eq:loss\]](#eq:loss){reference-type="ref+label" reference="eq:loss"}. However, this drastically reduced performance and the optimization became unstable.

\(ii\) QINCo's $M$ losses can be detached, such that each loss only updates the parameters $\theta_m$ of one QINCo step. This slightly deteriorated or did not affect MSE, while recall levels remained similar, or slightly improved in some cases. In general, each loss thus has a marginal impact on earlier quantization steps. This corroborates our finding that QINCo can be used with dynamic rates during evaluation.

\(iii\) The number of trainable parameters in QINCo scales linearly with the number of quantization steps $M$. To test whether QINCo benefits from having $M$ different neural networks $f_{\theta_m}$, we share (a subset of the) parameters among the $M$ steps and observed drops in performance. Yet, performance remained superior to LSQ in all tested cases.

# Conclusion

We introduced QINCo, a neural vector quantizer based on residual quantization. QINCo has the unique property that it adapts the codebook for each quantization step to the distribution of residual vectors in the current quantization cell. To achieve this, QINCo leverages a neural network that is conditioned upon the selected codewords in previous steps, and generates a specialized codebook for the next step. The implicitly-available set of available codebooks grows exponentially with the number of quantization steps, which makes QINCo a very flexible multi-codebook quantizer. We experimentally validate QINCo and compare it to state-of-the-art baselines on six different datasets. We observe substantial improvements in quantization performance, as measured by the reconstruction error, and nearest-neighbor search accuracy. We show that QINCo can be combined with inverted file indexing for efficient large-scale vector search, and that this reaches new high-accuracy operating points. Finally, we find that truncating QINCo codes during encoding or decoding, results in quantization performance that is on par with QINCo models trained for smaller bit rates. This makes QINCo an effective multi-rate quantizer.

QINCo opens several directions for further research, *e.g*.. to explore implicit neural codebooks for other quantization schemes such as product quantization, in designs specifically tailored to fast nearest-neighbor search, and for compression of media such as audio, images or videos. On the algorithmic level, we plan to explore the use of beam search during QINCo encoding in future work to investigate whether a possible improvement in accuracy outweighs the added complexity.

# Impact Statement {#sec:impact_statement .unnumbered}

This paper presents work whose goal is to advance the state of the art in data compression and similarity search. Although there are many potential societal consequences of our work, we feel none of them must be specifically highlighted here as our contributions do not enable specific new use cases but rather improve existing ones.

# Implementation details {#app:implementation_details}

## IVF Faiss implementation {#app:ivfimplem}

Faiss has a residual quantization implementation combined with an inverted file (IVF-RQ). The corresponding index factory name that we use for the 16-byte experiments is `IVF1048576_HNSW32,RQ16x8_Nqint8`, which gives the number of IVF centroids (${K_\mathrm{IVF}}=2^{20}$), indexed with a HNSW graph-based index (32 links per node), the size of the RQ ($16\times8$ bits) and how the norm is encoded for fast search (with an 8-bit integer). To build the IVF-RQ we also set the beam size directly in the index. The 1M IVF centroids are obtained by running k-means on GPU, but otherwise the IVF-RQ experiments run only on CPU, as IVF-RQ is not implementated on GPU in Faiss.

It turns out that this index structure can be used as-is for the IVF-QINCo experiments because the decoder and fast-search functionality of IVF-RQ and IVF-QINCo are the same: both are an AQ decoder. Therefore, we build an IVF-RQ index, set the codebook tables to ${\boldsymbol{G}}$ ([4.2](#sec:LSdecoder){reference-type="ref+label" reference="sec:LSdecoder"}) and fill in the index with pre-computed QINCo codes for the databse vectors.

At search time, the Faiss index is used to retrieve the top-$n_\mathrm{short}$ search results and the corresponding codes (that are extracted from the inverted lists). The decoding and re-ranking is performed in Pytorch. The total search time is thus the sum of (1) the initial search time (that depends on ${P_\mathrm{IVF}}$ and `efSearch`), (2) the QINCo decoding time (that depends on $n_\mathrm{short}$) and (3) the distance computations and reranking (that are normally very fast).

## Training UNQ {#app:experiments_with_UNQ}

We use the author's code of UNQ [Morozov2019UnsupervisedSearch] to replicate their experimental results and run additional experiments. We noticed that the original code picks the best model based on R@1 accuracy on the query set that was also used to report results, which is overly optimistic for real-world settings. To correct for this, we use the same validation set as in the QINCo experiments, but exploited those vectors as validation queries and picked the best model based on R@1 performance of those. As such, for our UNQ reproductions, recall numbers may be slightly lower than reported in the original paper [Morozov2019UnsupervisedSearch].

We wanted to test the scalability of UNQ, both in terms of model capacity and number of training vectors. However, UNQ's triplet loss requires substantial compute for mining negative samples, as it does a nearest-neighbor search of all vectors in the training set, each time a new set of negatives needs to be drawn. Running this search is feasible on 500k training vectors, as used in the experiments reported in the original UNQ paper, but for 10M vectors it results in infeasible running times where a single negative mining pass takes over eight hours. However, as noted by the UNQ authors in an ablation of their paper [Morozov2019UnsupervisedSearch Table 5], the triplet loss term does not contribute substantially, and actually decreases performance for R@1 and R@10 for the tested setting (BigANN1M, 8 bytes). As such, we set $\alpha=0$ in [Morozov2019UnsupervisedSearch Eq. 12] when running UNQ on 10M vectors, which turns off the triplet loss. This enables scaling experiments to 10M training vectors. UNQ\* models in [\[tab:scaling_training_vecs_FAISSbaselines\]](#tab:scaling_training_vecs_FAISSbaselines){reference-type="ref+label" reference="tab:scaling_training_vecs_FAISSbaselines"} and all results in [11](#fig:scaling_unq){reference-type="ref+label" reference="fig:scaling_unq"} are trained as described above.

A final challenge we faced when training UNQ was instability. When increasing the capacity (either by increasing the width or depth of the encoder/decoder), the training gets stuck due to large gradients when the learning rate is set to $10^{-3}$ as proposed by the authors. For this reason, we also experimented with a learning rate of $10^{-4}$, which stabilized a substantial portion of the runs. For all UNQ experiments reported in this supplemental material, we tested both learning rates ($10^{-3}$ and $10^{-4}$), and report the best performing UNQ model.

## Training **QINCo** {#app:training_details}

QINCo and its variants were implemented in Pytorch 2.0.1 and trained using the Adam optimizer with default settings [kingma2014adam] across eight GPUs with an effective batch size of 1,024. The same seed for randomization was used in all experiments. The base learning rate was reduced by a factor 10 every time the loss on the validation set did not improve for 10 epochs. We stopped training when the validation loss did not improve for 50 epochs. In general this happened within 200--350 epochs, depending on the model size and dataset.

During training, we compute the loss from [\[eq:loss\]](#eq:loss){reference-type="ref+label" reference="eq:loss"} in two passes: (1) an encoding of the training batch without tracking the gradients, and (2) computation of the loss with gradients when the codes are known. This speeds up the computation 2.5$\times$ compared to a naive implementation.

When we trained QINCo on the small training set (*i.e*.. T=500k) we noticed that for some datasets, a base learning rate of $10^{-3}$ resulted in slightly better performance than a base rate of $10^{-4}$. However for some of the larger QINCo models trained on 10M vectors a lower base learning rate worked better. We opted for a uniform setting of $10^{-4}$ that can be used in all models and datasets, $10^{-3}$ was only used when mentioned explicitly in the text.

To initialize the base codebooks $\bar{{\boldsymbol{C}}}$, we used the RQ implementation from the Faiss library [douze2024faiss], with a beam size $B=1$. This resulted in competitive or slightly better performance than the default $B=5$, presumably because for QINCo we also used a greedy assignment (equivalent to a beam size of one).

# Additional analyses {#app:additional_analyzes}

## Capacity of **QINCo** {#app:L_vs_h}

The number of trainable parameters scales linearly with both the number of residual blocks $L$ and the hidden dimension $h$ of the residual-MLPs, see [\[eq:nr_parameters\]](#eq:nr_parameters){reference-type="ref+label" reference="eq:nr_parameters"}. [7](#fig:L_vs_h){reference-type="ref+Label" reference="fig:L_vs_h"} plots the validation loss of different 8-bytes QINCo models trained on BigANN. Curves with the same color have the same model capacity, but differ in $L$ and $h$. It can be seen that changing one or the other has a similar effect on model performance. A slight advantage is visible for increasing $L$ rather than $h$. For that reason ---in order to create only one parameter that influences model capacity--- we propose to fix $h\!=\!256$ and adjust $L$ to change the capacity of QINCo.

!Validation loss on 8 bytes encoding [QINCo models trained on 10M BigANN. Changing the model capacity using either $L$ or $h$ with the same factor similarly affects validation loss.](figs/BigANN_8x8_h_vs_L.pdf){#fig:L_vs_h width=".5\\columnwidth"}

clHHHHcHHHHcHHHHHHHHHH && &\
& OPQ& 2.95 & 21.9 & 64.8 & 95.4 & 7.90 & 0.26 & 15.9 & 51.2 & 88.2 & 7.95 & 1.87 & 8.0 & 24.7 & 50.8 & 7.78 & 9.52 & 2.5 & 5.1 & 10.9 & 8.00\
&RQ& 2.49 & 27.9 & 75.2 & 98.2 & 7.95 & 0.20 & 21.4 & 63.5 & 95.2 & 7.96 & 1.82 & 10.2 & 26.9 & 52.4 & 7.90 & 9.20 & 2.7 & 6.1 & 13.6 & 7.99\
&LSQ& 1.91 & 31.9 & 79.5 & 98.9 & 7.95 & 0.17 & 24.6 & 69.4 & 97.0 & 7.95 & 1.65 & 13.1 & 33.9 & 62.7 & 7.92 & 8.87& 3.3 & 7.5 & 17.3 & 7.99\
&UNQ & 1.51 & 34.6 & 82.8 & 99.0 & 8.00 & 0.16 & 26.7 & 72.6 & 97.3 & 7.99 & --- & --- & --- & --- & --- & --- & --- & --- & --- & ---\
&QINCo& **1.12 & **45.2 & **91.2 &**99.7 & 7.99 & **0.12 & **36.3 & **84.6 & **99.4 & 7.99 & **1.40 & **20.7 & **47.4 & **74.6 & 7.91 & **8.67 & **3.6 & **8.9 & **20.6 & 8.00\
& OPQ& 1.79 & 40.5 & 89.9 & 99.8 & 7.94 & 0.14 & 34.9 & 82.2 & 98.9 & 7.93 & 1.71 & 18.3 & 40.9 & 65.4 & 7.95 & 7.25 & 5.0 & 11.8 & 25.9 & 8.00\
&RQ& 1.30 & 49.0 & 95.0 & 100.0 & 7.97 & 0.10 & 43.0 & 90.8 & 99.8 & 7.98 & 1.65 & 20.2 & 43.5 & 68.2 & 7.95 & 7.01 & 5.4 & 13.0 & 29.0 & 8.00\
&LSQ& 0.98 & 51.1 & 95.4 & 100.0 & 7.93 & 0.09 & 42.3 & 89.7 & 99.8 & 7.94 &1.35 & 25.6 & 53.8 & 78.6 & 7.91 & 6.63 & 6.2 & 14.8 & 32.3 & 8.00\
&UNQ & 0.57 & 59.3 & 98.0 & 100.0 & 7.99 & 0.07 & 47.9 & 93.0 & 99.8 & 7.99 & --- & --- & --- & --- & --- & --- & --- & --- & --- & ---\
&QINCo&**0.32 &**71.9 & **99.6 & **100.0 & 7.99 & **0.05 & **59.8 & **98.0 & **100.0 & 7.99 & **1.10** & **31.1** & **62.0& **85.9 & X & **6.58 & **6.4 & **16.8 & **35.5 & 8.00\************************************************************

[]{#tab:entropies label="tab:entropies"}

## Codeword usage {#app:entropy}

To investigate whether QINCo suffers from codebook collapse --- a common problem in neural quantization models --- one can use the average Shannon entropy (averaged over codebooks) to expresses the distribution of selected codewords by the compressed database. It is defined as: $\mathcal{H} = -\frac{1}{M}\sum_{m=1}^{M}\sum_{k=1}^{K} p^m_k \log_2(p^m_k),$ and upper-bounded by $\log_2(K)$ bits. Here, $p^m_k$ is the empirical probability that the $k^\text{th}$ codeword gets assigned in the $m^\text{th}$ codebook when compressing the full database.

We find that QINCo achieves near-optimal codeword usage, $\mathcal{H} \approx \log_2(K)$ bits, in all cases, see [\[tab:entropies\]](#tab:entropies){reference-type="ref+label" reference="tab:entropies"}. Note that UNQ [Morozov2019UnsupervisedSearch] also achieves this, but it requires regularization at training time, which introduces an additional hyperparameter that weighs this regularizing term. Also the authors of DeepQ [Zhu2023RevisitingQuantization] propose to use such a regularization term.

The fact that QINCo is not reliant on such additional regularization can be attributed to (i) QINCo is initialized with base codebooks using RQ that enforces a good initial spread of assignments, and (ii) since QINCo does not deploy an encoder before quantization, codebook collapse by the encoder, where all data vectors are mapped to a similar point in latent space, cannot occur.

<figure id="fig:ivfdeep" data-latex-placement="t">
<embed src="figs/IVF_deep_3sz.pdf" />
<figcaption> Speed in queries per second (QPS) vs search accuracy (R@1) trade-offs for the Deep1B dataset. </figcaption>
</figure>

## Fast search {#app:fast_search}

**Results on Deep1B.** [8](#fig:ivfdeep){reference-type="ref+Label" reference="fig:ivfdeep"} shows the speed-recall trade-offs for the Deep1B dataset, similar to the results shown for BigANN1B in [3](#fig:IVFplot){reference-type="ref+label" reference="fig:IVFplot"} of the main paper. There is a wide range of high-accuracy operating points where QINCo is competitive or outperforms IVF-PQ and IVF-RQ for 8 and 16-byte encoding. The trade-offs for the 32-byte setting are less interesting compared to RQ and PQ, because here the upper bound accuracy of QINCo w.r.t.. these methods is not high enough. It is possible that PQ-QINCo would be a better option in this case.

Both for BigANN1B ([3](#fig:IVFplot){reference-type="ref+label" reference="fig:IVFplot"}) and Deep1B ([8](#fig:ivfdeep){reference-type="ref+label" reference="fig:ivfdeep"}), it can be seen that the capacity parameter $L$ slightly changes the Pareto front (green *vs*.. yellow curves). At high accuracy operating points, IVF-QINCo with $L\!=\!2$ starts to become slower than IVF-QINCo with $L\!=\!4$, which seems counter-intuitive. This, however, is caused by the fact that in this regime, IVF-QINCo with $L\!=\!2$ requires a longer short-list (higher $n_\mathrm{short}$) than IVF-QINCo with $L\!=\!4$ to achieve the same accuracy, while at lower accuracies IVF-QINCo with $L\!=\!2$ is faster due to its lower decoding complexity.

**Decomposing performance over parameters.** Pareto-optimal curves do not show the runtime parameters that are used in each experiment. [9](#fig:bigann10M){reference-type="ref+Label" reference="fig:bigann10M"} shows all the combination of parameters for a small experiment with 10M database elements and an IVF index of just $2^{16}=64$k centroids. In this case, the IVF centroids are searched exhaustively, without an approximate HNSW index, so there is no `efSearch` parameter involved. This makes it possible to show all parameter combinations. The Pareto-optimal points are indicated in gray squares: they are the ones that give the best accuracy for a given time budget or conversely the fastest search for a given recall requirement.

[10](#fig:bigann1Bannotated){reference-type="ref+Label" reference="fig:bigann1Bannotated"} show the same trade-offs for the BigANN1B dataset for a subset of the parameter sets. It shows that for Pareto-optimal points, the three considered parameters need to be set to "compatible" values: it is useless to set a high ${P_\mathrm{IVF}}$ with a low $n_\mathrm{short}$ and vice-versa. The granularity of the parameter we tried out is relatively coarse. The settings for ${P_\mathrm{IVF}}$ are clearly separated and there are probably slightly better operating points for intermediate settings like $n_\mathrm{short}=30$ or $n_\mathrm{short}=700$.

![ All combinations of ${P_\mathrm{IVF}}$ and $n_\mathrm{short}$ for one dataset. For some points we indicate the ${P_\mathrm{IVF}}$ value. ](figs/BigANN10M.pdf){#fig:bigann10M width=".45\\columnwidth"}

![ The set of parameters that are tried out for one of the curves of [3](#fig:IVFplot){reference-type="ref+label" reference="fig:IVFplot"}. Each point is obtained by setting three parameters: the ${P_\mathrm{IVF}}$, HNSW's `efSearch` and $n_\mathrm{short}$. We indicate the values of these parameters (in this order) for some of the results and color them from lowest (blue) to highest (red) with green in-between. ](figs/BigANN_annotated.pdf){#fig:bigann1Bannotated width="\\textwidth"}

## Scaling baselines {#app:scaling_unq}

[\[tab:scaling_training_vecs_FAISSbaselines\]](#tab:scaling_training_vecs_FAISSbaselines){reference-type="ref+Label" reference="tab:scaling_training_vecs_FAISSbaselines"} shows the performance for QINCo and all baselines both trained on 500k vectors and 10M vectors. OPQ, RQ and LSQ do not benefit from more training data in general, while UNQ did improve. A more detailed analysis on UNQ's scalability follows in this section.

In [\[tab:scaling_training_vecs_FAISSbaselines\]](#tab:scaling_training_vecs_FAISSbaselines){reference-type="ref+label" reference="tab:scaling_training_vecs_FAISSbaselines"}, for 500k training vectors we use the original numbers from the paper [Morozov2019UnsupervisedSearch], while we denote with UNQ$^*$ results we obtained by training on 10M vectors by re-running the author's codebase, while model selection was based on the hold-out validation set that we created, see [7.2](#app:experiments_with_UNQ){reference-type="ref+label" reference="app:experiments_with_UNQ"}. The triplet loss was not used in this scenario as the negative mining on 10M training vectors resulted in prohibitively slow training.

On 500k training vectors, we found that any increase in model size led to overfitting and increasing MSE numbers. However, we did find that UNQ scaled to 10M training vectors quite well for both BigANN1M and Deep1M, with R@1 numbers improving from 34.6% to 39.7% and from 26.7% to 29.2% on Deep1M, respectively for 8 bytes. Similar results are observed for 16 bytes. Despite this, from [11](#fig:scaling_unq){reference-type="ref+label" reference="fig:scaling_unq"} we see that QINCo scales even better; MSE rapidly decreases with increasing capacity with far fewer parameters, for both quantities of training data. This shows that QINCo outperforms UNQ both in the low- and high-data regime (with capacity being scaled accordingly).

Note that we experimented with changing the depth $L'$ of the encoder and decoder of UNQ. This parameter was fixed to $L'=2$ by the authors, and therefore we did not parameterize $L'$ in [\[tab:complexity\]](#tab:complexity){reference-type="ref+label" reference="tab:complexity"}. Including $L'$ in the number of FLOPS for encoding and decoding of UNQ, results in $h'\big(D\!+\!(L'-1)h'\!+\!Mb\!+\!MK\big)$ and $h'\big(b\!+\!(L'-1)h'\!+\!D\!+\!M\big)$, respectively.

[]{#tab:scaling_training_vecs_FAISSbaselines label="tab:scaling_training_vecs_FAISSbaselines"}

<figure id="fig:scaling_unq">
<p><embed src="figs/8bytes_scaling.pdf" /> <embed src="figs/16bytes_scaling.pdf" /></p>
<figcaption>Scaling results comparing UNQ to QINCo. All UNQ models were trained by us using the author’s code. For the UNQ training with <span class="math inline">\(T\!=\!500\)</span>k vectors, all increases in parameter counts based on expanding the encoder/decoder led to overfitting, and so we observed optimal model performance with hyperparameters from the paper. The single point visualized for “UNQ, 500k” in both graphs is close to the MSE of the models presented by <span class="citation" data-cites="Morozov2019UnsupervisedSearch"></span>, but with the model selection criteria outlined in <a href="#app:experiments_with_UNQ" data-reference-type="ref" data-reference="app:experiments_with_UNQ">7.2</a>. For <span class="math inline">\(T\!=\!10\)</span>M vectors, we found the best UNQ model used a hidden dimension of <span class="math inline">\(h&#39;\!=\!1,536\)</span> (instead of the default 1,024), and so in our plots we scale the number of layers in the encoder and decoder using <span class="math inline">\(L&#39; \in \{2, 4, 6\}\)</span>. Note that these Pareto curves include the optimal performance point for UNQ reported in <a href="#tab:scaling_training_vecs_FAISSbaselines" data-reference-type="ref+label" data-reference="tab:scaling_training_vecs_FAISSbaselines">[tab:scaling_training_vecs_FAISSbaselines]</a>. For <span class="smallcaps">QINCo</span> we show curves with <span class="math inline">\(h\!=\!256\)</span> and <span class="math inline">\(L \in \{2,4,8,12,16\}\)</span>. With all settings, UNQ has worse operating points for both model and data scaling than <span class="smallcaps">QINCo</span>. In some cases, stability was an issue, as can be seen for the highest parameter count setting with UNQ for the 16-byte results. </figcaption>
</figure>

## Dynamic rates {#app:cropping_codes}

[16](#fig:cropping_codes_appendix){reference-type="ref+Label" reference="fig:cropping_codes_appendix"} shows the MSE and R@1 performance for QINCo trained for 8-byte and 16-byte encoding. We observe that QINCo trained for 8- and 16-byte encoding performs very similar at the varying rates.

In [3](#tab:comp_qinco_unq_bitrates){reference-type="ref+label" reference="tab:comp_qinco_unq_bitrates"} we recap the results of UNQ from [\[tab:best_db1Mresults\]](#tab:best_db1Mresults){reference-type="ref+label" reference="tab:best_db1Mresults"} of the main paper using 16-byte encoding, and compare them to QINCo results using 12 and 13 byte encoding. The results of QINCo using 12 bytes equal or improve over those of UNQ using 16 bytes, except for MSE on Deep1M where QINCo matches UNQ's 16 bytes results with only 13 bytes.

+---------------------+-------------+--------------------------+---------------+
|                     |             | **BigANN1M**             | **Deep1M**    |
+:====================+:============+:===============:+:======:+:=====:+:=====:+
| 3-4(lr)5-6          | Code length | MSE             | R@1    | MSE   | R@1   |
+---------------------+-------------+-----------------+--------+-------+-------+
|                     |             | ($\times 10^4$) |        |       |       |
+---------------------+-------------+-----------------+--------+-------+-------+
| UNQ                 | 16 bytes    | 0.57            | 59.3   | 0.07  | 47.9  |
+---------------------+-------------+-----------------+--------+-------+-------+
| QINCo | 12 bytes    | 0.57            | 61.8   | 0.08  | 49.7  |
+---------------------+-------------+-----------------+--------+-------+-------+
| QINCo | 13 bytes    | 0.49            | 64.1   | 0.07  | 53.0  |
+---------------------+-------------+-----------------+--------+-------+-------+

: Comparison of UNQ with 16-byte encoding, and QINCo with 12- and 13-byte encoding. {#tab:comp_qinco_unq_bitrates}

[]{#tab:comp_qinco_unq_bitrates label="tab:comp_qinco_unq_bitrates"}

<figure id="fig:cropping_codes_appendix" data-latex-placement="ht">
<figure id="fig:crop_codes_bigann_mse">
<embed src="figs/crop_codes_BigANN_mse.pdf" />
<figcaption>MSE on BigANN1M</figcaption>
</figure>
<figure id="fig:crop_codes_bigann_recall1">
<embed src="figs/crop_codes_BigANN_recall_1.pdf" />
<figcaption>R@1 on BigANN1M</figcaption>
</figure>
<figure id="fig:crop_codes_deep1b_mse">
<embed src="figs/crop_codes_Deep1B_mse.pdf" />
<figcaption>MSE on Deep1M</figcaption>
</figure>
<figure id="fig:crop_codes_deep1b_recall">
<embed src="figs/crop_codes_Deep1B_recall_1.pdf" />
<figcaption>R@1 on Deep1M</figcaption>
</figure>
<figcaption>MSE and R@1 for BigANN1M and Deep1M for <span class="smallcaps">QINCo</span>(<span class="math inline">\(L=16\)</span>) trained for 8-byte and 16-byte encodings, truncated at a varying number of bytes. </figcaption>
</figure>

## Ablations {#app:ablations}

[\[tab:ablations\]](#tab:ablations){reference-type="ref+Label" reference="tab:ablations"} shows results of the ablations for which the main conclusions were provided in [5.4](#sec:additional_analyzes){reference-type="ref+label" reference="sec:additional_analyzes"}. Below we provide more details for each of those.

**One loss vs $\mathbf{M}$ losses.** QINCo can be trained using only an MSE loss after the last quantization step, *i.e*..$\mathcal{L}^M(\theta)$, instead of using the $M$ losses as given in [\[eq:loss\]](#eq:loss){reference-type="ref+label" reference="eq:loss"}. In [\[tab:ablations\]](#tab:ablations){reference-type="ref+label" reference="tab:ablations"}, however, we show that this drastically reduces performance. Additionally, we observed that optimization became more unstable, which could not be circumvented by using a lower (base) learning rate.

**Training the $\bf M$ models separately.** The $M$ losses in QINCo can be detached, such that each $m^\text{th}$ loss only updates the trainable parameters in the $m^\text{th}$ part of QINCo. [\[tab:ablations\]](#tab:ablations){reference-type="ref+Label" reference="tab:ablations"} shows that MSE in all cases deteriorated, while the recall performances remained rather similar, or slightly increased for 8 bytes Deep1B encoding. In general, we might thus conclude that there is no large effect of the $m^\text{th}$ loss function on earlier quantization steps (i.e. $<m$). This corroborates the earlier-made observation that QINCo can be used with dynamic rates during evaluation.

**Sharing parameters over quantization steps.** The number of trainable parameters in QINCo scales linearly with $M$, the number of bytes used for quantization, see [\[eq:nr_parameters\]](#eq:nr_parameters){reference-type="ref+label" reference="eq:nr_parameters"}. To test whether QINCo actually benefits from having $M$ specialized codebook-updating models, we share (a subset of the) parameters of each of those models over all $M$ steps. We run three variants: (i) only the parameters of the first concatenation block are shared, (ii) only the parameters of the residual-MLPs are shared, and (iii) both the concatenation block and residual-MLP parameters are shared over $M$. All models were trained on $T=500$k vectors, and with $L=8$ residual blocks. [\[tab:ablations\]](#tab:ablations){reference-type="ref+Label" reference="tab:ablations"} shows that performance indeed drops when the codebook-predicting models are shared over the $M$ quantization steps. A direct relation is visible between the number of parameters that gets reduced by these actions, and the drop in performance. This finding suggests that the QINCo benefits from learning $M$ specialized codebook-predicting models.

[]{#tab:ablations label="tab:ablations"}

