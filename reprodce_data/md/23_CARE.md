# Introduction {#sec:intro}

<figure id="fig:teaser" data-latex-placement="t">

<figcaption>Generative retrieval in video search. The GR model reads the query and the SIDs of the videos the user clicked before, and writes the semantic ID (SID) of a target video one digit at a time; the videos stored under that SID are returned. The SID tokenizer gives every video its SID and therefore decides what the GR model can find. This paper proposes two such tokenizers, CARE-SID and CARE-LR. Digit values and videos are illustrative.</figcaption>
</figure>

<figure id="fig:overview" data-latex-placement="t">

<figcaption>Semantic IDs in generative retrieval for search. Offline (top): an SID tokenizer (CARE-SID or CARE-LR in this paper) encodes the embedding <span class="math inline">\(d\)</span> of every video into a three-digit SID <span class="math inline">\(s(d)\)</span>, a path in the prefix tree of valid SIDs under which the video is indexed. Online (middle): the GR model reads the query and the SIDs of previously clicked videos and generates an SID digit by digit, with beam search constrained to valid prefixes; the videos indexed under that SID are retrieved. The GR model is trained with supervised fine-tuning (SFT) followed by reinforcement learning (RL). Evaluation (bottom): recall can be measured on the embeddings, on the SIDs or on the outputs of the GR model; this paper reports SID-level recall, which needs no GR training (Section <a href="#sec:setup" data-reference-type="ref" data-reference="sec:setup">3</a>).</figcaption>
</figure>

Search systems usually retrieve candidates by embedding queries and documents into a shared space and running approximate nearest-neighbor search [karpukhin2020dpr; @malkov2020hnsw]. Generative retrieval (GR) takes a different route (Figure [1](#fig:teaser){reference-type="ref" reference="fig:teaser"}). Every document receives a short identifier made of discrete tokens, and a sequence model reads the query and generates the identifier of a relevant document token by token [tay2022dsi; @wang2022nci; @sun2023genret]. When the identifiers are derived from document content, they are called semantic IDs (SIDs) [rajput2023tiger]. SIDs are now part of industrial search and recommendation systems [deng2025onerec; @chen2025onesearch; @chen2025unisearch; @zhang2025gpr; @zhu2026cqsid; @han2026wegr] and are also used as learnable discrete features [xia2026qarmv2].

An SID is the address at which the generator has to find a document (Figure [2](#fig:overview){reference-type="ref" reference="fig:overview"}). Documents that share an SID can only be retrieved together, and the prefixes of the SIDs form the coarse-to-fine space that the generator walks through. Whatever query--document relevance the upstream embedding has learned, the part that quantization discards is no longer available to the generator, which sees documents only through their SIDs. What the SIDs preserve therefore bounds what generative retrieval can recall.

We first reproduced the main families of SID construction on the same search corpus: residual $k$-means (RQ-KMeans), RQ-VAE [lee2022rqvae; @rajput2023tiger], a hybrid of residual $k$-means and finite scalar quantization (Res-KmeansFSQ) [mentzer2024fsq; @xia2026qarmv2], and post-hoc capacity balancing of the last level. Each family optimizes a criterion defined on documents alone: geometric distortion, reconstruction error, fit to a lattice, or bucket capacity. Search, however, depends on relations between queries and documents. Quantization always discards information, and what matters is where the loss falls. If it falls on the directions that a query uses to separate relevant from irrelevant documents, retrieval degrades even when the distortion is small: two reconstructions with the same per-document error can preserve or swap the order of a query's top candidates (Figure [4](#fig:kl){reference-type="ref" reference="fig:kl"}). An SID tokenizer for search should therefore be built and judged by query--document retrieval, which raises two questions: in which space to quantize, so that the loss avoids the directions that queries rely on, and how to keep each query's ranking of its candidates once documents are quantized.

Recent search systems have begun to bring query--item signals into SID construction through contrastive objectives on the representation before quantization [zhu2026cqsid; @han2026wegr; @chen2025unisearch]. We propose two tokenizers, one for each question. **CARE-SID** addresses *where to quantize*. It places a residual alignment network in front of the rating residual quantizer of R3-VAE [wan2026r3vae] and trains it with a query--document contrastive loss, so that queries and their relevant documents move closer together in the space being quantized. An anchor loss and a reconstruction target fixed to the original embedding prevent drift and collapse, and a zero-initialized output layer lets training start exactly from an R3-VAE model that is itself warm-started from $k$-means codebooks. **CARE-LR** addresses *how to keep the ranking after quantization*. For each training query, it distills the softmax distribution of cosine similarities over a candidate list, computed with the original embeddings, into the same distribution computed with SID reconstructions; related distillation objectives have been used to train vector quantizers for nearest-neighbor search [xiao2022distillvq] and residual quantizers for generative retrieval [chen2026pro]. The distillation passes through a layer-resolved reconstruction head that initially computes exactly the same function as the CARE-SID head. In both methods, queries enter only the training objectives; each document is encoded from its own embedding, so new documents can be encoded incrementally. Both methods also treat the original embedding as the reference for what quantization must preserve (as anchor and reconstruction target in CARE-SID, as teacher in CARE-LR), and each starts exactly from the model it extends.

Because end-to-end evaluation requires training the GR model, we evaluate SIDs directly with a row-budget recall protocol that computes the exact expected recall when a bucket is only partly consumed and that separates the quality of the bucketing from that of the reconstruction; for R3-VAE and the CARE models, the reconstruction also draws on continuous per-document coefficients that are not part of the SID (Section [3](#sec:setup){reference-type="ref" reference="sec:setup"}). In offline evaluation on industrial video search data, CARE-SID raises reconstruction-view Recall@10 from 62.75% (RQ-KMeans) to 65.23%, and CARE-LR raises it to 66.09%, a paired gain of 3.34 points over RQ-KMeans (95% CI \[+2.30, +4.36\]). The gain of CARE-LR over CARE-SID (+0.86, \[+0.55, +1.19\]) comes mainly from the listwise distillation. These results use a search-tuned document embedding, on which the R3-VAE quantizer underlying CARE-SID already reaches 65.15%; the contrastive alignment of CARE-SID adds most when the embedding has not been trained on search data, and the choice of embedding moves recall far more than the choice of quantizer (Section [7.5](#sec:exp-emb){reference-type="ref" reference="sec:exp-emb"}). Our contributions are:

- **CARE-SID**, a tokenizer that quantizes in a learned, retrieval-aligned space: a zero-initialized residual alignment network is trained with a contrastive loss before quantization and is tied to the original embedding through both an anchor loss and the reconstruction target. Codes are assigned by reference-vector rating residual quantization, warm-started from RQ-KMeans through R3-VAE (Section [5](#sec:care){reference-type="ref" reference="sec:care"}). CARE-SID is deployed in the generative retrieval stage of an industrial video search system (Section [8](#sec:deploy){reference-type="ref" reference="sec:deploy"}).

- **CARE-LR**, a listwise reconstruction stage on top of CARE-SID that distills query-conditioned candidate distributions from the original embeddings into SID reconstructions. It starts exactly from CARE-SID through a function-preserving layer-resolved head and keeps the first-level codes and the document-only encoding interface unchanged (Section [6](#sec:carelr){reference-type="ref" reference="sec:carelr"}).

- A **retrieval-oriented evaluation protocol** for SIDs that needs no generator training, with an exact within-bucket expectation, separate bucketing and reconstruction views, and query-grouped paired bootstrap intervals (Section [3](#sec:setup){reference-type="ref" reference="sec:setup"}).

- An **empirical study** with ablations and a comparison of two document embeddings, which locates the gain of CARE-LR in the listwise distillation and shows when contrastive alignment pays off (Section [7](#sec:exp){reference-type="ref" reference="sec:exp"}).

# Related Work {#sec:related}

#### Generative retrieval and semantic IDs.

DSI [tay2022dsi] showed that a sequence-to-sequence model can map queries directly to document identifiers, NCI [wang2022nci] improved the decoder, and GenRet [sun2023genret] learned the tokenization. TIGER [rajput2023tiger] built semantic IDs with RQ-VAE and generated them for sequential recommendation. RIPOR [zeng2024ripor] argued that document identifiers should be built from query--document relevance rather than from document content alone: it quantizes document representations from a relevance-trained encoder and scales generative retrieval to millions of passages with prefix-oriented ranking optimization. Industrial systems now generate SIDs for recommendation, search and advertising [deng2025onerec; @chen2025onesearch; @chen2025unisearch; @zhang2025gpr]. CQ-SID [zhu2026cqsid] builds semantic cluster IDs for e-commerce search from category and query--item signals, WeGR [han2026wegr] unifies behavior-aware tokenization and preference alignment for generative retrieval in search, and QARM V2 [xia2026qarmv2] uses SIDs as learnable features for user sequence modeling. Our work shares RIPOR's premise but concerns the tokenizer alone, under a fixed upstream retrieval embedding and a separately trained generator, and is complementary to improvements of the generator.

#### SID tokenizers.

Most SID tokenizers are residual quantizers [chen2010rvq]: each level quantizes what the previous levels left over, using $k$-means [lloyd1982], learned codebooks as in VQ-VAE and RQ-VAE [vandenoord2017vqvae; @lee2022rqvae], or fixed lattices as in FSQ [mentzer2024fsq]. R3-VAE [wan2026r3vae] removes a learned reference direction and rates codewords by their cosine with the residual; CARE-SID uses this rating residual quantization, in the top-1 form of the public R3-VAE implementation, as its kernel. PRQ-KMeans [luo2026prq] brings projection residuals to residual $k$-means, and RQ-Kmeans+ in GPR [zhang2025gpr] initializes the codebooks of an RQ-VAE with RQ-KMeans and adds a residual connection to its encoder so that the encoder output stays close to its input early in training. LC-Rec [zheng2024lcrec] assigns conflict-free indices through uniform semantic mapping, and LETTER, CoST and SimCIT add collaborative or contrastive objectives to item tokenization [wang2024letter; @zhu2024cost; @zhai2025simcit]. Closest to our setting, search systems inject query--item signals into the representation before quantization: CQ-SID applies a bidirectional query--item InfoNCE loss to a trainable encoder, WeGR adds query-to-item and item-to-item contrastive objectives, and UniSearch trains its video encoder with a residual query--video contrastive loss jointly with the generator. CARE-SID shares the idea of aligning documents with queries before quantization and differs in how the alignment is attached to an existing retrieval stack: it keeps the upstream retrieval embedding frozen and learns only a residual alignment whose zero-initialized output makes training start exactly from the warm-started quantizer (a residual warm start like that of RQ-Kmeans+, but exact at initialization), and an explicit anchor loss keeps the aligned space close to the original embedding, which also remains the reconstruction target. Our design analysis found this anchoring necessary to avoid bucket merging (Section [5.4](#sec:care-design){reference-type="ref" reference="sec:care-design"}). We also measure when such alignment pays off: its gain is large for an embedding that has not been trained on search data and narrower for a search-tuned one (Section [7.5](#sec:exp-emb){reference-type="ref" reference="sec:exp-emb"}).

#### Retrieval-oriented quantization and distillation.

Product quantization (PQ) and its optimized variant minimize distortion for compressed nearest-neighbor search [jegou2011pq; @ge2013opq]. JPQ [zhan2021jpq] trains the query encoder and the PQ centroids jointly with a ranking loss, RepCONC [zhan2022repconc] learns discrete representations with constrained clustering, and MoPQ [xiao2021mopq] argues that quantization should target query--document matching rather than reconstruction and optimizes the matching probability of queries against reconstructed documents. Distillation transfers soft output distributions from a teacher to a student [hinton2015kd]; listwise objectives compare whole score distributions over a list [cao2007listnet], and RocketQAv2 [ren2021rocketqav2] aligns the listwise relevance distributions of a retriever and a re-ranker. Distill-VQ [xiao2022distillvq] brings this to vector quantization: the dense embeddings act as the teacher, and inverted-file (IVF) and PQ indexes are trained with listwise objectives such as KL divergence and ListNet so that the quantized embeddings reproduce the relevance the teacher assigns to documents sampled for each query, without requiring relevance labels. For semantic IDs, PRO [chen2026pro] distills the query-conditioned rankings that pre-quantization embeddings induce over code prefixes into those given by the partial reconstructions of a residual quantizer, and TopoTok [liu2026topotok] distills the item--item similarity structure of the embedding into an item tokenizer. CARE-LR shares with Distill-VQ and PRO the use of the original embedding as the teacher and differs in the student and in the lists: its student is the full reconstruction that a function-preserving layer-resolved head computes from the reference component and the rating components along the document's SID path, and its candidate lists are drawn from the stages of a real search funnel in addition to nearest neighbors and random documents. Its first-level codes stay fixed, so the top of the prefix tree is unchanged, and each document is still encoded from its own embedding.

#### Evaluating SIDs without a generator.

Because training a generator for every candidate tokenizer is slow, several works judge SIDs directly. FORGE [fu2026forge] proposes an embedding hit rate and the Gini coefficient of SID usage, which correlate with the hit rate of a trained generator, and R3-VAE [wan2026r3vae] introduces semantic cohesion and preference discrimination; these proxies are computed without queries and describe the embedding, the clusters or the usage of codes. For document identifiers in generative retrieval, @allal2026sidspaces find that the uniqueness ratio flags collapse but that none of their intrinsic, training-free metrics explains retrieval effectiveness among identifier spaces without collapse, and @zhang2026faithful show that hit rates counted on SIDs instead of items are inflated by collisions. Our protocol (Section [3](#sec:setup){reference-type="ref" reference="sec:setup"}) instead measures query--document recall through the SIDs: it counts documents rather than SIDs within a fixed budget of document rows, applies tie-aware evaluation [mcsherry2008ties] to the partly consumed bucket, and separates the quality of the partition from that of the reconstruction.

# Problem Setup and Retrieval-Oriented Evaluation {#sec:setup}

#### Semantic IDs.

Each document has a unit-norm embedding $d\in\mathbb{R}^{D}$ produced by an upstream retrieval model, and queries $q$ are embedded in the same space. A three-level tokenizer maps $d$ to an SID $s(d)=(s_1,s_2,s_3)$ whose $\ell$-th digit $s_\ell\in\{1,\dots,K_\ell\}$ is the code selected at level $\ell$. We use $D=256$ and $(K_1,K_2,K_3)=(16384,4096,2048)$, which gives 22,528 code tokens (each level has its own) and $2^{37}\approx1.4\times10^{11}$ possible SIDs. Code indices carry no meaning by themselves; documents that share a prefix have followed the same quantization path, so prefixes form a coarse-to-fine hierarchy. We require *document-only encoding*: the SID of a document is computed from its own embedding, without queries and without the rest of the corpus, so that new documents can be encoded incrementally. A tokenizer may also produce a continuous reconstruction $\hat{d}$ of $d$. To monitor collisions, we use $\mathrm{ICR}=\sum_b\mathbf{1}[n_b=1]\big/\sum_b n_b$, the fraction of documents that occupy a full SID alone, where $n_b$ is the number of documents in bucket $b$. ICR detects codebook collapse, but it does not measure retrieval: random IDs over the $2^{37}$ SIDs reach an ICR close to 1 and carry no semantics.

#### Why evaluate at the SID level.

The quality of an SID is ultimately judged end to end, by the recall of the generative retrieval (GR) model that uses it. In our search setting, the GR model reads the query and the SIDs of the documents the user clicked before, and generates the SID of the document to retrieve (Section [8](#sec:deploy){reference-type="ref" reference="sec:deploy"}). Training it involves supervised fine-tuning followed by reinforcement learning, so every end-to-end comparison is slow. We therefore first judge SIDs with SID-level recall, computed from the SID buckets and the SID reconstructions (Figure [2](#fig:overview){reference-type="ref" reference="fig:overview"}, bottom): it needs no GR training and lets us iterate on the tokenizer quickly. In our subsequent GR experiments, the three recall measures (on the embeddings, on the SIDs and on the outputs of the GR model) were consistent with one another; in particular, GR recall ranked CARE-SID above RQ-KMeans, as the reconstruction view does, which supports the SID-level metric as an intermediate signal. End-to-end GR results will be added in a later version of this paper.

#### Row-budget recall.

Each query $q$ comes with a set $G(q)$ of target documents, which we call its ideal documents (Section [7](#sec:exp){reference-type="ref" reference="sec:exp"} describes how they were obtained). A retrieval view ranks buckets by the cosine similarity between $q$ and a bucket key and then takes documents bucket by bucket until a budget of $N$ document rows is spent. The last bucket is usually consumed only in part. All documents in a bucket share one score, so instead of a random draw we compute the exact expectation under uniform sampling without replacement inside that bucket, as in tie-aware evaluation [mcsherry2008ties]. If the bucket holds $n$ rows, $m\le n$ rows of budget remain when it is reached, and an ideal document has $c$ copies in it, the document is retrieved with probability 
$$
\pi \;=\; 1-\binom{n-c}{m}\Big/\binom{n}{m},
$$
 which reduces to $m/n$ for $c=1$; for example, a document that appears once in a bucket of 100 rows is retrieved with probability 0.1 when 10 rows of budget remain. When an ideal document appears in several buckets, the probabilities of missing it multiply. Recall@$N$ of a query is the expected fraction of $G(q)$ retrieved within $N$ rows; ideal documents that are missing from the evaluation pool still count in the denominator. We report the mean over queries in percent, write @$N$ for Recall@$N$ when the view is clear, and give differences between methods in percentage points (points).

#### Retrieval views.

The views in Table [\[tab:views\]](#tab:views){reference-type="ref" reference="tab:views"} differ only in their buckets and bucket keys. The [raw_dense]{.sans-serif} view ranks every row by $\cos(q,d)$ and serves as an unquantized reference. The *bucketing view* [rawmean_P$\ell$]{.sans-serif} groups documents by their first $\ell$ code digits and keys each bucket by the mean of its original embeddings, so it measures the partition alone. The *reconstruction view* [recon_P3]{.sans-serif} groups documents by full SID and keys each bucket by the mean of its reconstructions, so it measures how much retrieval ability the SID and its reconstruction pathway retain together; [recon_doc]{.sans-serif} ranks the reconstructions row by row. We fixed [recon_P3]{.sans-serif}\@10 as the primary metric before the CARE-LR experiments; the other cutoffs and views are secondary. In our pool a first-level bucket holds about 61 rows on average, so at $N=10$ the one-digit view cannot consume even a typical bucket, while under full SIDs about 98% of rows lie in singleton buckets, so that [rawmean_P3]{.sans-serif} is nearly identical to [raw_dense]{.sans-serif} and [recon_P3]{.sans-serif} to [recon_doc]{.sans-serif}. We therefore read the bucketing view at one- and two-digit prefixes and the reconstruction view at full SIDs. For R3-VAE and the CARE models, the reconstruction uses the continuous rating and reference coefficients of each document, which are not part of the integer SID, whereas the RQ-KMeans reconstruction is the sum of the selected codewords. All methods share the retrieval protocol, but not the amount of information available to the reconstruction.

  View                             Buckets                    Bucket key                          What it measures
  -------------------------------- -------------------------- ----------------------------------- --------------------------------------
  [raw_dense]{.sans-serif}         every row                  original embedding $d$              unquantized reference
  [rawmean_P$\ell$]{.sans-serif}   first $\ell$ code digits   mean of original embeddings         quality of the partition
  [recon_P3]{.sans-serif}          full SID                   mean of reconstructions $\hat{d}$   SID together with its reconstruction
  [recon_doc]{.sans-serif}         every row                  reconstruction $\hat{d}$            reconstruction alone

#### Statistics.

Confidence intervals for differences between methods come from a paired bootstrap with 2,000 resamples over query texts [efron1993bootstrap]; a text in several query segments is resampled as one cluster, and we report 95% percentile intervals, which are conditional on fixed checkpoints and a fixed pool (see Limitations).

# Revisiting Classic SID Construction {#sec:classic}

Before introducing our methods, we revisit the four families of SID construction that we reproduced on the same search document embeddings (Table [\[tab:classic\]](#tab:classic){reference-type="ref" reference="tab:classic"}). Each has a clear strength, but each optimizes a criterion that involves documents only. RQ-KMeans and R3-VAE, the RQ-VAE variant on which CARE-SID builds, also serve as the quantitative baselines in Section [7](#sec:exp){reference-type="ref" reference="sec:exp"}.

#### Residual $k$-means.

RQ-KMeans clusters residuals level by level. With $e_0=d$, 
$$
\begin{gathered}
  s_\ell=\mathop{\mathrm{arg\,min}}_k \lVert e_{\ell-1}-C_\ell[k]\rVert^2,\\
  e_\ell=e_{\ell-1}-C_\ell[s_\ell],\quad \hat{d}=\textstyle\sum_{\ell=1}^{3}C_\ell[s_\ell].
  \end{gathered}
$$
 We fit three global codebooks with distributed $k$-means over the corpus; the second- and third-level codebooks are shared by all documents rather than trained per parent cluster. The method is simple, reproducible and scalable to production corpora, and it initializes the learned methods below. Its limitation lies in the objective: minimizing the mean distortion is not the same as maximizing recall, and dense regions of the embedding distribution turn into hot buckets. Projection variants such as PRQ-KMeans [luo2026prq] give more balanced buckets, but in our runs more balanced bucketing did not by itself improve retrieval, in line with a reproducibility study of SID designs for generative recommendation [chen2026goodsid].

#### RQ-VAE.

RQ-VAE [lee2022rqvae; @rajput2023tiger] places a learned encoder before the residual codebooks and a decoder after them and trains with reconstruction, codebook and commitment losses. The encoding space and the codebooks become learnable, at the cost of low codebook utilization, representation collapse and sensitivity to initialization. More fundamentally, the reconstruction loss asks whether a document can be restored, not whether it should rank above another document for some query. R3-VAE [wan2026r3vae] adds a reference vector and rating residual quantization and trains more stably; CARE-SID builds on this kernel.

#### Res-KmeansFSQ.

Following QARM V2 [xia2026qarmv2], we keep $k$-means for the first two levels and replace the third with finite scalar quantization [mentzer2024fsq]: the residual $e_2$ left after the first two levels is projected to 13 dimensions, squashed by a sigmoid and rounded per dimension, $b=\operatorname{round}(\operatorname{sigmoid}(W e_2))\in\{0,1\}^{13}$, which yields $2^{13}=8192$ codes without learned centroids. A regular lattice does not imply uniform code usage. Each bit is close to balanced on its own, but the bits are correlated, so the combined codes remain unevenly used. In our reproduction, an entropy term on code usage is computed on the hard rounded codes and sends no gradient to the projection, so it can only monitor the imbalance.

#### Third-level capacity balancing.

Capacity balancing post-processes existing SIDs. It fixes the first two digits and reassigns the third within each two-digit prefix according to a target mean bucket size and a hard cap. Our implementation proposes to each document the third-level centers nearest to its original center, accepts documents in two capacity-limited rounds, fills empty slots with the remaining documents and orders documents within a bucket by a hash of their ID. This suppresses hot buckets, but it moves some documents away from their nearest center; consistent with this, WeGR [han2026wegr] finds that third-level balancing raises codebook utilization but leaves the hit rate of generative retrieval relatively low. Moreover, because the assignment depends on the whole batch, a new document cannot reproduce it from the codebooks alone.

  Method               Objective                                         Strength                                                     Limitation for retrieval
  -------------------- ------------------------------------------------- ------------------------------------------------------------ -------------------------------------------------------------------------
  RQ-KMeans            residual distortion, level by level               simple, reproducible, distributed training at corpus scale   ignores queries; dense regions become hot buckets
  RQ-VAE               reconstruction + codebook and commitment losses   learnable encoding space and codebooks                       collapse-prone and sensitive to initialization; ignores queries
  Res-KmeansFSQ        fit to a fixed lattice at level 3                 fixed capacity, no learned centroids                         a uniform lattice does not give uniform code usage
  Capacity balancing   bucket capacity (post-hoc reassignment)           bounds hot buckets                                           moves documents off their nearest center; not reproducible per document

#### Common limitation.

All four criteria are defined on document embeddings alone: geometric distortion, reconstruction error, lattice fit or bucket capacity. Retrieval, in contrast, depends on how a query ranks documents relative to each other. This leads to the two questions behind our methods. CARE-SID asks in which space to quantize, and CARE-LR asks how to preserve the retrieval ranking once documents are quantized.

# CARE-SID: Quantizing in a Retrieval-Aligned Space {#sec:care}

<figure id="fig:care-sid" data-latex-placement="t">

<figcaption>CARE-SID. Dark solid arrows use only the document itself. Along the encoding path, the residual alignment network maps <span class="math inline">\(d\)</span> to <span class="math inline">\(z=\mathop{\mathrm{norm}}(d+f(d))\)</span>, the reference component <span class="math inline">\(v_0\)</span> is removed, and rating residual quantization (gray panel) picks one codeword per level and emits the semantic ID <span class="math inline">\((s_1,s_2,s_3)\)</span>. The reference component and the rating components <span class="math inline">\(v_1,v_2,v_3\)</span> are summed and decoded by <span class="math inline">\(g\)</span> into the reconstruction <span class="math inline">\(\hat d\)</span>. Dashed lines mark the reconstruction, anchor and contrastive losses, each attached to the vector it supervises (the consistency and co-cluster terms of Section <a href="#sec:care-loss" data-reference-type="ref" data-reference="sec:care-loss">5.2</a> are not drawn); queries (orange) pass through the shared <span class="math inline">\(f\)</span> only during training.</figcaption>
</figure>

The document embedding comes from an upstream retrieval model, and quantizing it directly assumes that this space is already the best one to partition. CARE-SID instead quantizes in a learned space (Figure [3](#fig:care-sid){reference-type="ref" reference="fig:care-sid"}). A residual alignment network in front of the quantizer is trained with a query--document contrastive loss so that the quantized space moves toward what retrieval needs, while reconstruction and anchoring keep the space from drifting away from the original embedding or collapsing. Quantization uses the reference vector and rating residual quantization of R3-VAE [wan2026r3vae] with hard top-1 cosine code selection, as in its public implementation.[^1]

## Model {#sec:care-model}

#### Residual alignment network.

The normalized document embedding passes through a two-layer MLP and is added back as a residual, 
$$
\begin{gathered}
  z=\mathop{\mathrm{norm}}\bigl(d+f(d)\bigr),\\
  f(d)=W_2\,\mathop{\mathrm{GELU}}(W_1d+b_1)+b_2,
  \end{gathered}
$$
 with a hidden width of 1024 and $\mathop{\mathrm{norm}}(x)=x/\lVert x\rVert$. The output layer $(W_2,b_2)$ is initialized to zero, so $z=d$ at the start of training. Codebooks fitted earlier on $d$ therefore remain valid when this stage begins, and the space changes gradually as training proceeds. During training, the same network maps each query embedding $q$ to $z_q=\mathop{\mathrm{norm}}(q+f(q))$.

#### Reference removal and rating residual quantization.

A learned unit reference vector $r$ absorbs a direction shared by all documents. Its component is removed, and the remainder is quantized over three levels. At each level the residual is normalized, the codeword with the largest cosine is selected, and the projection of the residual onto that codeword is subtracted: 
$$
\begin{aligned}
  v_0 &= (z^{\top}r)\,r,\quad e_0 = z-v_0,\\
  \bar e_{\ell-1} &= \mathop{\mathrm{norm}}(e_{\ell-1}),\quad s_\ell = \mathop{\mathrm{arg\,max}}_k\, \bar e_{\ell-1}^{\top}c_{\ell,k},\\
  \rho_\ell &= \bar e_{\ell-1}^{\top}c_{\ell,s_\ell},\quad v_\ell = \rho_\ell\,c_{\ell,s_\ell},\\
  e_\ell &= \bar e_{\ell-1}-v_\ell,\qquad \ell=1,2,3,
\end{aligned}
$$
 where the codewords $c_{\ell,k}$ are the normalized rows of the codebook $C_\ell$, and $\rho_\ell$, the cosine between the normalized residual and the selected codeword, is called the rating. Unlike $k$-means, which subtracts a centroid, rating quantization subtracts a projection and operates on normalized residuals at every level. The reference direction does not occupy an SID position. The output $\rho_\ell c_{\ell,s_\ell}$ is differentiable with respect to the selected codeword and to the input, so training needs no straight-through estimator. The SID is $(s_1,s_2,s_3)$; the rating and reference coefficients vary with the document, are not part of the SID, and allow two documents with the same SID to have different reconstructions.

#### Reconstruction head.

The reference and rating components are summed and decoded by a $256\to1024\to256$ MLP $g$ with ReLU, 
$$
\hat{d}=\mathop{\mathrm{norm}}\bigl(g(t)\bigr),\quad t=v_0+v_1+v_2+v_3.
$$
 Encoding a document into its SID needs only the alignment network, the reference vector and the three codebooks (Algorithm [\[alg:encode\]](#alg:encode){reference-type="ref" reference="alg:encode"}); the head is used only for training and for the reconstruction view.

embedding $d$; alignment network $f$; reference $r$; codebooks $C_1,C_2,C_3$ with normalized rows $c_{\ell,k}$ SID $(s_1,s_2,s_3)$ and components $v_0,\dots,v_3$ $z\gets\mathop{\mathrm{norm}}(d+f(d))$;$v_0\gets(z^{\top}r)\,r$;$e_0\gets z-v_0$ $\bar e_{\ell-1}\gets\mathop{\mathrm{norm}}(e_{\ell-1})$;$s_\ell\gets\mathop{\mathrm{arg\,max}}_k \bar e_{\ell-1}^{\top}c_{\ell,k}$ $\rho_\ell\gets \bar e_{\ell-1}^{\top}c_{\ell,s_\ell}$;$v_\ell\gets\rho_\ell\,c_{\ell,s_\ell}$;$e_\ell\gets \bar e_{\ell-1}-v_\ell$ $(s_1,s_2,s_3)$ and $(v_0,v_1,v_2,v_3)$

## Training objective {#sec:care-loss}

The reconstruction, anchor, consistency and co-cluster terms are computed on batches of documents; the contrastive term is computed on batches of positive query--document pairs: 
$$
\begin{aligned}
  \mathcal{L} &= \mathcal{L}_{\mathrm{rec}}+\beta\,\mathcal{L}_{\mathrm{anchor}}+\gamma\,\mathcal{L}_{\mathrm{NCE}}\\
  &\quad+\lambda_1\mathcal{L}_{\mathrm{cons}}+\lambda_2\mathcal{L}_{\mathrm{cl}},\\
  \mathcal{L}_{\mathrm{rec}}&= 1-\cos(d,\hat{d}),\quad \mathcal{L}_{\mathrm{anchor}}=1-\cos(z,d),\\
  \mathcal{L}_{\mathrm{NCE}}&= -\frac{1}{2B}\sum_{i=1}^{B}\Bigl[\log\frac{e^{\sigma_{ii}/\tau}}{\sum_j e^{\sigma_{ij}/\tau}}\\
  &\qquad\qquad\quad+\log\frac{e^{\sigma_{ii}/\tau}}{\sum_j e^{\sigma_{ji}/\tau}}\Bigr],\\
  \sigma_{ij} &= \cos(z_{q_i},z_{d_j}).
\end{aligned}
$$
 The reconstruction target is the original embedding $d$, not the aligned $z$, so the alignment network cannot lower the reconstruction loss by collapsing the aligned space. The anchor loss keeps $z$ close to $d$. The contrastive loss is a bidirectional InfoNCE [oord2018cpc] over $B$ positive pairs, with the other documents and queries in the batch as negatives, applied to the aligned vectors *before* quantization. The consistency loss follows the R3-VAE implementation and compares the reference-removed input with the cumulative quantization, 
$$
\mathcal{L}_{\mathrm{cons}}=\frac{1}{3}\sum_{\ell=1}^{3}\Bigl[1-\cos\Bigl(e_0,\sum_{\ell'=0}^{\ell}v_{\ell'}\Bigr)\Bigr].
$$
 The soft co-cluster loss, a differentiable first-level relaxation of the semantic-cohesion measure of R3-VAE [wan2026r3vae], encourages documents whose original embeddings are similar to share a first-level bucket: with soft assignments $w_i=\mathop{\mathrm{softmax}}_k\bigl(\cos(e_{0,i},c_{1,k})/\tau_c\bigr)$ and co-assignment weights $P_{ij}=w_i^{\top}w_j$ in a batch, 
$$
\mathcal{L}_{\mathrm{cl}}= 1-\frac{\sum_{i\neq j}P_{ij}\cos(d_i,d_j)}{\sum_{i\neq j}P_{ij}},
$$
 where $e_0$ is treated as a constant, so this term updates only the first-level codebook. We use $\beta=1.0$, $\gamma=0.03$, $\lambda_1=0.1$, $\lambda_2=0.01$, $\tau=0.1$ and $\tau_c=0.07$, with 2,048 documents and 8,192 positive pairs per step.

## Staged warm start {#sec:care-stages}

CARE-SID is trained in three stages, each initialized from the previous one. Stage 1 fits RQ-KMeans codebooks on the corpus. Stage 2 trains an R3-VAE (reference vector, rating codebooks and reconstruction head, with $\mathcal{L}_{\mathrm{rec}}+\lambda_1\mathcal{L}_{\mathrm{cons}}+\lambda_2\mathcal{L}_{\mathrm{cl}}$) starting from the $k$-means codebooks. Stage 3 adds the zero-initialized alignment network together with the anchor and contrastive losses and trains the full objective of Eq. [\[eq:care-loss\]](#eq:care-loss){reference-type="eqref" reference="eq:care-loss"}. Because $z=d$ at initialization, Stage 3 begins exactly at the Stage 2 model. Stages 2 and 3 are each trained for 20 epochs with AdamW (learning rate $5\times10^{-4}$, weight decay $10^{-5}$; Table [1](#tab:hparams){reference-type="ref" reference="tab:hparams"} in Appendix [10](#app:hparams){reference-type="ref" reference="app:hparams"}).

## Design analysis {#sec:care-design}

Each of the following choices is backed by a controlled comparison in an earlier development round, which used a different document embedding, smaller codebooks (1024, 512 and 128 codewords per level) and, apart from the warm-start comparison, no reference vector. These comparisons motivate the design; they are not results in the setting of Section [7](#sec:exp){reference-type="ref" reference="sec:exp"}.

- **Warm start.** Randomly initialized codebooks collapse quickly, with ICR around 0.15; the staged warm start avoids this.

- **Contrast before quantization.** In a variant without the alignment network, a contrastive loss on the quantized output can move only the codebooks, and it pushed many documents into the same buckets: ICR fell from 0.856 to 0.544. Applied to $z$ before quantization and combined with the anchor loss, the contrastive loss does not cause this. WeGR [han2026wegr] likewise applies its contrastive objectives before quantization, so as not to force dissimilar items into the same SID.

- **Strong anchoring.** Lowering $\beta$ from 1.0 to 0.1 let the alignment network move the space too far: ICR fell from 0.850 to 0.794 and retrieval metrics dropped with it.

- **A small co-cluster weight.** Raising $\lambda_2$ from 0.01 to 0.1 merged too many buckets and hurt overall results.

Beyond these design choices, all query and document embeddings used in training and evaluation must share one embedding space with the Stage 1 codebooks. A mismatch is silent, because dimensions, data fields and loss curves all look normal, so before training and evaluation we compute the mean cosine between the embeddings and their reconstructions by these codebooks and abort if it is below 0.70.

# CARE-LR: Preserving the Ranking after Quantization {#sec:carelr}

## Motivation

The reconstruction loss of CARE-SID is computed document by document: each document is compared only with its own reconstruction. Retrieval, however, depends on the relative order of several candidates for the same query. Two documents that each move only slightly can swap a decisive pair, and two reconstructions with the same per-document error can affect the ranking very differently (Figure [4](#fig:kl){reference-type="ref" reference="fig:kl"}). We also tried to constrain the discrete codes directly, for example by asking relevant documents of a query to share prefixes; this easily over-merges buckets, and in one extreme setting the number of first-level codewords in use dropped from 16,305 to 9,069 while retrieval became worse. CARE-LR therefore supervises the reconstruction pathway: it constrains the scores between a query and the reconstructions and keeps the document-only encoding interface unchanged.

<figure id="fig:kl" data-latex-placement="t">
<embed src="figures/kl_example.pdf" />
<figcaption>Same reconstruction error, different ranking. Bars are softmax probabilities over three candidates A, B and C for one query, computed from the listed cosines with <span class="math inline">\(\tau=0.05\)</span>: the teacher <span class="math inline">\(p\)</span> uses the original embeddings and the student <span class="math inline">\(u\)</span> a reconstruction. Both reconstructions can have the same per-document error, but reconstruction 2 swaps A and B. A per-document loss cannot tell them apart; the listwise KL can.</figcaption>
</figure>

## Listwise distribution distillation

Each training query comes with a list of candidate documents. Up to 32 candidates are drawn from real search-funnel lists by round-robin over five source categories: two from the fine-ranking stage (documents labeled positive, and the remaining ones), documents from the top and from the bottom of the coarse-ranking list, and randomly sampled documents. We then add up to 16 approximate nearest neighbors of the query in the original embedding space and up to 16 random documents, both drawn from a pool of background documents sampled uniformly from the corpus, and remove duplicate document IDs. On this list, the teacher distribution is given by the query's cosines with the original embeddings and the student distribution by its cosines with the reconstructions: 
$$
\begin{aligned}
  p_j &= \mathop{\mathrm{softmax}}_j\bigl(\cos(q,d_j)/\tau\bigr),\\
  u_j &= \mathop{\mathrm{softmax}}_j\bigl(\cos(q,\hat{d}_j)/\tau\bigr),\\
  \mathcal{L}_{\mathrm{KL}}&= \mathbb{E}_q\sum_j p_j\log\frac{p_j}{u_j},\\
  \mathcal{L}_{\mathrm{rec}}&= \mathbb{E}_d\bigl[1-\cos(d,\hat{d})\bigr],\\
  \mathcal{L} &= \mathcal{L}_{\mathrm{rec}}+0.1\,\mathcal{L}_{\mathrm{KL}},\qquad \tau=0.05.
\end{aligned}
$$
 The teacher depends only on cosines of the original embeddings. List positions, ranker scores, relevance grades and clicks are never used as targets; the candidate sources only stratify sampling, so that each list contains both strong competitors and easy documents. Because the KL is normalized within a list, it constrains the relative score gaps between candidates rather than each cosine separately. The reconstruction loss is computed on background documents and keeps the reconstruction from degrading over the document distribution as a whole.

## Layer-resolved reconstruction head

The CARE-SID head adds the four components before mapping them, so the corrections made by the second and third levels cannot be told apart once summed. CARE-LR keeps the summed path and adds three maps of component differences: 
$$
\begin{aligned}
  \text{CARE-SID:}\quad h &= Wt+b,\\
  \text{CARE-LR:}\quad h &= Wt+A_0(v_0-v_1)\\
  &\quad+A_2(v_2-v_1)\\
  &\quad+A_3(v_3-v_1)+b,\\
  \text{both:}\quad \hat{d}&= \mathop{\mathrm{norm}}\bigl(W_o\mathop{\mathrm{ReLU}}(h)+b_o\bigr),
\end{aligned}
$$
 where $t=v_0+v_1+v_2+v_3$, $(W,b)$ and $(W_o,b_o)$ are the two layers of the CARE-SID head $g$, and $W,A_0,A_2,A_3\in\mathbb{R}^{1024\times256}$. This is equivalent to giving each component its own first-layer matrix ($W+A_0$ for $v_0$, $W+A_2$ and $W+A_3$ for $v_2,v_3$, and $W-A_0-A_2-A_3$ for $v_1$). The three new maps are initialized to zero and all other parameters are copied from CARE-SID, so that, as with the function-preserving transformations of Net2Net [chen2016net2net], training starts from exactly the CARE-SID function. The new maps add 786,432 parameters. For example, two documents with the same reference component and rating components $(v_1,v_2,v_3)$ and $(v_1,v_2+\delta,v_3-\delta)$ have the same sum $t$ and are indistinguishable to the summed head, whereas the layer-resolved head maps them to first-layer pre-activations $h$ that differ by $(A_2-A_3)\delta$ and can therefore tell whether a correction came from the second or the third level.

## Training

<figure id="fig:care-lr" data-latex-placement="t">

<figcaption>CARE-LR. (a) SIDs come from the document alone: the frozen CARE-SID path (<span class="math inline">\(f\)</span>, <span class="math inline">\(r\)</span>, <span class="math inline">\(C_1\)</span>) is followed by the trainable codebooks <span class="math inline">\(C_2\)</span> and <span class="math inline">\(C_3\)</span>, so the encoding interface is unchanged. The layer-resolved head adds zero-initialized maps <span class="math inline">\(A_0,A_2,A_3\)</span> of component differences to the summed path <span class="math inline">\(Wt\)</span>. (b) For each training query, the candidates (from search-funnel lists, whose five source categories only stratify sampling, plus nearest neighbors and random documents) give a teacher distribution from the original embeddings and a student one from the reconstructions; the KL aligns them, and the reconstruction loss on background documents keeps the head faithful.</figcaption>
</figure>

CARE-LR starts from CARE-SID and freezes the alignment network, the reference vector and the first-level codebook; it updates the second- and third-level codebooks and the reconstruction head (Figure [5](#fig:care-lr){reference-type="ref" reference="fig:care-lr"}). Code selection remains hard top-1 at every level. Gradients reach the selected codewords through the ratings in Eq. [\[eq:rating\]](#eq:rating){reference-type="eqref" reference="eq:rating"}, so when $C_2$ and $C_3$ move, the code boundaries move with them and the last two digits of some documents can change. The first digit cannot change, because everything it depends on is frozen. Each step draws a batch of background documents for $\mathcal{L}_{\mathrm{rec}}$ and a batch of queries with their candidate lists for $\mathcal{L}_{\mathrm{KL}}$ (Algorithm [\[alg:lr\]](#alg:lr){reference-type="ref" reference="alg:lr"}). We train for 1,000 steps with Adam (learning rate $10^{-4}$, gradient norm clipped at 5). Every 100 steps, we evaluate the criterion $(1-\overline{\cos}(d,\hat{d}))+0.1\,\mathcal{L}_{\mathrm{KL}}$ on 8,192 held-out background documents and 256 development queries and keep the checkpoint with the lowest criterion among those whose held-out reconstruction cosine is at most 0.001 below that of the starting model; step 0 is eligible. Held-out documents are excluded from all training lists, and neither training nor checkpoint selection uses the ideal sets or their recall. Training queries that match or closely resemble an evaluation query are removed, and candidate lists and background documents exclude the documents of the evaluation pool, the ideal documents and their near-duplicates.

CARE-SID model with frozen $f$, $r$, $C_1$; trainable $C_2$, $C_3$ and reconstruction head; $\tau=0.05$ Sample 512 background documents and reconstruct them with Algorithm [\[alg:encode\]](#alg:encode){reference-type="ref" reference="alg:encode"} and the head $\mathcal{L}_{\mathrm{rec}}\gets\operatorname{mean}_d\bigl(1-\cos(d,\hat{d})\bigr)$ Sample 8 training queries; give each a deduplicated candidate list of $\le32$ funnel documents (round-robin over sources), $\le16$ nearest neighbors and $\le16$ random documents $p\gets\mathop{\mathrm{softmax}}(\cos(q,d_j)/\tau)$ $u\gets\mathop{\mathrm{softmax}}(\cos(q,\hat{d}_j)/\tau)$ $\mathcal{L}_{\mathrm{KL}}\gets\operatorname{mean}_q\mathop{\mathrm{KL}}(p\,\Vert\,u)$;$\mathcal{L}\gets\mathcal{L}_{\mathrm{rec}}+0.1\,\mathcal{L}_{\mathrm{KL}}$ Clip the gradient norm at 5 and take an Adam step on $C_2$, $C_3$ and the head

# Experiments {#sec:exp}

The experiments ask how much CARE-SID and CARE-LR improve retrieval over RQ-KMeans and R3-VAE, where the gain of CARE-LR over CARE-SID comes from and whether it changes the partition that a GR model consumes, and how the gain of CARE-SID over R3-VAE depends on the document embedding.

## Setup

#### Data.

The models are trained on production-scale document embeddings and positive query--document pairs from our video search service. The evaluation pool, shared by all methods, contains 1,001,700 document rows, one per document (so $c=1$ in Eq. [\[eq:pi\]](#eq:pi){reference-type="eqref" reference="eq:pi"}): documents sampled at random from the service, to which the ideal documents of the evaluation queries were added. The queries form four segments. In the general and long-tail segments, the ideal documents were annotated manually; in the high-click and high-exposure segments, which consist of queries with many clicks or exposures over seven days, they are derived from user behavior. Queries without an available embedding are dropped, which leaves 704, 292, 995 and 999 evaluable queries (2,990 in total); results are averaged over all segment--query pairs, so each segment is weighted by its number of queries. The few ideal documents without an available embedding are absent from the pool but remain in the denominator of recall, so no method can reach 100%. Every method encodes the pool with its own tokenizer; queries keep their original embeddings, are neither passed through the alignment network nor quantized, and are compared with the bucket keys by cosine similarity.

#### Methods.

RQ-KMeans and R3-VAE are the baselines, and CARE-SID and CARE-LR are our methods. The two baselines are the models after Stages 1 and 2 of the staged warm start of CARE-SID (Section [5.3](#sec:care-stages){reference-type="ref" reference="sec:care-stages"}), so the difference between R3-VAE and CARE-SID measures Stage 3 as a whole: the alignment network, the anchor and contrastive losses, and 20 further epochs of training. The CARE-LR ablations are initialized from the same CARE-SID checkpoint and trained for 1,000 steps with the same data order, candidates and selection rule. All results in Table [\[tab:main\]](#tab:main){reference-type="ref" reference="tab:main"} except R3-VAE come from the same evaluation code, pool and queries; the two arms without the KL were evaluated in a second run. R3-VAE comes from an earlier evaluation on the same pool and queries, which drew rows inside the partially consumed bucket once at random instead of using Eq. [\[eq:pi\]](#eq:pi){reference-type="eqref" reference="eq:pi"} and recorded recall to four decimal places. The same CARE-SID model agrees between the two evaluations to within 0.01 points at Recall@10, \@50 and \@100.

#### Scale of the CARE-LR experiments.

CARE-SID is trained at production scale, whereas the CARE-LR results in this version come from a small-scale pilot: its training queries and candidate lists are drawn from about one million search-funnel lists, and each run lasts 1,000 steps with 8 queries and 512 background documents per step. The CARE-LR numbers below are therefore a first validation of the method. We will update them with larger-scale training in a later version.

## Main results

+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| Method                     | Description                          | \@5        | \@10       | \@20       | \@30       | \@50            | \@100      |
+:===========================+:=====================================+===========:+===========:+===========:+===========:+================:+===========:+
| *Baselines*                                                                                                                                          |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| RQ-KMeans                  | three-level residual $k$-means       | 53.71      | 62.75      | 69.70      | 73.14      | 77.34           | 82.11      |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| R3-VAE$^\dagger$           | reference + rating residual quant.   | 56.02      | 65.15      | 72.20      | 75.67      | 79.58           | 83.91      |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| *Ours*                                                                                                                                               |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| **CARE-SID**               | alignment net + anchored contrastive | 56.09      | 65.23      | 72.35      | 75.92      | 80.24           | 84.43      |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| **CARE-LR**                | CARE-SID + listwise reconstruction   | 56.72      | 66.09      | 72.88      | 76.30      | 80.46           | 84.74      |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| CARE-LR $-$ RQ-KMeans      | paired difference (points)           | **+3.01**  | **+3.34**  | **+3.18**  | **+3.15**  | **+3.12**       | **+2.62**  |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| CARE-LR $-$ CARE-SID       | paired difference (points)           | **+0.63**  | **+0.86**  | **+0.53**  | **+0.37**  | +0.21$^{\circ}$ | **+0.31**  |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| *CARE-LR ablations (each initialized from CARE-SID and trained for 1,000 steps)*                                                                     |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| Summed head, no KL         | without KL and layer-resolved head   | 56.14      | 65.28      | 72.39      | 75.89      | 80.18           | 84.41      |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| Summed head + KL           | without layer-resolved head          | 56.64      | 65.97      | 72.80      | 76.23      | 80.48           | 84.66      |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| Layer-resolved head, no KL | without KL                           | 56.11      | 65.24      | 72.39      | 75.92      | 80.18           | 84.41      |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+
| Frozen codebooks           | head only; SIDs unchanged            | 56.74      | 66.12      | 72.88      | 76.35      | 80.46           | 84.72      |
+----------------------------+--------------------------------------+------------+------------+------------+------------+-----------------+------------+

<figure id="fig:results" data-latex-placement="t">
<embed src="figures/results.pdf" />
<figcaption>Reconstruction-view Recall@<span class="math inline">\(N\)</span>. (a) Gains of R3-VAE, CARE-SID and CARE-LR over RQ-KMeans; the band is the paired 95% CI of CARE-LR (R3-VAE<span class="math inline">\(^\dagger\)</span>, from the earlier evaluation, has no paired interval). (b) Paired difference between CARE-LR and CARE-SID with 95% CIs; filled markers denote intervals that exclude zero.</figcaption>
</figure>

Table [\[tab:main\]](#tab:main){reference-type="ref" reference="tab:main"} and Figure [6](#fig:results){reference-type="ref" reference="fig:results"} show that both of our methods improve on RQ-KMeans by more than two points at every reported cutoff, and that CARE-LR also improves on R3-VAE. CARE-SID reaches 65.23% [recon_P3]{.sans-serif}\@10, 2.48 points above RQ-KMeans. CARE-LR reaches 66.09%, 3.34 points above RQ-KMeans (95% CI \[+2.30, +4.36\]), and the paired interval of its gain over RQ-KMeans excludes zero at every reported cutoff. R3-VAE, the quantization kernel of CARE-SID, is close to CARE-SID at \@10 and 0.5--0.7 points lower at \@50 and \@100; with listwise distillation, CARE-LR exceeds R3-VAE by 0.94 points at \@10. Section [7.5](#sec:exp-emb){reference-type="ref" reference="sec:exp-emb"} shows that the gain of CARE-SID over R3-VAE is considerably larger when the document embedding has not been trained on search data.

CARE-LR improves on CARE-SID by 0.86 points at \@10 (\[+0.55, +1.19\]) and by 0.31 points at \@100 (\[+0.12, +0.51\]); the improvement is concentrated in the head of the ranking. The row-level reconstruction view gives the same conclusion: [recon_doc]{.sans-serif}\@10 rises from 65.22% to 66.10%.

## Ablations: where the gain of CARE-LR comes from

<figure id="fig:ablation" data-latex-placement="t">
<embed src="figures/ablation.pdf" />
<figcaption>Effects on <span class="sans-serif">recon_P3</span>@10 with paired 95% CIs. Rows 1–2: adding the listwise KL to each head; rows 3–4: layer-resolved minus summed head; row 5: the head <span class="math inline">\(\times\)</span> KL interaction, bootstrapped directly on the per-query double differences of the <span class="math inline">\(2\times2\)</span> design. Filled markers denote intervals that exclude zero.</figcaption>
</figure>

CARE-LR adds the listwise KL and the layer-resolved head and lets the second- and third-level codebooks move. The lower block of Table [\[tab:main\]](#tab:main){reference-type="ref" reference="tab:main"} removes these changes singly and in combination: its first three rows form, together with CARE-LR, a $2\times2$ design (head structure $\times$ use of the KL) whose effects are shown in Figure [7](#fig:ablation){reference-type="ref" reference="fig:ablation"}, and its last row freezes the codebooks. In this design, both arms trained with the reconstruction loss alone were selected at step 200 and both arms trained with the KL at step 300, so no arm was selected at its starting point. Adding the KL raises [recon_P3]{.sans-serif}\@10 from 65.28% to 65.97% (+0.70, \[+0.39, +1.02\]) with the summed head and from 65.24% to 66.09% (+0.85, \[+0.52, +1.19\]) with the layer-resolved head; for both heads the intervals exclude zero at every cutoff from $N=1$ to $N=100$. The head structure on its own matters less: with the KL, the layer-resolved head is 0.12 points above the summed head (\[$-$`<!-- -->`{=html}0.10, +0.33\]), and the interaction is +0.15 points (\[$-$`<!-- -->`{=html}0.07, +0.36\]), both with intervals that include zero. **The gain of CARE-LR over CARE-SID comes mainly from the listwise distillation.**

The frozen-codebook arm trains only the layer-resolved head, with the same objective and budget as CARE-LR, so every document keeps the SID assigned by CARE-SID; CARE-LR minus this arm isolates the effect of updating the codebooks. It reaches 66.12%, on par with the full CARE-LR (difference $-$`<!-- -->`{=html}0.03, \[$-$`<!-- -->`{=html}0.12, +0.05\]). In this pilot, the improvement is therefore realized through the reconstruction pathway, and updating the codebooks brought no additional measurable gain.

## Bucket structure

The bucketing views depend only on the partition induced by the integer SIDs, which is what a GR model consumes. The reconstruction-view gains of CARE-LR leave the bucketing quality of this partition nearly unchanged. Because CARE-LR freezes the alignment network, the reference vector and the first-level codebook, its one-digit buckets are identical to those of CARE-SID, and at two- and three-digit prefixes the bucketing-view recall of the two models differs by at most 0.02 points at every cutoff up to $N=100$. Downstream models that consume integer SIDs therefore see a prefix tree of essentially the same bucketing quality, although the last two digits of some documents change (Section [8](#sec:deploy){reference-type="ref" reference="sec:deploy"}). Compared with RQ-KMeans, the jointly evaluated baseline, the one-digit bucketing of CARE-SID is better, with [rawmean_P1]{.sans-serif}\@100 of 50.94% versus 48.43% (+2.51 points), and at two-digit prefixes the two are close, with RQ-KMeans ahead by 0.1 to 0.8 points.

## Effect of the document embedding {#sec:exp-emb}

How much the contrastive alignment of CARE-SID can add depends strongly on the document embedding. Our first experiments used a general multimodal embedding that had not been trained on search query--document data; the current system uses a search-tuned retrieval embedding, trained contrastively on search data of the same service. We trained R3-VAE and CARE-SID on each embedding with the same codebook sizes and hyperparameters, on training documents and query--document pairs sampled separately for each embedding, and evaluated them on the same document pool, queries and ideal sets (Table [\[tab:emb\]](#tab:emb){reference-type="ref" reference="tab:emb"}, Figure [8](#fig:emb){reference-type="ref" reference="fig:emb"}).

+-------------------------------+--------------+------------------------------------+-----------------------------+
|                               |              | Recall@10 (%)                      | CARE-SID $-$ R3-VAE         |
+:==============================+=============:+===============:+=======:+=========:+========:+========:+========:+
| 3-5(lr)6-8 Document embedding | $q$--$d$ gap | raw$^\ddagger$ | R3-VAE | CARE-SID | \@10    | \@50    | \@100   |
+-------------------------------+--------------+----------------+--------+----------+---------+---------+---------+
| General multimodal            | 0.27         | 55.65          | 25.45  | 27.55    | +2.10   | +3.15   | +3.42   |
+-------------------------------+--------------+----------------+--------+----------+---------+---------+---------+
| Search-tuned (current)        | 0.70         | 88.14          | 65.15  | 65.22    | +0.07   | +0.67   | +0.51   |
+-------------------------------+--------------+----------------+--------+----------+---------+---------+---------+

<figure id="fig:emb" data-latex-placement="t">
<embed src="figures/vectors.pdf" />
<figcaption>Two document embeddings under the same pool, queries, codebook sizes and hyperparameters. (a) Recall@10 of the embedding itself (<span class="math inline">\(^\ddagger\)</span><span class="sans-serif">rawmean_P3</span>, see Table <a href="#tab:emb" data-reference-type="ref" data-reference="tab:emb">[tab:emb]</a>) and reconstruction-view Recall@10 of R3-VAE and CARE-SID: changing the embedding moves recall far more than changing the quantizer. (b) Gain of CARE-SID over R3-VAE in reconstruction-view recall (points). Both panels use the earlier evaluation protocol (Table <a href="#tab:emb" data-reference-type="ref" data-reference="tab:emb">[tab:emb]</a>); for the search-tuned embedding the R3-VAE and CARE-SID markers in (a) overlap.</figcaption>
</figure>

On the general multimodal embedding, the alignment stage of CARE-SID gives a clear gain: CARE-SID exceeds R3-VAE by 2.10, 3.15 and 3.42 points at Recall@10, \@50 and \@100. On the search-tuned embedding the gain narrows to 0.07, 0.67 and 0.51 points, and at \@10 the two models are on par. We attribute the difference to how well the embedding already separates relevant from random query--document pairs. In the general embedding, a random query--document pair already has a mean cosine of 0.44, and positive pairs exceed this by only 0.27; the search-tuned embedding has been trained contrastively on the same kind of data and reaches a gap of 0.70. The upstream model has already done much of the alignment that CARE-SID's contrastive loss would add, and less signal is left for it: the InfoNCE loss starts at 2.17 instead of 4.05 and decreases by 0.08 instead of 0.30 over 20 epochs.

The choice of embedding matters far more than the choice of quantizer. Moving from the general to the search-tuned embedding raises the [recon_P3]{.sans-serif}\@10 of CARE-SID from 27.55% to 65.22% and the retrieval ability of the embedding itself from 55.65% to 88.14%, whereas different quantizers on the same embedding differ by a few points. In our system, improving the retrieval quality of the embedding before building SIDs was the step with the largest return. @penha2025joint observe a related effect in joint search and recommendation: semantic IDs built from search-tuned embeddings give about five times the search recall of semantic IDs built from content embeddings.

# Deployment in Video Search {#sec:deploy}

CARE-SID is applied in the generative retrieval stage of an industrial video search system (Figure [2](#fig:overview){reference-type="ref" reference="fig:overview"}). Offline, every video's document embedding is encoded into a three-digit SID with Algorithm [\[alg:encode\]](#alg:encode){reference-type="ref" reference="alg:encode"}, and a mapping from SIDs to document IDs is maintained; new videos are encoded incrementally with the same weights. Encoding needs only the alignment network, the reference vector and the three codebooks; the reconstruction head is not served. Online, the GR model reads the query and the SID sequence of the user's previously clicked videos and generates the SID of a target video digit by digit, 
$$
P(s_1,s_2,s_3\mid q,H)=\prod_{\ell=1}^{3}P(s_\ell\mid q,H,s_{<\ell}),
$$
 where $H$ is the user history and each level uses its own code tokens. Decoding is constrained by a prefix tree of valid SIDs, and generated SIDs are mapped back to videos; when an SID holds several videos, they are taken in order of relevance within the bucket.

CARE-LR keeps the CARE-SID encoding interface and leaves the first digit of every video unchanged, since everything that digit depends on is frozen. Because it updates the second- and third-level codebooks, some videos receive new second or third digits, so deploying it requires refreshing the SID mapping together with the training labels and user histories of the GR model.

# Conclusion {#sec:conclusion}

An SID tokenizer bounds what generative retrieval can recall, yet common SID constructions optimize criteria defined on document embeddings alone and leave uncontrolled where the quantization loss falls. We built and judged SID tokenizers by query--document retrieval instead, while still encoding every document from its own embedding. CARE-SID quantizes in a retrieval-aligned space: it places a zero-initialized residual alignment network, trained with anchored contrastive learning, in front of the rating residual quantizer of R3-VAE, improves reconstruction-view Recall@10 by 2.48 points over RQ-KMeans, and is deployed in the generative retrieval stage of an industrial video search system. CARE-LR distills the candidate distributions of the original embedding into the SID reconstructions; this listwise distillation accounts for most of its further gain of 0.86 points, for a total of 3.34 points over RQ-KMeans. The contrastive alignment pays off most when the embedding has not been trained on search data, and the choice of embedding moves SID recall far more than the choice of quantizer. Next, we will train CARE-LR at a larger scale, let the listwise signal reshape the discrete codes as well, so that the ranking knowledge of the embedding reaches the GR model through the integer SIDs themselves, and report end-to-end results of the GR model.

# Limitations {#limitations .unnumbered}

All results are offline and measured at the SID level. CARE-LR has so far been trained only in the small-scale pilot described in Section [7](#sec:exp){reference-type="ref" reference="sec:exp"}; end-to-end results of the GR model and CARE-LR results with larger-scale training will be added in a later version. The confidence intervals reflect query sampling only, not training-seed variation, and are not corrected for multiple comparisons. The ideal sets were also used in earlier development rounds and are therefore not a fresh blind test. The reconstruction view of R3-VAE and the CARE models uses per-document rating and reference coefficients that are not part of the integer SID, so for these models it is not determined by the SID that a GR model generates. The gains of CARE-LR in this pilot are realized mainly through the reconstruction pathway, and their benefit for a GR model that consumes integer SIDs remains to be confirmed end to end. The R3-VAE baseline and the embedding comparison come from an earlier evaluation on the same pool and queries, and the design analysis of Section [5.4](#sec:care-design){reference-type="ref" reference="sec:care-design"} comes from an earlier round with a different embedding and smaller codebooks.

# Hyperparameters {#app:hparams}

                   Stage 2: R3-VAE                                                                                 Stage 3: CARE-SID                                                                            CARE-LR
  ---------------- ----------------------------------------------------------------------------------------------- -------------------------------------------------------------------------------------------- ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Initialization   RQ-KMeans codebooks (Stage 1)                                                                   Stage 2 model; zero-initialized output layer of $f$                                          CARE-SID; zero-initialized $A_0,A_2,A_3$
  Trainable        codebooks, reference vector, reconstruction head                                                all of Stage 2 and the alignment network $f$ (hidden width 1024, GELU)                       $C_2$, $C_3$, reconstruction head
  Objective        $\mathcal{L}_{\mathrm{rec}}+0.1\,\mathcal{L}_{\mathrm{cons}}+0.01\,\mathcal{L}_{\mathrm{cl}}$   Stage 2 objective $+\,1.0\,\mathcal{L}_{\mathrm{anchor}}+0.03\,\mathcal{L}_{\mathrm{NCE}}$   $\mathcal{L}_{\mathrm{rec}}+0.1\,\mathcal{L}_{\mathrm{KL}}$
  Temperatures     $\tau_c=0.07$                                                                                   $\tau=0.1$ (InfoNCE), $\tau_c=0.07$                                                          $\tau=0.05$
  Batch            2,048 documents                                                                                 2,048 documents and 8,192 positive pairs                                                     documents and 8 queries ($\le64$ candidates each)
  Optimizer        AdamW, lr $5\times10^{-4}$, weight decay $10^{-5}$                                              AdamW, lr $5\times10^{-4}$, weight decay $10^{-5}$                                           Adam, lr $10^{-4}$, no weight decay, gradient norm clipped at 5
  Schedule         20 epochs                                                                                       20 epochs                                                                                    ,000 steps; validation every 100 steps
  Checkpoint       last epoch                                                                                      last epoch                                                                                   $(1-\overline{\cos})+0.1\,\mathcal{L}_{\mathrm{KL}}$ on 8,192 held-out documents and 256 development queries; held-out reconstruction cosine may drop by at most 0.001

  : Training configuration. All stages use $D=256$ and codebooks of sizes 16384, 4096 and 2048 with hard top-1 selection. {#tab:hparams}

[^1]: <https://github.com/wwqq/R3-VAE>
