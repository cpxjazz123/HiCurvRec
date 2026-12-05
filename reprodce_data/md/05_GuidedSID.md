# Introduction

A now-standard paradigm for large-scale recommendation replaces an item's atomic ID with a *Semantic ID (SID)*: a short tuple of discrete codes $(c_0, c_1, \dots, c_{L-1})$ produced by a residual-quantized autoencoder over a content embedding of the item [tiger]. A sequence model is then trained to *generate* the SID of the next relevant item token-by-token, so retrieval becomes autoregressive decoding over a small vocabulary rather than a dot-product search over millions of items. The appeal is threefold: the SID is compact and shareable; semantically similar items share SID *prefixes* (coarse-to-fine), aiding long-tail generalization; and a large language model (LLM) can consume and produce SIDs as ordinary tokens, unifying reasoning and retrieval.

Autoregressive SID generation predicts $c_0$ first, then $c_1 \mid c_0$, and so on. A wrong $c_0$ sends decoding down the wrong branch of the SID tree and corrupts every subsequent code; the coarse level therefore dominates end-to-end quality. Yet in the standard reconstruction-only RQ-VAE, $c_0$ is an *arbitrary geometric split* of embedding space with no semantic identity. That space is produced by a multimodal encoder, so the split can turn on signal that never reaches the retriever: from the user's history alone, the model must still infer which region of that latent space an item falls into---a hard, opaque prediction.

The deeper problem is a *double* misalignment. The tokenizer is trained *independently* to reconstruct an item embedding, so its codes are aligned with neither the LLM that must generate them (they enter the vocabulary as opaque tokens) nor the end task they must serve. Prior SID systems bridge this gap from two sides: *consumption-side*, making opaque codes legible to the LLM via alignment corpora, reasoning/RL, or dedicated per-token encoders [sidreasoner; @prefixmem]; and *tokenizer-side*, learning to make codes task- or structure-aware---back-propagating the task objective into the tokenizer [diger; @bloger] or supervising each level to predict a learned tag hierarchy [hidvae]. Both *recover or align* meaning after the fact; and because that meaning is content-derived, it need not be the meaning the task requires.

We therefore make the coarse codes *mean something*. Given any predefined categorical attribute of an item that we can also place in the model's text prompt---its targeting country, its content category, its language---we force the coarse quantization index to the attribute's label instead of the nearest codebook entry, while letting the codebook vectors keep training under the reconstruction loss (Section [3.2](#sec:method-guided){reference-type="ref" reference="sec:method-guided"}). The guided level is then 100% accurate by construction, human-interpretable, and---because the attribute also appears in the prompt---*text-grounded*: the model reads "United States" and emits the country code, turning coarse-level prediction from inference into lookup. A trie-merge construction maps any high-cardinality or set-valued attribute onto the fixed code budget while keeping merged buckets coherent, and we deliberately choose an attribute the task depends on (e.g., country eligibility) so the coarse level is *task-relevant*, not merely interpretable. The residual levels remain free, standard RQ-VAE codes that refine content within the guided partition.

#### Contributions.

We contribute two things. The first is **Guided SID** itself: a way to make the coarse levels of a Semantic ID meaningful *by construction*, replacing nearest-centroid search at the guided level with deterministic supervised index assignment of a predefined, text-grounded, task-relevant attribute, while leaving the codebooks learnable and every residual level untouched. The method is not tied to the attribute, the depth, or the level ordering we happen to use. The second is the **trie-merge codebook construction** that makes the first practical: real attributes are high-cardinality, set-valued and unbalanced, and trie-merge maps any such attribute onto a fixed code budget by canonicalizing values into prefix paths and repeatedly merging the two smallest siblings, so that merged buckets stay semantically coherent instead of arbitrary (Section [3](#sec:method){reference-type="ref" reference="sec:method"}).

Our experiments then support these two claims. Guiding costs nothing intrinsically---reconstruction and collision match or beat the vanilla baseline despite spending level 0 on a non-reconstruction signal (Section [\[sec:intrinsic\]](#sec:intrinsic){reference-type="ref" reference="sec:intrinsic"})---and it pays off end to end: in a matched A/B differing *only* in the SID encoding, the guided retriever leads at every list length ($1.36\times$ recall@1, $1.39\times$ recall@10, MRR $0.0355$ against $0.0260$, against the full 654--741M catalog) and predicts the pre-defined attribute $4.2\times$ more often (Section [\[sec:retrieval\]](#sec:retrieval){reference-type="ref" reference="sec:retrieval"}). A prepended-token arm that leaves the content codes untouched recovers almost none of that gain, which places the effect in the restructured coarse code rather than in conditioning. Guiding *only* the coarse level also lifts the *free residual* levels, which no scheme supervises, in all $24$ position-$k$ cells we measure---modestly, at $1.4$--$1.5\times$, rather than the order of magnitude a smaller candidate set appeared to show (Section [\[sec:mechanism\]](#sec:mechanism){reference-type="ref" reference="sec:mechanism"}).

# Related Work

#### Generative retrieval and SID tokenization.

TIGER [tiger] established the RQ-VAE $\rightarrow$ autoregressive-generation paradigm we build on. RQ-VAE and RQ-KMeans are the dominant quantizers; both learn *all* levels without any predefined per-level meaning. OneRec's entropy analysis [onerec] shows SID hierarchies are naturally coarse-to-fine (per-level entropy falls sharply with depth), motivating placing interpretable, high-value structure at the coarse level---where Guided SID intervenes.

#### Improving the quantizer.

A line of work adds *supervision inside the quantizer*. PLUM/SIDv2 [plum] adds a co-occurrence contrastive loss on quantized codes (+4.9% uniqueness / +1.8% recall); this is the closest work on "supervise the quantizer," but the signal is *self-supervised behavioral* and the hierarchy still *emerges* rather than being *imposed*. ADC-SID [adcsid] and QuaSID [quasid] add behavioral-contrastive or collision-repulsion terms. ReSID/GAOQ [resid] targets our *goal*---predictable, prefix-unambiguous coarse levels for autoregressive decoding---but via *unsupervised* global orthogonal alignment; its codes carry no human meaning and cannot drive attribute-level constrained decoding. REG4Rec [reg4rec] removes the hierarchy entirely (parallel, order-invariant), the opposite design axis. Balance-oriented methods (GPR [gpr], OneRec balanced K-Means [onerec]) use deterministic/balanced assignment purely for codebook *balance*.

#### Dedicating a level to a specific signal.

The single closest prior art is GR4AD/UA-SID [gr4ad], which dedicates the *final* SID level to a *non-learnable hash* of non-semantic business features to reduce collisions (85%$\rightarrow$`<!-- -->`{=html}18%). Guided SID differs on all three axes: *which* level (first/coarse vs. final), *how* (a learnable supervised codebook vs. a fixed hash), and *why* (LLM predictability, interpretability, constrained decoding vs. collision reduction). FedMM [fedmm] assigns distinct roles to distinct codebook layers (federated-shared vs. market-local)---the same "structured layers" spirit---but the role is set by federation/privacy, not supervised content attributes.

#### Making SID meaning *legible* vs. *assigned* (our position).

Closest to us, HiD-VAE [hidvae] supervises *every* RQ-VAE level to align with an LLM-generated multi-level tag hierarchy, giving interpretable per-level codes; other tokenizer-side methods make codes task-aware by back-propagating the recommendation objective into the tokenizer (DIGER [diger]; bi-level optimization, BLOGER [bloger]) or by collaborative/diversity regularization (LETTER [letter]). On the consumption side, SIDReasoner and LC-Rec [sidreasoner; @lcrec] teach the LLM the meaning of *whole-item* SIDs via alignment/reasoning data, and PrefixMem [prefixmem] adds a prefix-conditioned encoder precisely because "a SID token's meaning depends on its prefix." All of these *recover, align, or explain* a meaning that the (largely unsupervised) codes happen to carry---and that content-derived meaning may not be task-useful. Guided SID instead *assigns* the coarse levels' meaning by construction: *deterministic* (an exact index assignment, unlike HiD-VAE's learned, soft tag-alignment), *externally defined* (a real attribute the task depends on, rather than content-derived tags), text-grounded so the coarse token becomes an autoregressive lookup, and directly usable for per-attribute constrained decoding and eligibility filtering. We are also the first to show, end-to-end, that guiding only the coarse levels makes the *free residual* levels more learnable.

#### SID consumption / LLM reasoning.

SIDReasoner [sidreasoner] grounds opaque RQ-VAE SID tokens for the LLM via an enriched SID--language alignment corpus plus outcome-driven RL (rewarding correct coarse prefixes)---SID tokens must be made *legible* to the LLM---but that meaning is *learned*, not assigned, and attached to the *whole item* SID rather than to individual levels. OneRanker [oneranker] shows pure SID generation is target-agnostic. Guided SID makes the coarse tokens legible *by construction*---a level *is* a predefined attribute, so shared-prefix commonality and per-position semantics are definitional rather than something the LLM must be taught---and gives partial coarse targeting (e.g., country eligibility) for free. PinRec [pinrec] is the SID-skeptic foil (SIDs collapse at very large scale); Guided SID's forced coarse partition is a *mitigation*---it guarantees at least attribute-cardinality distinct coarse buckets. RecJPQ [recjpq] uses joint product quantization for embedding-table compression, learned end-to-end from the rec loss with no predefined per-level attribute---an orthogonal (memory) motivation.

# Method {#sec:method}

## Problem formulation

An item $x$ has a content embedding $z = f(x) \in \mathbb{R}^{d}$ from a *frozen* multimodal encoder. An *RQ-VAE tokenizer* turns $z$ into an SID $(c_0,\dots,c_{L-1})$, $c_\ell \in \{0,\dots,K-1\}$. Its own encoder $E$ first projects the embedding into a low-dimensional quantization latent $h = E(z) \in \mathbb{R}^{d'}$ ($d' \ll d$). That latent is quantized *residually*: with $r_0 = h$, level $\ell$ selects $c_\ell = \arg\min_k \lVert r_\ell - C_\ell[k] \rVert^2$ from its own codebook $C_\ell$ and passes on $r_{\ell+1} = r_\ell - C_\ell[c_\ell]$, so each level encodes only what earlier levels left over. The selected codewords sum to the quantized latent $\hat h = \sum_\ell C_\ell[c_\ell]$, which the decoder $D$ maps back to the embedding space, $\hat z = D(\hat h)$. The codebooks $\{C_\ell\}$ and the pair $(E,D)$ are trained with $\mathcal{L} = \lVert z - \hat z \rVert^2 + \beta\,\mathcal{L}_{\text{commit}} +
\mathcal{L}_{\text{codebook}}$; the straight-through estimator (STE) passes gradients through the discrete selection. A *generative retriever* (an LLM) is then trained to output an item's SID from context, and retrieval is constrained autoregressive decoding over the SID vocabulary. We use $L=6$, $K=256$ throughout.

## Guided assignment {#sec:method-guided}

For a chosen set of *guided levels* $\mathcal{G} \subseteq \{0,\dots,L-1\}$ (in practice the coarse prefix $\{0\}$ or $\{0,1\}$) and a per-item *attribute label* $a_\ell(x) \in
\{0,\dots,K-1\}$ for each $\ell \in \mathcal{G}$, we override the index selection at guided levels: 
$$
c_\ell =
\begin{cases}
a_\ell(x) & \ell \in \mathcal{G} \quad\text{(guided: use the attribute label)}\\[2pt]
\arg\min_k \lVert r_\ell - C_\ell[k]\rVert^2 & \ell \notin \mathcal{G} \quad\text{(free: nearest neighbor)}
\end{cases}
$$
 Everything else is unchanged: we still look up $C_\ell[c_\ell]$, still form $r_{\ell+1} = r_\ell -
C_\ell[c_\ell]$, and the codebook row $C_\ell[a_\ell(x)]$ **still receives reconstruction gradients** via the STE. The guided codebook is therefore *learned*, not frozen to attribute centroids---it converges to the reconstruction-optimal representative of each attribute value, giving 100% attribute accuracy at the guided level (the index is forced) and end-to-end reconstruction optimization. Implementation is a small subclass of the quantizer that accepts `guided_ids` and skips the nearest-neighbor search at guided levels; no other training machinery changes; Figure [1](#fig:method){reference-type="ref" reference="fig:method"} illustrates the scheme. The assignment is hard by design: it guarantees the attribute encoding exactly and adds no hyperparameters.

<figure id="fig:method" data-latex-placement="t">

<figcaption><strong>Guided SID inside the RQ-VAE: what changes and what does not.</strong> The horizontal chain is standard residual quantization: the frozen content embedding <span class="math inline">\(z\)</span> is projected by the tokenizer’s encoder <span class="math inline">\(E\)</span> to the quantization latent <span class="math inline">\(h\)</span>, and each level then subtracts its chosen codeword and passes the residual on, so level <span class="math inline">\(\ell\)</span> quantizes only what earlier levels left over and every level owns a separate learnable codebook. Reconstruction closes the loop on the right—the selected codewords sum to <span class="math inline">\(\hat h\)</span>, the decoder <span class="math inline">\(D\)</span> maps it back to <span class="math inline">\(\hat z\)</span>, and <span class="math inline">\(\lVert z-\hat z\rVert^2\)</span> drives training—while the selected indices, read off the selectors, are the SID. The <em>sole</em> modification is the index selection drawn above each level: a guided level <em>assigns</em> the index from the attribute label (<span class="math inline">\(c_0:=a(x)\)</span>, skipping the nearest-neighbour search), a free level searches as usual. Nothing else changes; in particular the gradient still reaches <em>both</em> codebooks through the straight-through estimator, so the guided codebook keeps training toward the reconstruction-optimal representative of each attribute value instead of being frozen to a centroid. This design can also be interpreted as forcing the autoencoder to learn what the samples sharing an assigned attribute value have in common, in the codebook entry at the guided position. Because guidance changes the residual handed to level 1, it also reshapes what the <em>free</em> levels must learn—the mechanism examined in Section <a href="#sec:mechanism" data-reference-type="ref" data-reference="sec:mechanism">[sec:mechanism]</a>.</figcaption>
</figure>

## Codebook construction: mapping an attribute to $K$ codes {#sec:codebook}

Assigning a coarse level to an attribute is only feasible if the attribute fits the code budget, which it rarely does: targeting country spans 200+ codes and ${\sim}481$K co-targeting *combinations* (an item may target a *set* of countries), and a content taxonomy has ${\sim}6$K leaf paths. A naive "top-$K$ values $+$ one catch-all" map is not an option---it dumps the long tail into a single degenerate code, manufacturing exactly the collapsed codebook that makes the assigned meaning useless (Section [6](#sec:limitations){reference-type="ref" reference="sec:limitations"}). We instead compress *any* cardinality to exactly $K$ with a trie-merge.

**Canonicalize, then merge.** Each attribute value becomes a path in a trie whose siblings share a prefix: a set-valued attribute is sorted into a canonical sequence (for country, the targeted codes ordered by global popularity, so related combinations share long prefixes), and a taxonomy attribute uses its category path directly. Every node stores its own leaf count (items with that exact value) and its subtree count (all descendants). We then merge *bottom-up*: repeatedly take the parent whose smallest child holds the fewest items and merge its two smallest children into one leaf, stopping at $K$ leaves (Figure [2](#fig:trie){reference-type="ref" reference="fig:trie"}). A priority queue makes this $O(N\log N)$; pseudocode and statistics are in Appendix [8](#app:codebook){reference-type="ref" reference="app:codebook"}.

<figure id="fig:trie" data-latex-placement="t">

<figcaption><strong>Trie-merge: any attribute onto a fixed budget of <span class="math inline">\(K\)</span> codes.</strong> Values are canonicalized into paths so that <em>siblings share a prefix</em> (here, co-targeted country sets), and each step merges the two smallest siblings—necessarily the two most similar values. Frequent values ({US}, {BR}) are never the smallest sibling and keep dedicated codes, while the rare relatives {BR,AR} and {BR,CL} coalesce into one still-coherent code (BR<span class="math inline">\(\cdot\ast\)</span>, “Brazil plus a small neighbour”); a top-<span class="math inline">\(K\)</span> cut would instead sweep every rare value into a single meaningless catch-all. Merging is always <em>within</em> a parent, so a prefix keeps as many codes as it has surviving children; in the limit where all of a parent’s children merge, that subtree collapses to one code identified by the prefix itself. Item counts are illustrative.</figcaption>
</figure>

**Why a trie.** Because siblings share a prefix, the algorithm only ever merges the *most similar* values (neighboring countries, sibling categories)---no $O(N^2)$ pairwise-similarity search and no arbitrary catch-all. Large values are never the smallest sibling, so they keep their own code; small values fold into their closest relatives. The result is deterministic, reproducible, and balanced *where the data allows*.

<figure id="fig:general" data-latex-placement="t">

<figcaption><strong>The construction is attribute-agnostic.</strong> All that is required is a hierarchical decomposition in which <em>siblings are similar</em>: a taxonomic attribute supplies one directly (a); a set-valued attribute becomes one after sorting into a canonical order (b); and a continuous attribute becomes one under recursive quantile splitting, where siblings are adjacent ranges (c). The identical bottom-up sibling merge then compresses any of them to exactly <span class="math inline">\(K\)</span> codes. Representability is not sufficiency, however: a guided level also needs its value to be recoverable from the prompt, which is why we surface a binned continuous attribute by a semantic bin name rather than a bin index, and why we evaluate categorical attributes only.</figcaption>
</figure>

**Beyond categorical attributes.** The construction requires only that values admit a hierarchical decomposition in which siblings are similar (Figure [3](#fig:general){reference-type="ref" reference="fig:general"}); it is not restricted to categorical attributes. A continuous attribute qualifies via recursive quantile splitting, whose split tree makes siblings *adjacent ranges*, so merging the two smallest siblings again merges the two most similar values. Two caveats temper this generality. First, for a plain scalar the construction adds little: quantile binning to exactly $K$ is already balanced by definition, and trie-merge earns its keep on high-cardinality categorical, set-valued, or taxonomic attributes where a top-$K$ cut would destroy coherence. Second---and more importantly---being *representable* as $K$ codes does not make an attribute a good *guide*: a guided level pays off only when its value is recoverable from the prompt, and asking a model to map a numeral ("\$47.32") to an arbitrary bin index is precisely the kind of digit-to-index association that autoregressive models learn poorly. A binned continuous attribute should therefore be surfaced in the prompt by a *semantic bin name* ("price tier: premium") rather than a bin index. We evaluate categorical attributes only.

## Feature selection

The guiding attribute should be as intrinsic to the item and as available at inference time as possible. Only an attribute that actually reflects the item's content can build a meaningful codebook, and a guiding attribute helps the model only when it can be hinted at inference time---otherwise the coarse code is still guessed. Targeting information such as country or language is normally a good guiding attribute in an ads ranking system, since advertisers specialize their ads according to the audiences they target. Category may also help when users can filter by category in a search system.

Beyond these two, an attribute must be text-groundable so the model can connect prompt to code, well covered, stable over time, and codebook-viable---high-cardinality or set-valued attributes have to survive the merge of Section [3.3](#sec:codebook){reference-type="ref" reference="sec:codebook"} with coherent buckets. Our experiments guide on targeting country, and we return to what that choice costs---a head-weighted codebook whose buckets track content indirectly---in Section [6](#sec:limitations){reference-type="ref" reference="sec:limitations"}.

# Experimental Setup {#sec:setup}

Our experiments compare three SID encodings: the vanilla (reconstruction-only) SID, the proposed guided SID, and a third *prepended* SID that leaves the content codes untouched and instead emits the attribute as an extra leading token (Appendix [11](#app:prepend){reference-type="ref" reference="app:prepend"}). The two contrasts isolate different things. Prepended versus vanilla measures what the attribute contributes as *extra information* the model is conditioned on---the ad targeting country, in our experiment---while the content codes stay identical. Guided versus prepended measures what is gained by folding that attribute into RQ-VAE training itself rather than carrying it alongside.

#### Data and embeddings.

All experiments use a large industrial ads corpus: the tokenizers are minted over $\sim$`<!-- -->`{=html}4.4B ads, each with a 512-dim frozen multimodal content embedding and a structured text description that already contains the targeting attributes. One caveat is that these production ads are less curated than a research corpus: missing or misaligned ad details and absent actions degrade the final result.

#### Tokenizers.

**Vanilla (baseline)**---a production reconstruction-only RQ-VAE, $256\times6$, all levels free; **Guided**---identical architecture and training, but level 0 forced to the targeting-country code (256-way, trie-merged), levels 1--5 free. In the end-to-end A/B the two SIDs are *minted together from the same embedding dump* and joined 1:1, so coverage is ${\sim}$identical (${\sim}100\%$) and the only variable is the encoding.

#### Generative retriever (CPT $\rightarrow$ SFT).

The retriever is an LLM (Qwen3-4B) whose vocabulary includes the $256\times6$ SID tokens. Training has two stages, identical across arms except for the SID values: *continual pretraining (CPT)*, 20,000 steps, seq-len 8192, 70% ads / 30% public text, AdamW, lr $6\mathrm{e}{-}6 \rightarrow
3\mathrm{e}{-}7$ cosine (400 warmup); and *supervised finetuning (SFT)*, 6,000 steps on user-history $\rightarrow$ next-ad-SID, matched across arms.

#### Metrics and protocol.

*Intrinsic*: collision rate (fraction of ads without a unique full SID; lower better), reconstruction distance (lower better), and per-prefix cluster precision / separation recall against ground-truth attributes. *End-to-end*: greedy constrained decoding over a trie spanning a shared $10{,}000$-ad catalog identical across arms ($N=10{,}000$ per arm, avg history 19.3 ads); we report recall@1 (exact 6/6 match), country_match@1, and per-codebook top-1 accuracy, each compared directly between arms.

# Results {#sec:results}

[]{#sec:intrinsic label="sec:intrinsic"} []{#sec:retrieval label="sec:retrieval"}

Forcing level 0 to encode country does not degrade the tokenizer---it improves it (Table [1](#tab:intrinsic){reference-type="ref" reference="tab:intrinsic"}): reconstruction distance is 27% lower than the vanilla baseline despite level 0 being spent on a non-reconstruction signal. Cluster precision against content-category ground truth also grows cleanly with prefix depth, from $0.414$ at the country-only prefix to $0.956$ at the full SID, confirming a coarse-to-fine hierarchy in which the free residual levels recover the category resolution level 0 spends on country (Appendix [9](#app:intrinsic){reference-type="ref" reference="app:intrinsic"}).

  Metric                         **Guided**   Vanilla baseline   LLM-CLS
  ----------------------------- ------------ ------------------ ---------
  Collision@1 (lower better)     **88.4%**         91.9%          88.3%
  Avg reconstruction distance    **0.085**         0.117          0.110
  P95 reconstruction distance    **0.124**         0.173          0.152

  : Intrinsic tokenizer quality (country-guided at L0, $256\times6$). Guiding the coarse level improves reconstruction. {#tab:intrinsic}

With the *only* difference being the SID encoding, the guided retriever wins decisively (Table [2](#tab:retrieval){reference-type="ref" reference="tab:retrieval"}): it leads at every list length and carries the higher mean reciprocal rank, and $18\%$ of its recommendations land in the correct country against $4\%$ for the baseline. This is measured against the *full* production catalog, so no candidate-set sampling enters the comparison.

  Metric                           **Guided**   Vanilla baseline   Prepended     Guided/base
  ------------------------------- ------------ ------------------ ----------- ------------------
  recall@1                         **0.0166**        0.0122         0.0076     **$1.36\times$**
  recall@3                         **0.0417**        0.0318         0.0219     **$1.31\times$**
  recall@5                         **0.0614**        0.0441         0.0311     **$1.39\times$**
  recall@10                        **0.0890**        0.0639         0.0510     **$1.39\times$**
  MRR                              **0.0355**        0.0260         0.0184     **$1.37\times$**
  pre-defined attribute match@1    **0.1770**        0.0422         0.1618     **$4.19\times$**

  : Matched end-to-end retrieval A/B ($N=10{,}000$/arm, sampled decoding at $T{=}1.0$ with ten draws per record) against the **full production catalog of 654--741M identifiers**. Only the SID encoding differs; the serving-known attribute is supplied in the prompt to every arm, including the baseline. Rates are over all records, so the denominators are identical across arms. {#tab:retrieval}

# Discussion and Limitations {#sec:limitations}

[]{#sec:mechanism label="sec:mechanism"}

Retrieval is what the encoding is for, so we measure it directly: recall@$k$ over a sampled candidate list, for all three encodings under one protocol (Table [2](#tab:retrieval){reference-type="ref" reference="tab:retrieval"}). Guiding leads at every list length---$1.66$ against the vanilla baseline's $1.22\%$ at $k{=}1$, rising to $8.90$ against $6.39\%$ at $k{=}10$---and carries the higher mean reciprocal rank, $0.0355$ against $0.0260$. A third arm that *prepends* the same attribute as an extra token, keeping all six content codes rather than spending one of them, reaches only $0.76\%$ at $k{=}1$ with an MRR of $0.0184$: conditioning on the attribute does not recover the gain that comes from restructuring the coarse code itself.

The mechanism claim is that guiding also *scaffolds* the rest of the hierarchy: the residual levels are unsupervised and identical in construction across arms, so if a semantically coherent partition sits above them they should become easier to predict in their own right. The per-level breakdown supports this (Figure [4](#fig:perlevel){reference-type="ref" reference="fig:perlevel"}, Table [5](#tab:perlevel){reference-type="ref" reference="tab:perlevel"}). Guiding wins the guided level decisively---$17.70\%$ against $4.22\%$ at $k{=}1$---and it also leads at every *free residual* level, by $1.50\times$ at $c_1$ and $1.36\times$ at $c_5$, in all $24$ position-$k$ cells. The residual gap is far smaller than the coarse-level one, so the honest statement is that guiding buys a large improvement where it acts and a modest, consistent one below; we do not claim the order-of-magnitude residual effect an earlier, smaller-catalog measurement appeared to show (Appendix [12](#app:perlevel){reference-type="ref" reference="app:perlevel"}). Guiding is nonetheless also a *budget* decision---it buys a far more predictable coarse code and pays one of six codes for it---and the residual gain has to be weighed against that cost, which is why we rest the headline claim on end-to-end retrieval rather than on the per-level profile.

<figure id="fig:perlevel" data-latex-placement="t">

<figcaption><strong>Guided identifiers are easier to generate at every position and every list length.</strong> Prefix recall@<span class="math inline">\(k\)</span>—the target’s prefix through that position appearing in <em>any</em> of the <span class="math inline">\(k\)</span> returned candidates—for all three encodings under one protocol: retrieval time, after supervised finetuning, on the identical eval slice (<span class="math inline">\(N=10{,}000\)</span> records) against the <strong>full production catalog of 654–741M identifiers</strong>, with the serving-known attribute supplied in the prompt to every arm and sampled decoding (<span class="math inline">\(T{=}1.0\)</span>, ten draws per record). Rates are over all records, so the denominators are identical across arms. Each position reserves four slots, <span class="math inline">\(k=1,3,5,10\)</span> left to right. <strong>Note the log scale.</strong> Guiding leads in all <span class="math inline">\(24\)</span> position-<span class="math inline">\(k\)</span> cells. The margin is largest where guiding acts—<span class="math inline">\(17.70\%\)</span> against <span class="math inline">\(4.22\%\)</span> at position 0, <span class="math inline">\(k{=}1\)</span>—and persists through every free residual level, where the encoding is identical across arms. <em>attr</em> is the prepend arm’s extra leading token, a position neither other arm has, since guiding spends a code of the identifier itself on the attribute rather than adding one; prepending predicts it at <span class="math inline">\(16.18\%\)</span> but is the weakest arm at every <em>content</em> position, and its prefixes must also carry that token. Numbers are in Table <a href="#tab:perlevel" data-reference-type="ref" data-reference="tab:perlevel">5</a>.</figcaption>
</figure>

Guided assignment grew out of prepending, and the two make structurally different bets. Prepending adds a symbol *in front of* an unchanged problem: the extra token narrows the candidate set, but the content identifier behind it is exactly as hard to generate as before---$c_0$ remains an arbitrary geometric split and the residual levels remain unstructured---so any gain must come from *conditioning*, the model seeing a useful context token before predicting an unchanged target. Guiding changes the target instead: the most error-cascading position becomes a lookup, and every later level is conditioned on a semantically coherent partition rather than a geometric one. The two accounts predict different residual profiles, which makes the choice testable rather than rhetorical. Conditioning should improve the code it conditions and otherwise leave retrieval where the unguided baseline already sits; restructuring should move retrieval itself.

Running a prepended arm through the retrieval protocol of Section [\[sec:retrieval\]](#sec:retrieval){reference-type="ref" reference="sec:retrieval"}---same base checkpoint, same recipe, same eval slice, so that all three encodings sit on one axis---separates them (Table [2](#tab:retrieval){reference-type="ref" reference="tab:retrieval"}). Conditioning is real but small: prepending reaches an MRR of $0.0184$ against the no-attribute baseline's $0.0260$, and at $k{=}1$ it trails it ($0.76$ against $1.22\%$). Against the full catalog the extra token does not even match leaving the identifier alone, let alone restructuring it---guiding reaches $1.66\%$ at $k{=}1$ and an MRR of $0.0355$. The attribute therefore helps most when it is built *into* the identifier rather than placed in front of it.

Two further observations weigh against prepending. It lengthens every identifier, adding a position at which autoregressive decoding can fail without pruning the content tree, and forcing the constrained-decoding trie and the vocabulary to be rebuilt for a longer identifier. And it does not even buy a more legible attribute: prepending predicts its dedicated attribute token at $16.18\%$ against guiding's $17.70\%$ at the position guiding spends on the same attribute, so the extra token is no better at carrying the attribute than folding it into the identifier---and it is the weakest arm at every content position that follows. One caveat on reading any per-level comparison: the prepended and unguided arms share a content SID and are compared code-for-code, whereas the guided arm has its own mint and is compared by residual position; levels are matched by depth in the residual chain, not by identity of codebook.

We are otherwise deliberately candid; the evidence is real but early-stage and industrial. **(i) One tested attribute.** Our end-to-end A/B guides on *targeting country*, whose codebook is head-weighted---the largest bucket holds $22.1\%$ of ads and the ten largest $63.6\%$. The trie-merge keeps those buckets coherent and the arm performs well regardless, so the occupancy is workable rather than disqualifying, but a flatter attribute would spread the coarse level further. Country carries content signal, but indirectly: advertisers tailor creative to the markets they target, so ads sharing a targeting combination usually address similar markets and a bucket is correlated with content rather than defined by it. A directly content-bearing attribute would leave less of the content variance to the residual levels. The most valuable next experiment is an attribute that is content-bearing, resolvable on its surface, and flatter than country---or a multi-level guided prefix that spends level 0 on a resolvable constraint and a deeper level on content once the space has already been narrowed. **(ii) Single guiding depth evaluated.** The formulation admits an arbitrary guided prefix $\mathcal{G}$, but every experiment here uses $\mathcal{G}=\{0\}$; the multi-level attribute hierarchy (e.g., country $\rightarrow$ category $\rightarrow$ subcategory) is untested. **(iii) Guided assignment stops at SFT**; no guided RL or deployed serving model. *Future work*: a guiding attribute that is both inference-resolvable and flatter than country, and multi-level SID that spends level 0 on a resolvable constraint and a deeper level on content; denser or auxiliary supervision to even out codebook occupancy; composing with co-occurrence contrastive loss on the free residual levels; and per-attribute constrained decoding for eligibility.

# Conclusion

We introduced **Guided SID**: forcing the coarse levels of an RQ-VAE Semantic ID to encode predefined, interpretable categorical attributes via deterministic supervised index assignment with learnable codebooks. Guiding the coarse level costs nothing intrinsically (reconstruction even improves), and in a matched end-to-end A/B it yields large relative gains in autoregressive retrieval, and a prepended-token control locates that gain in the *restructured coarse code* rather than in conditioning on the attribute. The gain is driven by a mechanism we make explicit: a supervised coarse partition also makes the free residual levels easier to generate, though the residual effect is modest beside the coarse-level one, and it is bought at the cost of one content code. Guided SID turns the most load-bearing, most drift-prone part of a Semantic ID---its coarse prefix---into a controllable, text-grounded, predictable semantic hierarchy.

### Reproducibility Statement {#reproducibility-statement .unnumbered}

The method is specified in full: Section [3](#sec:method){reference-type="ref" reference="sec:method"} defines the guided quantisation and the straight-through estimator, Appendix [8](#app:codebook){reference-type="ref" reference="app:codebook"} gives the trie-merge that maps an arbitrary attribute onto a fixed code budget, and Appendix [10](#app:protocol){reference-type="ref" reference="app:protocol"} states the training recipe, the evaluation protocol and the candidate-set construction. The experiments run on proprietary industrial logs that cannot be released; every quantity needed to reproduce the construction on another corpus is given in the text, and the comparison is internal to the three arms, which share one embedding snapshot, one attribute labelling, one candidate set and one training recipe. When reproducing on other corpuses, the guiding feature must be chosen carefully, since the lift ultimately comes from the information that feature provides.

### AI use statement {#ai-use-statement .unnumbered}

In this work we used generative AI tools for paper drafting and for experimentation code. We did not use them for data review, result examination, experimental design, or auditing. We have reviewed all AI-assisted work: for AI-drafted text in particular, we reviewed each passage and directed corrections so that the paper states accurately what our research found. We take responsibility for the final content of this work, including any text, claims or artifacts produced with the aid of generative AI.

# Codebook construction: trie-merge {#app:codebook}

An attribute's values are compressed to exactly $K=256$ codes by a bottom-up trie merge. Each value is a path in a trie whose sibling nodes share a common prefix (for targeting country, the sorted set of targeted country codes; for a content taxonomy, the category path), so siblings are the most similar values.

    build a weighted-order trie over all attribute values   # more popular values first
    while num_leaves(trie) > K:
        p <- the parent whose smallest child holds the fewest items
        merge p's two smallest children into one leaf

Large values keep their own code (they are never the smallest sibling); small values merge with their closest relatives (shared prefix). For targeting country, 247 base codes and $481{,}343$ co-targeting combinations compress to 256 entries: 124 single-country-prefix entries (21 pure, 103 absorbing small combinations) and 132 multi-country entries. Buckets are unbalanced only where the data is. Measured over the $4.42$B-ad universe the encoding populates 241 of the 256 entries: the largest holds $22.1\%$ of ads ($56.7\times$ the per-code target, a single dominant market), the second---the "other/no country" catch-all---$16.2\%$ ($41.6\times$), the ten largest $63.6\%$ between them, and the median entry $0.15\times$. This head-weighting is why a coarse-level accuracy is a property of the attribute's real distribution, and is the main limitation of the construction: a code that absorbs a fifth of the corpus carries correspondingly little information (Section [6](#sec:limitations){reference-type="ref" reference="sec:limitations"}).

# Full intrinsic tables {#app:intrinsic}

Cluster precision / separation recall of the guided (country-at-L0) tokenizer against several ground-truth attributes, at the coarse prefix (L1, country only) and the full SID (Table [3](#tab:appB1){reference-type="ref" reference="tab:appB1"}). Category ground truth is a content taxonomy; country ground truth is a *proxy* (content-inferred), so its L1 recall (0.892) understates the forced encoding, which is 1.0 against the true targeting label by construction.

+-----------------------------------+---------------------------+-----------------------+
|                                   | L1 (coarse = country)     | Full SID (L1--L6)     |
+:==================================+:===========:+:===========:+:=========:+:=========:+
| 2-3(lr)4-5 Ground-truth attribute | Prec.       | Recall      | Prec.     | Recall    |
+-----------------------------------+-------------+-------------+-----------+-----------+
| Category (L1)                     | 0.414       | 0.641       | 0.956     | 0.626     |
+-----------------------------------+-------------+-------------+-----------+-----------+
| Category (L2)                     | 0.079       | 0.953       | 0.920     | 0.937     |
+-----------------------------------+-------------+-------------+-----------+-----------+
| Category (L3)                     | 0.053       | 0.969       | 0.904     | 0.959     |
+-----------------------------------+-------------+-------------+-----------+-----------+
| Category (L4)                     | 0.044       | 0.973       | 0.894     | 0.969     |
+-----------------------------------+-------------+-------------+-----------+-----------+
| Country (proxy)                   | 0.384       | 0.892       | 0.845     | 0.793     |
+-----------------------------------+-------------+-------------+-----------+-----------+
| Language                          | 0.634       | 0.810       | 0.988     | 0.717     |
+-----------------------------------+-------------+-------------+-----------+-----------+
| Objective                         | 0.370       | 0.757       | 0.983     | 0.547     |
+-----------------------------------+-------------+-------------+-----------+-----------+

: Cluster precision / separation recall by ground-truth attribute, at the coarse prefix (L1) and the full SID (L1--L6). Guided tokenizer. {#tab:appB1}

  Prefix    Precision   Recall
  -------- ----------- --------
  L1          0.384     0.892
  L1L2        0.459     0.892
  L1L2L3      0.555     0.924
  L1--L4      0.745     0.876
  L1--L5      0.813     0.826
  L1--L6      0.845     0.793

  : Country precision / recall by SID depth (guided tokenizer). Recall stays high from L1 (forced); precision grows as deeper levels add specificity. {#tab:appB2}

# End-to-end A/B protocol {#app:protocol}

Both SIDs are minted together from the same content embeddings and joined 1:1, so coverage is ${\sim}$identical (${\sim}100\%$ over the minted item universe) and the only variable is the encoding. Over the interacted (history) item set, coverage is ${\sim}98.5$--$99\%$ for *all* arms---a shared embedding-coverage ceiling, not a guided-specific deficit. A record is kept only if every one of its items resolves in every arm's codebook, which keeps histories contiguous and makes the rendered datasets identical across arms; the retained records average $19.3$ items. All three arms share the CPT recipe (step 20K) then SFT (step 10K, user-interaction-history $\rightarrow$ next item). Evaluation: $N=10{,}000$ per arm, sampled decoding at $T{=}1.0$ with ten draws per record, constrained decoding over a trie spanning the *full* production catalog---654M identifiers for the baseline, 741M for the prepended arm and 655M for the guided arm, every ad in the corpus rather than a sampled subset---so no candidate-set construction enters the comparison, the candidate set is held fixed across arms, and only the encoding varies. Every evaluation target is reachable in every arm's trie by construction. Smaller candidate sets, built from the evaluation targets plus further items drawn from the training pool, were also measured and are reported in Appendix [12](#app:perlevel){reference-type="ref" reference="app:perlevel"}. recall@$k$ is an exact full-identifier match anywhere in the returned list; country_match@1 asks whether the retrieved item's coarse attribute matches the target's. The attribute the arms are guided on is known to the serving system before a candidate is chosen, so it is supplied in the prompt to every arm, including the baseline.

# The prepended-token encoding {#app:prepend}

The third arm exposes the same attribute to the retriever without touching the content codebook. Rather than assigning the attribute to a quantization level, it leaves the tokenizer's content codebooks alone and emits the attribute as an extra leading token, $\langle a(x)\rangle\,c_0 \dots c_{L-1}$, so the identifier is $L{+}1$ tokens instead of $L$ and the model narrows to the attribute before generating an *unchanged* content SID. Concretely, with the six content codes of our setup an item is written `<TOKEN><country/`$g$`><ad_0/`$c_0$`>`$\dots$`<ad_5/`$c_5$`></TOKEN>`, where $g$ is the attribute code and $c_0\dots c_5$ are exactly the codes the unguided baseline assigns to that item---the prepended and unguided arms share a content SID by construction, which is what lets us compare them code-for-code.

This is the non-invasive option, and for purely *extrinsic* attributes---delivery constraints such as age or gender, which describe who may see an item and say little about what it is---it is arguably the more principled place to put the signal. Targeting country sits between the two: it constrains delivery, but because advertisers specialize by market it also correlates with content, which is what makes it viable to guide on. It is also where guided assignment came from: we arrived at guiding by asking what would happen if, instead of adding a symbol *in front of* the identifier, the attribute became part of the identifier itself. The costs are that it lengthens every identifier, adds one more position at which autoregressive decoding can fail without pruning the content tree, extends the vocabulary by one code block, and---because constrained decoding walks a prefix trie over SIDs---requires that trie and its per-level offsets to be rebuilt for the longer identifier. The two are complementary rather than exclusive: one can prepend extrinsic eligibility tokens *and* guide the coarse content levels.

# Per-level accuracy and base-rate baselines {#app:perlevel}

The main text rests on end-to-end retrieval (Table [2](#tab:retrieval){reference-type="ref" reference="tab:retrieval"}). This appendix gives the per-level breakdown behind it (Table [5](#tab:perlevel){reference-type="ref" reference="tab:perlevel"}) and one caveat on how to read it.

+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Arm       | pos 0     | $c_1$     | $c_2$     | $c_3$     | $c_4$     | $c_5$     |
+:==========+:=========:+:=========:+:=========:+:=========:+:=========:+:=========:+
| *$k=1$*(prepend attribute token: 16.18)                                           |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Guided    | **17.70** | **2.90**  | **2.35**  | **1.98**  | **1.74**  | **1.66**  |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Vanilla   | 4.22      | 1.93      | 1.30      | 1.22      | 1.22      | 1.22      |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Prepended | 2.91      | 1.97      | 1.06      | 1.01      | 1.00      | 0.76      |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
|           |           |           |           |           |           |           |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Guided    | **40.10** | **7.25**  | **5.78**  | **4.92**  | **4.44**  | **4.17**  |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Vanilla   | 11.18     | 4.89      | 3.36      | 3.18      | 3.18      | 3.18      |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Prepended | 8.02      | 5.52      | 2.91      | 2.71      | 2.69      | 2.19      |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
|           |           |           |           |           |           |           |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Guided    | **51.87** | **10.43** | **8.29**  | **7.26**  | **6.45**  | **6.14**  |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Vanilla   | 16.45     | 6.97      | 4.67      | 4.41      | 4.41      | 4.41      |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Prepended | 11.64     | 7.88      | 4.22      | 3.94      | 3.91      | 3.11      |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
|           |           |           |           |           |           |           |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Guided    | **65.38** | **15.99** | **12.34** | **10.62** | **9.41**  | **8.90**  |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Vanilla   | 25.57     | 10.46     | 6.79      | 6.40      | 6.39      | 6.39      |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+
| Prepended | 18.32     | 12.42     | 6.76      | 6.31      | 6.24      | 5.10      |
+-----------+-----------+-----------+-----------+-----------+-----------+-----------+

: Prefix recall@$k$ (%) by SID position, full catalog (654--741M identifiers), $N=10{,}000$ records, sampled decoding at $T{=}1.0$ with ten draws. The entry at position $\ell$ and list length $k$ is the fraction of records whose target prefix through $\ell$ appears in *any* of the $k$ returned candidates; the $c_5$ row is therefore the full-identifier recall@$k$ of Table [2](#tab:retrieval){reference-type="ref" reference="tab:retrieval"}. The prepended arm is matched on *content*: its content position $\ell$ is read off position $\ell+1$ of its seven-position identifier, so its prefix at any depth must also carry the attribute token right. Guiding leads every one of the $24$ position-$k$ cells. {#tab:perlevel}
