
\<ccs2012\> \<concept\>\<concept_id\>10002951.10003317.10003347.10003350\</concept_id\> \<concept_desc\>Information systems Recommender systems\</concept_desc\> \<concept_significance\>500\</concept_significance\> \</concept\> \</ccs2012\>

# Introduction {#intro}

In recent decades, the rapid development of web applications, such as short video platforms and e-commerce services, has significantly increased the importance of recommender systems in driving profits and enhancing user engagement [wang2023multi]. In the recommendation community, sequential recommendation (SR) aims to model sequential patterns and capture users' dynamic interests by leveraging their historical interactions [kang2018self]. Traditional SR methods primarily rely on collaborative modality, *i.e.*, using only item IDs. However, these approaches are particularly vulnerable to the cold-start problem, which arises with new users, items, and business scenarios [wang2024diff; @wang2024llm4msr].

Recently, large language models (LLMs) have demonstrated remarkable capabilities in comprehending semantic data in natural language format [achiam2023gpt]. Consequently, an increasing number of studies have explored the use of LLMs for sequential recommendation (LLM4SR). For instance, some works like TALLRec [bao2023tallrec] formulates SR as a text generation task and applies instruction tuning on LLMs. Meanwhile, to enable LLMs to perform generative recommendation or retrieval, a parallel line of research [rajput2023recommender; @sun2024learning; @zheng2024adapting] introduces semantic IDs to represent items. Specifically, these methods learn to transform the item embedding into semantic IDs, which are then treated as new generative LLM tokens. For example, as shown in Fig. [2](#pic:mmrqvae){reference-type="ref" reference="pic:mmrqvae"}, the textual embedding of item is encoded into a sequence of semantic IDs or codes as $(1,2)$. This scheme is referred to as quantization and Residual Quantized Variational Autoencoder (RQ-VAE) [lee2022autoregressive] is a representative quantization model which will be detailed in Sec. [2.2](#sec:rqvae){reference-type="ref" reference="sec:rqvae"}.

However, we identify two key challenges in existing LLM4SR [wang2024rethinking; @liu2024large2; @liu2024llm] models which lead to suboptimal performance as follows:

- **Embedding Collapse.** Also known as dimensional collapse [guoembedding], this phenomenon indicates the embedding matrix is nearly low-rank with mostly significantly small singular values. In that circumstance, the embedding matrix only occupies a low-dimensional subspace, leading to inefficient use of model capacity and limited scalability [pan2024ads]. Existing works [guoembedding; @pan2024ads] found that in traditional recommender system this issue is caused by the interaction between low-dimensional embeddings and possibly high-dimensional embeddings of other feature fields. By contrast, we also observe embedding collapse in LLM4SR. Sec. [5.3](#sec:exp:rq3){reference-type="ref" reference="sec:exp:rq3"} shows over **98%** dimensions of embedding matrix collapse in experiment. Sec. [3.1](#sec:pa:collapse){reference-type="ref" reference="sec:pa:collapse"} shows the cause is simply mapping low-dimensional collaborative embeddings from pre-trained recommendation models into high-dimensional LLM representation space.

- **Catastrophic Forgetting.** It usually refers to the lost of previously learned knowledge when incorporating information relevant to the current task. Typically, existing studies [rajput2023recommender; @sun2024learning; @zheng2024adapting; @wang2024content; @wang2024learnable] simply discard the learned code embeddings after training quantization model. They only maintain the assigned semantic IDs and train their embeddings from scratch on the downstream retrieval or recommendation task. Nonetheless, even if the hierarchical structure of semantic IDs is preserved, vast majority of information in the original code embeddings (*e.g.,* over **94%** of the partial order information of distance as shown in Sec. [3.2](#sec:pa:forget){reference-type="ref" reference="sec:pa:forget"}) is lost and cannot be retained, indicating catastrophic forgetting.

Moreover, we highlight a fundamental dilemma that simultaneously addressing embedding collapse and catastrophic forgetting poses a significant challenge in LLM4SR: **(i)** Relying solely on pre-trained low-dimensional collaborative embeddings inevitably leads to collapse. Though one can increase the embedding dimension of conventional SR model, blindly enlarging it can negatively impact model performance [guoembedding]. Meanwhile, the common solutions on tackling embedding collapse in traditional recommendation model like multi-embedding [su2024stem; @lin2024disentangled] all fail in LLM-based recommendation framework, which will be shown in Sec. [5](#sec:experiments){reference-type="ref" reference="sec:experiments"}. **(ii)** Although randomly initialized embedding matrices are less prone to collapse [shen2001singular; @sengupta1999distributions], training a new embedding table incurs high computational costs, particularly in industrial-scale SR systems that involve billions of users and items [zhao2020whole; @lin2023autodenoise; @li2023strec; @liu2024large; @zhang2024m3oe; @zhao2023kuaisim; @liu2023exploration; @gao2024smlp4rec; @wang2023single]. Moreover, these newly trained embeddings fail to retain previously acquired knowledge.

To address these challenges, we propose MME-SID, a novel framework that enhances large language models for sequential recommendation with multimodal embeddings and semantic IDs. Specifically, we introduce a Multimodal Residual Quantized Variational Autoencoder (MM-RQ-VAE) to generate multimodal semantic IDs. Notably, to better preserve distance information and alleviating forgetting, it incorporates a characteristic-kernel-based maximum mean discrepancy as the reconstruction loss. Besides, a contrastive learning objective is adopted to capture inter-modal correlations. On the one hand, to alleviate embedding collapse, we propose to simultaneously leverage the original embedding and the embedding of semantic IDs in collaborative, textual, and visual modalities to obtain an informative multimodal embedding for each item. On the other hand, to mitigate catastrophic forgetting, we initialize the embeddings of multimodal semantic IDs using the trained code embeddings from MM-RQ-VAE. Finally, we fine-tune the LLM in a multimodal frequency-aware and efficient manner using LoRA. We will comprehensively analyze the advantage of MME-SID in Sec. [4.4](#sec:discussion){reference-type="ref" reference="sec:discussion"} to justify its advantage and profound impact in potential.

The key contributions of this paper are summarized as follows:

- To the best of our knowledge, it is the first work to identify and systematically address the embedding collapse and catastrophic forgetting issue in large language model for recommendation.

- We provide innovative perspectives on: 1) HOW multimodal information contributes to reducing collapse and improving recommendation performance, thus truly unleashing the potential of LLM for recommendation. 2) HOW to better preserve the distance information in quantized embeddings to mitigate forgetting. 3) WHAT is a better way to use semantic IDs.

- We conduct extensive experiments on three public datasets of Amazon, demonstrating the superior recommendation performance of MME-SID and providing in-depth analyses of its ability to address embedding collapse and catastrophic forgetting.

# Background {#sec:preliminary}

In this section, we first demonstrate the problem formulation and introduce Residual Quantized Variational Autoencoder (RQ-VAE).

## Problem Formulation

In sequential recommendation, denote user set and item set as $\mathcal{U}$ and $\mathcal{I}$, we can obtain the behavioral item sequence $\{ h_u\}$, target item $x_u$, and true label $y_u$ of each user $u \in U$. A conventional sequential recommender system (SRS) $f_ \theta$ usually takes $\{ h_u\}$ as input and the prediction result $\hat{y}$ is obtained by multiplying its output and the target item embedding through dot product. Finally, the binary cross entropy (BCE) loss is usually optimized [wang2023plate; @wang2024multi; @zhao2018deep; @zhao2018recommendations; @liu2023linrec; @li2023hamur; @liu2024sequential]. 
$$
\setlength{\abovedisplayskip}{3pt}
\setlength{\belowdisplayskip}{1pt}
\min _{\theta} \mathcal{L}=\frac{1}{|\mathcal{U}|} \sum_{u \in \mathcal{U}} \text{BCE}\left(f_ \theta\left( 
\{h_u\}, x_u \right), y_u\right)
$$

## RQ-VAE {#sec:rqvae}

Residual Quantized Variational Autoencoder (RQ-VAE) [lee2022autoregressive] aims to tokenize and generate the semantic IDs of the original embedding in a hierarchical manner. Specifically, the original embedding $\boldsymbol{s}$ is encoded into an encoded into the latent semantic embedding $\boldsymbol{z}$, which is further quantized into the codes (or the so-called semantic IDs) through $L$-level codebooks. Specifically, for each code level $l=1, \ldots, L$, there is a codebook $C_l=\left\{\boldsymbol{CE}_j\right\}_{j=1}^{S}$, where $\boldsymbol{CE}_j \in \mathbb{R}^d$ are learnable code embeddings and $S$ denotes the codebook size. Furthermore, the residual quantization is formulated as 
$$
\begin{aligned}
\setlength{\abovedisplayskip}{0pt}
\setlength{\belowdisplayskip}{0pt}
&SID^l = \underset{j}{\arg \min }\left\|\boldsymbol{r}_{l-1}-\boldsymbol{CE}_j\right\|^2 
  \\
&\boldsymbol{r}_l = \boldsymbol{r}_{l-1}-\boldsymbol{CE}_{SID^l}
\end{aligned}
$$
 where $SID^l$ is the assigned semantic ID at the $l$-th level codebook, $\boldsymbol{r}_{l-1}$ is the residual from the last level, $\boldsymbol{r}_0=\boldsymbol{z}$, and $\| \cdot\|$ is $L$`<!-- -->`{=html}2 norm. Finally, the semantic IDs are $\{SID^1, \ldots, SID^L\}$ and the quantized embedding $\hat{\boldsymbol{z}}=\sum_{l=1}^L \boldsymbol{CE}_{SID^l}$ is further decoded into $\hat{\boldsymbol{s}}$ to reconstruct $s$. Denote $\texttt{SG}$ as the stop gradient operation and $\alpha$ as a hyper-parameter, the overall loss function is 
$$
\begin{aligned}
\setlength{\abovedisplayskip}{0pt}
\setlength{\belowdisplayskip}{0pt}
&\mathcal{L}=\mathcal{L}_{\text {Recon }}+\mathcal{L}_{\text {RQ-VAE }} \\
&\mathcal{L}_{\text {Recon }}=\|\boldsymbol{s}-\hat{\boldsymbol{s}}\|^2  \\
&\mathcal{L}_{\mathrm{RQ}-\mathrm{VAE}}=\sum_{l=1}^L\left\|\texttt{SG}\left(\boldsymbol{r}_{l-1}\right)-\boldsymbol{CE}_{SID^l}\right\|^2+\alpha\left\|\boldsymbol{r}_{l-1}-\texttt{SG}\left(\boldsymbol{CE}_{SID^l}\right)\right\|^2 
\end{aligned}
$$

# Preliminary Analysis {#sec:pa}

In this section, we investigate the embedding collapse and catastrophic forgetting phenomena theoretically and empirically in large language model for sequential recommendation (LLM4SR).

<figure id="pic:framework" data-latex-placement="t">
<embed src="figures/framework-6.pdf" />
<figcaption>The overall framework of MME-SID.</figcaption>
</figure>

## Embedding Collapse {#sec:pa:collapse}

Existing LLM4SR methods [zhang2023collm; @li2023e4srec; @liao2024llara] usually extract collaborative information from the pre-trained collaborative embedding $\boldsymbol{E}_c$ by mapping it into LLM token space. Suppose there is a matrix $\boldsymbol{A}$ and $\boldsymbol{B}$, then the following formula holds: 
$$
\begin{aligned}
\setlength{\abovedisplayskip}{0pt}
\setlength{\belowdisplayskip}{0pt}
&\text{rank}(\boldsymbol{A} \cdot \boldsymbol{B}) \leq \text{min}\{ \text{rank}(\boldsymbol{A}), \text{rank}(\boldsymbol{B})\} \\
&\text{rank}(\boldsymbol{A}+\boldsymbol{B}) < \text{rank}(\boldsymbol{A})+\text{rank}(\boldsymbol{B})
\end{aligned}
$$
 Therefore, taking linear projection as a common example, we can derive that the rank of the projected embedding satisfies: 
$$
\begin{aligned}
\setlength{\abovedisplayskip}{0pt}
\setlength{\belowdisplayskip}{0pt}
 \text{rank}(\boldsymbol{W} \cdot \boldsymbol{E_c} +b) &< \text{rank}(\boldsymbol{W} \cdot \boldsymbol{E_c})+\text{rank}(b)  \\
& \leq \min{\{\text{rank}(\boldsymbol{W}),\text{rank}( \boldsymbol{E_c}) \}}+1  \\
& \leq \text{rank}(\boldsymbol{E_c})+1
\end{aligned}
$$
 where $\boldsymbol{E_c} \in \mathbb{R}^{M \times D}$ is the embedding table, $W \in \mathbb{R}^{D^{\prime} \times D}$ and $b \in \mathbb{R}^{D^{\prime} \times 1}$ denotes the weight and bias of the linear projection. $D$ and $D^{\prime}$ denotes the dimension of the original and projected embedding. Consequently, since $\boldsymbol{E_c}$ is usually low-rank (*e.g.*, 64 or 128 in traditional SRS), we can find that after the transformation of linear projection, the pre-trained low-dimensional collaborative embedding is only mapped into a low-dimensional sub-space of the LLM token embedding space, leading to embedding collapse.

Besides, for nonlinear mappings it is difficult to draw a unified conclusion of their impact on matrix rank through theoretical analysis. Thus we empirically calculate the singular value of the embeddings in different methods and analyze the results in Sec. [5.3](#sec:exp:rq3){reference-type="ref" reference="sec:exp:rq3"}.

## Catastrophic Forgetting {#sec:pa:forget}

We adopt Kendall's tau [kendall1938new] to measure forgetting, *i.e.*, how much distance information is lost or preserved. For example, consider a user's behavioral items are $\{i_1,i_2\}$ and the target item is $i_3$ in the historical interactions. A recommendation model $f_\theta$ first maps the items into embedding $\boldsymbol{e}_1$, $\boldsymbol{e}_2$, and $\boldsymbol{e}_3$ and then the distance $\langle \cdot~,\cdot \rangle$ between each pair of behavioral and target item embedding is computed. This results in the variable $\{ \langle \boldsymbol{e}_1,\boldsymbol{e}_2 \rangle, \langle \boldsymbol{e}_1,\boldsymbol{e}_3 \rangle \}$. For another model $f_{\theta^\prime}$ its distance variable is $\{ \langle \boldsymbol{e}'_1,\boldsymbol{e}'_2 \rangle, \langle \boldsymbol{e}'_1,\boldsymbol{e}'_3 \rangle \}$. Subsequently, Kendall's tau can be utilized to assess the concordance between the distance variable of the two models, which is defined as 
$$
\setlength{\abovedisplayskip}{3pt}
    \setlength{\belowdisplayskip}{1pt}
    \tau=\frac{\#(\text{concordant pairs})-\#(\text{disconcordant pairs})}{\#(\text{pairs})} %\tau(M1,M2)=
$$
 where $\#$ denotes the count. Specifically, a pair of samples is deemed concordant if the sorting order is consistent, *i.e.*, both $\langle \boldsymbol{e}_1,\boldsymbol{e}_2 \rangle < \langle \boldsymbol{e}_1,\boldsymbol{e}_3 \rangle$ and $\langle \boldsymbol{e}'_1,\boldsymbol{e}'_2 \rangle < \langle \boldsymbol{e}'_1,\boldsymbol{e}'_3 \rangle$ are true, or both $\langle \boldsymbol{e}_1,\boldsymbol{e}_2 \rangle > \langle \boldsymbol{e}_1,\boldsymbol{e}_3 \rangle$ and $\langle \boldsymbol{e}'_1,\boldsymbol{e}'_2 \rangle > \langle \boldsymbol{e}'_1,\boldsymbol{e}'_3 \rangle$ are true.

Based on Llama3-8B-instruct model, we conduct a preliminary experiment on Amazon Beauty dataset using semantic IDs. Specifically, an RQ-VAE model is adopted on the collaborative embedding $\boldsymbol{E}_c$ obtained from a pre-trained SASRec model. It generates the semantic IDs of $\boldsymbol{E}_c$ and its quantized embedding is $\hat{\boldsymbol{z}}$. Moreover, for both $\boldsymbol{E}_c$ and $\hat{\boldsymbol{z}}$ we calculate the distance between each behavioral and target item embedding adopting Euclidean distance and it achieves $\tau=0.3714$. This indicates that the quantized embedding trained preserves 37.14% of the original information (*i.e.*, partial order of distance) in $\boldsymbol{E}_c$. By contrast, we also randomly initialize the code embeddings and fine-tune the LLM to conduct sequential recommendation on the same training data as SASRec. However, the fine-tuned quantized embedding only achieves $\tau=0.0550$, indicating that *94.50% of the previously learned information is forgotten*. Therefore, this result shows the catastrophic forgetting when randomly initializing the code embeddings on the downstream tasks, which provides preliminary validation for our conjecture.

<figure id="pic:mmrqvae" data-latex-placement="t">
<embed src="figures/MM-RQ-VAE-5.pdf" />
<figcaption>The model architecture of MM-RQ-VAE, which consists of an RQ-VAE for each modality. Specifically, the black solid arrow denotes data flow, the red dashed arrow denotes alignment, and the red dashed arrow denotes reconstruction.</figcaption>
</figure>

# Method {#sec:method}

We first provide an overview of the proposed framework, then detail it into two stages. Finally the advantage and potential significance of MME-SID is discussed.

## Overview {#subsec:overview}

To alleviate embedding collapse and catastrophic forgetting phenomena, we propose to leverage both multimodal embeddings and semantic IDs with the trained code embeddings. The overview of MME-SID is depicted in Fig. [1](#pic:framework){reference-type="ref" reference="pic:framework"}, which consists of two stages: encoding and fine-tuning. Specifically, the encoding stage aims to obtain the multimodal embeddings and their semantic IDs. Next, the fine-tuning stage aims to efficiently tune the LLM to conduct SR task in a multimodal frequency-aware manner. Additionally, the pseudo-code is provided in Appendix. [8](#app:code){reference-type="ref" reference="app:code"}.

## Encoding Stage

In the encoding stage, first the item embeddings in the collaborative, textual, and visual modality are obtained, which are further quantized and transformed into multimodal semantic IDs by our proposed multimodal RQ-VAE model. In the following parts, the collaborative, textual, and visual embedding of item are denoted as $\boldsymbol{E}_c$, $\boldsymbol{E}_t$, and $\boldsymbol{E}_v$, respectively.

### **Multimodal Embedding Encoding**

Existing works on multimodal recommendation [liu2024alignrec; @li2024empirical; @liu2024multimodal] either leverage a combination of individual vision encoder and text encoder or adopt a multimodal encoder like BEiT3 [wang2022image] to transform the original multimodal data into multimodal embeddings. However, there are two limitations of these methods. First, embeddings from the individual vision encoder and text encoder are not in the same representational space, which requires additional cost of alignment and even leads to semantic loss [wang2025pre]. Second, most existing multimodal encoders like CLIP [radford2021learning] have limited capability of processing long and complex texts, which can not meet the demand of handling the textual information of items like title, descriptions, and review.

Therefore, we adopt LLM2CLIP [wu2024llm2clip] as the multimodal encoder which enhances the original CLIP model by replacing the text encoder with a more powerful LLM like Llama3-8B. Specifically, LLM2CLIP takes the multimodal attribute of items as input and outputs the textual and visual embedding $\boldsymbol{E}_t\in \mathbb{R}^{ D_t \times |\mathcal{I}|}$ and $\boldsymbol{E}_v\in \mathbb{R}^{ D_v \times |\mathcal{I}|}$, where $D_t$ and $D_v$ denotes the embedding size of textual and visual embedding, respectively. Meanwhile, a traditional SRS like SASRec [kang2018self] is trained on collaborative data (*i.e.*, item ID only) and its embedding table $\boldsymbol{E}_c\in \mathbb{R}^{ D_c \times |\mathcal{I}|}$ is extracted where $D_c$ is the collaborative embedding size.

### **Multimodal Embedding Quantization**

Existing works on using semantic IDs for recommendation suffer from two drawbacks. First, as shown in Eq. [\[eq:recon\]](#eq:recon){reference-type="ref" reference="eq:recon"}, they simply adopt mean squared error (MSE) as the reconstruction loss, which does not explicitly preserve the information of distance distribution. This is because minimizing the MSE between the decoded quantized embedding and the original embedding is equivalent to minimizing their distance in Euclidean space. Second, existing methods [rajput2023recommender; @zheng2024adapting] usually use the semantic IDs of only textual embedding to represent each item and fine-tune the corresponding embeddings on the downstream task, which can not capture the distinction across modalities.

To address them, we propose a multimodal Residual Quantized Variational Autoencoder named MM-RQ-VAE and its model architecture is shown in Fig. [2](#pic:mmrqvae){reference-type="ref" reference="pic:mmrqvae"}. Specifically, in each modality $j \in \{c,t,v\}$, the original embedding $\boldsymbol{s}_j \in \boldsymbol{E}_j$ is encoded into semantic embedding $\boldsymbol{z}_j$, then the semantic IDs $\{ SID_j^1, \dots, SID_j^L\}$, the quantized embedding $\hat{\boldsymbol{z}}_j$, and the decoded quantized embedding $\hat{\boldsymbol{s}}_j$ are generated through $L$-level codebook.

First and foremost, to explicitly improve the ability of the quantized embedding $\hat{\boldsymbol{z}}_j$ to preserve the information in the original embedding $\boldsymbol{s}_j$, we propose to minimize the maximum mean discrepancy (MMD) between $\hat{\boldsymbol{s}}_j$ and $\boldsymbol{s}_j$ as the reconstruction loss. Specifically, MMD [sejdinovic2013equivalence; @long2015learning] measures the distance between any probability distribution $P$ and $Q$ which is defined as 
$$
\setlength{\abovedisplayskip}{0pt}
\setlength{\belowdisplayskip}{0pt}
\text{MMD}_K(P, Q) \triangleq \| \boldsymbol{\mu}_P - \boldsymbol{\mu}_Q \|_{\mathcal{H}_K}
$$
 where $k(\cdot,\cdot)$ is a symmetric positive-definite kernel with its unique reproducing kernel Hilbert space $\mathcal{H}_K$, $\boldsymbol{\mu}$ represents the mean embedding of distribution, and $\| \cdot \|_{\mathcal{H}_K}$ is the norm of $\mathcal{H}_K$. Notably, the kernel mean of characteristic kernel can preserve all statistics of the distribution [sejdinovic2013equivalence]. We will validate the advantage of MMD over MSE in the subsequent analytical experiments in Sec. [5.4](#sec:exp:rq2){reference-type="ref" reference="sec:exp:rq2"}.

Second, to grasp inter-modality connection, we propose to align the quantized collaborative embedding $\hat{\boldsymbol{z}}_c$ with quantized textual and visual embedding $\hat{\boldsymbol{z}}_t$ and $\hat{\boldsymbol{z}}_v$ via contrastive objective like Info_NCE loss. Notably, MM-RQ-VAE does not need to align the visual and textual modality because LLMCLIP has already mapped the visual and textual information into the same embedding space. Overall, the trade-off between the reconstruction and alignment loss enables the quantized embedding to simultaneously learn the intra-modal and inter-modal correlations of multimodal embeddings.

The overall loss function of MM-RQ-VAE is 
$$
\begin{aligned}
\setlength{\abovedisplayskip}{0pt}
\setlength{\belowdisplayskip}{0pt}
&\mathcal{L}_\text{MM-RQ-VAE}=\mathcal{L}_{\text {Recon }}+\beta \cdot \mathcal{L}_{\text {Align}}+\gamma \cdot \sum_{j \in \{c,t,v\}}\mathcal{L}_{\text {RQ-VAE }}  \\
&\mathcal{L}_{\text {Recon }}=\sum_{b \subset \mathcal{I}}\sum_{j \in \{c,t,v\}} \text{MMD}_K^2\left( \texttt{SG}(\boldsymbol{s}_j^b), \hat{\boldsymbol{s}}_j^b \right) \\
&\mathcal{L}_{\text {Align}}= \mathcal{L}_{c-t}+\mathcal{L}_{c-v} \\
&\mathcal{L}_{c-t} = -\frac{1}{|\mathcal{I}|}\sum_{i=1}^{|\mathcal{I}|} \log \frac{\exp \left( \langle \hat{\boldsymbol{z}}_c^i, \hat{\boldsymbol{z}}_t^i  \rangle / \epsilon\right)}{\exp \left( \langle \hat{\boldsymbol{z}}_c^i, \hat{\boldsymbol{z}}_t^i \rangle / \epsilon \right)+\sum_{i^\prime \neq i} \exp \left(\langle  \hat{\boldsymbol{z}}_c^i, \hat{\boldsymbol{z}}_t^{i^\prime}  \rangle/ \epsilon \right) } \\
&\mathcal{L}_{c-v} = -\frac{1}{|\mathcal{I}|}\sum_{i=1}^{|\mathcal{I}|} \log \frac{\exp \left( \langle \hat{\boldsymbol{z}}_c^i, \hat{\boldsymbol{z}}_v^i  \rangle / \epsilon\right)}{\exp \left(\langle  \hat{\boldsymbol{z}}_c^i, \hat{\boldsymbol{z}}_v^i  \rangle/ \epsilon \right)+\sum_{i^\prime \neq i} \exp \left(\langle \hat{\boldsymbol{z}}_c^i, \hat{\boldsymbol{z}}_v^{i^\prime}  \rangle/ \epsilon \right) }
\end{aligned}
$$
 where $\mathcal{L}_{\mathrm{RQ}-\mathrm{VAE}}$ is equivalent to Eq. [\[eq:rqvae\]](#eq:rqvae){reference-type="ref" reference="eq:rqvae"}, $\langle \cdot,\cdot \rangle$ denotes the similarity metric like cosine, $b$ denotes a batch of samples, $\texttt{SG}$ denotes stop gradient operation, $\beta$ and $\gamma$ are hyper-parameters, and $\epsilon$ is the temperature coefficient [zhang2022hierarchical; @zhang2024ssdrec; @zhao2022mae4rec; @liu2025llmemb; @zhang2025glint; @liu2024bidirectional; @liu2024large; @liu2025sigma; @liu2025bridge].

## Fine-tuning Stage {#sec:fine-tune}

As mentioned in Sec. [3.2](#sec:pa:forget){reference-type="ref" reference="sec:pa:forget"}, existing methods tend to only leverage the semantic IDs and discard the trained code embeddings, thus neglecting the impact of catastrophic forgetting. To address this issue, we propose to initialize the embeddings of semantic ID $\boldsymbol{E}_{SID_j^l}$ with code embeddings $\boldsymbol{CE}_{SID_j^l}$ from the trained MM-RQ-VAE, which preserve abundant intra-modal information (*i.e.,* distance between behavioral and target item embedding).

The prompt template is provided in the code. Specifically, the LLM input consists of '{Instruction}' and '{Behavioral Item Sequence}' in which '{Instruction}' denotes the instruction to conduct SR task while '{Behavioral Item Sequence}' is formulated as 
$$
\begin{aligned}
\setlength{\abovedisplayskip}{0pt}
\setlength{\belowdisplayskip}{0pt}
f_\text{MLP}(\left[ \boldsymbol{W}_j \cdot (\boldsymbol{X} \cdot \texttt{SG}(\boldsymbol{E}_j))+b_j, \sum_{l=1}^L \boldsymbol{E}_{SID_j^l} \right]), j\in\{c,t,v\}
\end{aligned}
$$
 where $\boldsymbol{X}$ denotes the one-hot vector of the behavioral item sequence. $\boldsymbol{W}_j$ and $b_j$ denotes the weight and bias of linear projection of each modality. The square bracket denotes the concatenation operation and $\texttt{SG}$ denotes the stop gradient operation. Generally, the linear projection of the original embeddings and sum of embeddings of semantic ID (*i.e.,* quantized embeddings) of different modalities are concatenated. Then it is fed into an MLP to convert the dimension into $D_\text{LLM}$, which denotes the dimension of token embeddings of LLM. Afterward, the subsequent LLM acts as the SR model. Notably, this input format of MME-SID is distinctive from that of all existing methods as illustrated in Tab. [\[tab:input\]](#tab:input){reference-type="ref" reference="tab:input"}. It has the advantage of simultaneously preserving distance information of the original embedding and hierarchical structure of semantic IDs.

Meanwhile, existing SR models often ignore the fact that the importance of different modalities varies for cold or warm items, leading to suboptimal recommendation result. Therefore, we propose a multimodal frequency-aware fusion module to adaptively fuse the score between LLM output and item embeddings in different modalities. Specifically, the last hidden state of the LLM output $\boldsymbol{o}_{\text{LLM}}$ is leveraged. Besides, the frequency of each item $i$ occurred in the training set is recorded as $q_i$. Given the observation that the user-item interaction data usually follows a highly-skewed long-tail distribution [park2008long], the frequency $q_i$ is first transformed into the feature $q_i^{\prime}$ and then normalized as $q_i^{\prime \prime}$: 
$$
\begin{aligned}
\setlength{\abovedisplayskip}{0pt}
\setlength{\belowdisplayskip}{0pt}
&q_i^{\prime}= \log{(q_i+1)}  \\
&q_i^{\prime \prime} = \frac{q_i^{\prime}-\min{(q_i^{\prime})}}{\max{(q_i^{\prime})}-\min{(q_i^{\prime}})}
\end{aligned}
$$
 Next, an MLP $g$ takes $q_i^{\prime \prime}$ as the input feature and output the weight of fusion $\{w_x, w_c, w_t, w_v\}$ for each target item. Finally, the prediction score $\hat{y}$ for each target item is 
$$
\begin{aligned}
\setlength{\abovedisplayskip}{0pt}
\setlength{\belowdisplayskip}{0pt}
w_x \odot (\boldsymbol{o}_{\text{LLM}} \cdot \boldsymbol{E}_x^\top)+\sum_j w_j \odot (\boldsymbol{o}_{\text{LLM}} \cdot (\boldsymbol{W}_j \cdot (\boldsymbol{X} \cdot \texttt{SG}(\boldsymbol{E}_j))+b_j)^\top)
\end{aligned}
$$
 where $j \in \{c,t,v\}$. $\odot$ and $\cdot$ denotes hadamard product and dot product. $\boldsymbol{E}_x \in \mathbb{R}^{ D_\text{LLM} \times |\mathcal{I}|}$ denotes a new embedding table for target item aiming at relieving the potential collapse issue in the target item embedding. We will justify its necessity in Sec. [5.3](#sec:exp:rq3){reference-type="ref" reference="sec:exp:rq3"}. Finally, the BCE loss is calculated to update the LLM using $\hat{y}$ and $y$. Notably, only a small proportion (*e.g.,* only about **0.19%** in our experiments) of all parameters are updated efficiently using LoRA.

## Discussions {#sec:discussion}

Our primary motivation is to address the embedding collapse and catastrophic forgetting issues in LLM4SR and further enhance the performance of LLM on the SR task. Most significantly, the proposed solution MME-SID has the potential to subvert the common while suboptimal practice on using semantic IDs in generative retrieval or generative recommendation. It has the following advantages:

- MME-SID is able to generate a ranking list on the whole item set and output the most relevant top-k items flexibly. By contrast, existing methods like TIGER [rajput2023recommender] can only retrieve the most relevant item in an autoregressive manner (*i.e.,* code by code).

- MME-SID does not need to tackle collision [rajput2023recommender], an issue that multiple items are mapped into the same sequence of semantic IDs. This is because multimodal data can naturally discriminate between different items. By contrast, existing methods like TIGER require extra cost of computation and storage to ensure that each item is mapped into a unique sequence of semantic IDs.

- MME-SID achieves higher inference efficiency than existing methods, *e.g.,* TIGER. Suppose the token embedding dimension of LLM is $D_\text{LLM}$ and there are $N$ behavioral items interacted by a user. Each item is further encoded into a sequence of $L$ semantic IDs. Therefore, TIGER needs to take a $D_\text{LLM} \times N \times L$-dimensional vector of {Behavioral Item Sequence} as input. By contrast, MME-SID only takes a $D_\text{LLM} \times N$-dimensional vector as input because each item is efficiently represented as a less collapsed, less forgetting, and more informative multimodal embedding, thus improving inference efficiency.

# Experiments {#sec:experiments}

We conduct extensive experiments on three public datasets and answer the following research questions:

- **RQ1:** What is the performance of the proposed MME-SID compared with baseline methods?

- **RQ2:** Do multimodal embeddings and semantic IDs contribute to alleviating embedding collapse?

- **RQ3:** What is the effect of MMD-based reconstruction loss?

- **RQ4:** Does using trained code embeddings for initialization mitigate catastrophic forgetting?

## Experimental Settings

### **Datasets**

We experiment on three categories of Amazon[^2] 5-core dataset [mcauley2015image] including Beauty, Toys & Games, and Sports & Outdoors, in which each user and item has at least 5 interactions. Specifically, this dataset is crawled from Amazon, an e-commerce platform. The task is to predict whether a user will give a rating (ranging from 1 to 5) higher than 3 to the target item. The dataset statistics are summarized in Tab. [\[tab:stat\]](#tab:stat){reference-type="ref" reference="tab:stat"}, in which the sparsity metric denotes the proportion of negative samples with label $y=0$. Meanwhile, denote $N$ as the length of historical interactions of a user, the $(N-1)$-th and $N$-th item are treated as the target item in the training and test set, respectively.

### **Evaluation Metrics**

To conduct evaluation, the top-k Hit Ratio (HR@k) and top-k normalized Discounted Cumulative Gain (nDCG@k) are adopted with k = 5, 10, and 20.

### **Baselines** {#exp:baseline}

We compare the proposed MME-SID with the following representative baseline methods and their inputs are formulated in Tab. [\[tab:input\]](#tab:input){reference-type="ref" reference="tab:input"}. Notably, the first three methods only leverages item ID, *i.e.*, collaborative modality data while the last five baselines take multimodal data as input. For a fair comparison, Llama3-8B-instruct is adopted for all LLM-based methods and RQ-VAE is used to generate semantic IDs.

- **SASRec** [kang2018self] represents the original SASRec model using self-attention to model sequential pattern.

- **E4SRec** [li2023e4srec] adopts a linear projection of the pre-trained ID embeddings to tackle the out-of-range geneartion problem.

- **Multi Embedding (ME)** is a baseline we propose, which takes both the linear projection of pre-trained ID embedding $\boldsymbol{E}_c$ and a new set of randomly initialized ID embedding $\boldsymbol{E}_c^{\prime}$ as input.

- **Concat** simply leverages a linear layer or MLP to map the pre-trained collaborative embedding to LLM token embedding space, then it is directly concatenated with token embedding. It is adopted in existing works like CoLLM [zhang2023collm] and LLaRA [liao2024llara].

- **Concat&MLP** is a typical method of multimodal fusion [yuan2023go; @li2024empirical]. Specifically, the concatenation of collaborative, textual, and visual embedding of items is first fed into an MLP, whose output is then passed into LLM.

- **CTRL-MM** is adapted from CTRL [li2023ctrl]. It has the same input as Concat&MLP, while it explicitly aligns the collaborative embedding with textual and visual embedding using InfoNCE as the contrastive learning loss.

- **TIGER-MM** is a multimodal variant adapted from TIGER [rajput2023recommender]. It only utilizes the semantic IDs of collaborative, textual, and visual embeddings to conduct generative retrieval. Specifically, it trains an RQ-VAE to generate semantic IDs for the embeddings in each modality separately.

- **MOTOR** [zhang2024learning] replaces the collaborative embedding with token embeddings of vision and text features, then adopts token cross network for interaction. Besides, we obtain the semantic IDs of visual and textual embeddings and adopt SASRec as the traditional downstream multimodal recommendation model.

- **LETTER** [wang2024learnable] adopts various regularization methods like diversity to achieve better item tokenization. We implement LETTER on TIGER as the backbone model of generative recommendation.

### **Implementation Details.**

For multimodal encoding, the product title and image are leveraged and the dimension of embeddings are $D_c=64$ and $D_t=D_v=1280$. Meanwhile, we adopt Gaussian kernel as $k(\boldsymbol{e},\boldsymbol{e}^\prime) = \text{exp} ( -\frac{\|\boldsymbol{e}-\boldsymbol{e}^\prime\|^2}{2\sigma^2})$ which is characteristic. Besides, we adopt Llama3-8B-instruct ($D_\text{LLM}=4096$) as recommender for better capability of following instructions compared with the original Llama3-8B. Besides, all experiments are conducted on A100 GPUs and the results shown are averaged over 3 runs. Detailed experimental settings are provided in Appendix. [9](#app:a){reference-type="ref" reference="app:a"}.

## Overall Performance (RQ1)

To answer **RQ1**, we compare the performance of MME-SID with different baseline methods in Sec. [5.1.3](#exp:baseline){reference-type="ref" reference="exp:baseline"} and the overall performance is shown in Tab. [\[tab:overall\]](#tab:overall){reference-type="ref" reference="tab:overall"}. Specifically, we have the following observations.

Generally, the performance of LLM-based methods are superior to the methods adopting traditional SRS including SASRec and MOTOR, indicating the potential of LLM4SR. On the one hand, for the single-modal methods, E4SRec consistently surpasses SASRec and multi-embedding (ME) paradigm brings improvement on E4SRec by maintaining a new collaborative embedding table of item. However, the enhancement on Beauty and Toys & Games dataset is not significant and we speculate this is because ME only leverages data in collaborative modality, which can not bring much additional information gain. More analysis are conducted in Sec. [5.3](#sec:exp:rq3){reference-type="ref" reference="sec:exp:rq3"}.

On the other hand, for multimodal methods, we surprisingly find that even if the multimodal data is introduced, the widely adopted Concat, Concat&MLP, and CTRL-MM achieve worse performance than E4SRec, meaning that these methods utilize multimodal data in a suboptimal manner. Meanwhile, TIGER-MM, MOTOR, and LETTER achieve the worst accuracy among the multimodal methods comparably, which challenges the common approach that only utilizes semantic IDs to conduct generative retrieval [rajput2023recommender; @sun2024learning].

<figure id="fig:RQ2" data-latex-placement="t">
<div class="minipage">
<figure id="fig:RQ2-1">
<p><embed src="figures/RQ2-2.pdf" style="width:99.5%" /> <span id="fig:RQ2-1" data-label="fig:RQ2-1"></span></p>
</figure>
</div>
<div class="minipage">
<figure id="fig:RQ2-2">
<p><embed src="figures/collapse-1.pdf" style="width:99.5%" /> <span id="fig:RQ2-2" data-label="fig:RQ2-2"></span></p>
</figure>
</div>
<figcaption>(a) Sequential recommendation performance where the y-axis is nDCG@20. (b) Embedding collapse Measurement. The x-axis is dimension index and y-axis is the logarithm of singular value (normalized by the maximum value) of embedding. They are both conducted on Beauty dataset.</figcaption>
</figure>

By contrast, our proposed MME-SID achieves significant improvement on all three datasets and consistently surpasses all baseline methods, validating its efficacy. It beats the best performing baseline by 10.47%, 4.42%, and 8.12% on nDCG@5 on the three datasets. We will further investigate the reason for its superiority by analyzing its ability to tackle embedding collapse and catastrophic forgetting in the following sections.

## Alleviating Embedding Collapse (RQ2) {#sec:exp:rq3}

To answer **RQ2**, we compare the following five methods: SASRec, E4SRec, ME, SE-SID-MMD, and MME-SID. Specifically, SE-SID-MMD takes $f_\text{MLP}(\left[ \boldsymbol{W}_c \cdot (\boldsymbol{X} \cdot \texttt{SG}(\boldsymbol{E}_c))+b_c, \sum_{l=1}^L \boldsymbol{E}_{SID_c^l} \right])$ as input, *i.e.,* only the collaborative modal. Notably, the SR performance is evaluated by nDCG@k. Embedding collapse is measured by the singular value of embedding table [guoembedding] in which a higher value indicates a lower degree of collapse. The results on Beauty dataset are shown in Fig. [5](#fig:RQ2){reference-type="ref" reference="fig:RQ2"}(a) and (b), in which 'MME-SID' and 'MME-SID target item' denote the input behavioral item embedding defined in Eq. [\[eqn:weight\]](#eqn:weight){reference-type="ref" reference="eqn:weight"} and target item embedding $\boldsymbol{E}_x$, respectively. It is clearly seen that, first, SASRec and E4SRec perform the worst and their 4096-dimensional embedding matrices drastically collapse after the $64-$th dimension since $D_c=64$. Second, our MME-SID obtains the best SR performance and it has the lowest degree of collapse from the $65$-th to the last $4096$-th dimension accounting for *over 98% of the dimensions of embedding matrix*. It indicates that introducing multimodal embeddings and semantic IDs effectively expanding the valid embedding space, thus enhancing model capacity. Third, the result on the target item of MME-SID shows that a new target item embedding table is necessary in alleviating embedding collapse.

To empirically analyze the effect of nonlinear mappings on singular value of embedding matrix, we take the most common activation function ReLU as an example and Llama3-8B-instruct as the LLM backbone. Specifically, compared with the model variant without ReLU, we found that 1) Embedding matrix rank is not significantly improved. 2) Recommendation accuracy degrades. 3) Catastrophic forgetting is still observed probably because the nonlinearity disrupts distance information in the original embedding.

*Result 1. Solely relying on the pre-trained low-dimensional collaborative embeddings in LLM4SR leads to embedding collapse. By contrast, our proposed MME-SID alleviates this phenomenon and achieves better performance by adopting multimodal embeddings and semantic IDs.*

## MMD-based Reconstruction Loss (RQ3) {#sec:exp:rq2}

<figure id="fig:RQ3" data-latex-placement="t">
<div class="minipage">
<figure id="fig:RQ3-1">
<p><embed src="figures/RQ3-1.pdf" style="width:99.5%" /> <span id="fig:RQ3-1" data-label="fig:RQ3-1"></span></p>
</figure>
</div>
<div class="minipage">
<figure id="fig:RQ3-2">
<p><embed src="figures/collapse-2.pdf" style="width:99.5%" /> <span id="fig:RQ3-2" data-label="fig:RQ3-2"></span></p>
</figure>
</div>
<figcaption>Comparison of MMD and MSE as the reconstruction loss on (a) sequential recommendation performance and (b) embedding collapse on Beauty dataset.</figcaption>
</figure>

To answer **RQ3**, we compare two model variants named 'SE-SID-MMD' and 'SE-SID-MSE'. Specifically, SE-SID-MMD trains an RQ-VAE with MMD as the reconstruction loss while SE-SID-MSE adopts an RQ-VAE with MSE reconstruction loss. Their performance of SR on Beauty dataset is shown in Fig. [8](#fig:RQ3){reference-type="ref" reference="fig:RQ3"}(a), suggesting that SE-SID-MMD performs better. Besides, similar to Sec. [3.2](#sec:pa:forget){reference-type="ref" reference="sec:pa:forget"}, to measure the forgetting in the input embedding of SE-SID-MMD, we first calculate the variable of Euclidean distance between each pair of behavioral-target item collaborative embedding. Next its $\tau$ between the distance variable from the pre-trained collaborative embedding $\boldsymbol{E}_c$ is calculated with a value of $0.4436$. It is larger than $\tau=0.3714$ of SE-SID-MSE, indicating less forgetting. Meanwhile, referring to the blue and violet line in Fig. [8](#fig:RQ3){reference-type="ref" reference="fig:RQ3"}(b), the input embedding of SE-SID-MSE and SE-SID-MMD have comparable degree of collapse. Even if the semantic ID embeddings of SE-SID-MMD has a lower degree of collapse than that of SE-SID-MSE, the $f_\text{MLP}$ only leverages information beneficial to SR. Therefore, it is more appropriate to ascribe the superiority of SE-SID-MMD to the mitigation of forgetting.

*Result 2. Compared with Mean Squared Error as the reconstruction loss, the Maximum Mean Discrepancy reconstruction loss enables the quantized embedding to better preserve the information (*i.e.*, the partial order of behavioral-target item embedding distance), thus achieving better recommendation performance.*

## Embedding Initialization (RQ4)

<figure id="fig:RQ4" data-latex-placement="t">
<div class="minipage">
<figure id="fig:RQ3-1">
<p><embed src="figures/RQ4-1.pdf" style="width:99.5%" /> <span id="fig:RQ3-1" data-label="fig:RQ3-1"></span></p>
</figure>
</div>
<div class="minipage">
<figure id="fig:RQ4-2">
<p><embed src="figures/RQ4-2.pdf" style="width:99.5%" /> <span id="fig:RQ4-2" data-label="fig:RQ4-2"></span></p>
</figure>
</div>
<figcaption>(a) Comparison of code embedding initialization where the y-axis denotes nDCG@k. (b) Ablation study on Beauty dataset where the y-axis denotes nDCG@20.</figcaption>
</figure>

To answer **RQ4**, we compare MME-SID with 'MME-SID-random' which randomly initializes the embeddings of semantic IDs. Fig. [11](#fig:RQ4){reference-type="ref" reference="fig:RQ4"}(a) shows that MME-SID-random performs worse. Besides, we calculate the Euclidean distance of each behavioral-target item collaborative embedding after fine-tuning in MME-SID-random. Its $\tau$ between the distance variable of $\boldsymbol{E}_c$ is 0.0508, indicating catastrophic forgetting. By contrast, our MME-SID achieves $\tau=0.2727$ after fine-tuning, which demonstrates a significant relief on forgetting.

*Result 3. Simply discarding the pre-trained code embeddings and randomly initialize them on the downstream tasks would lead to catastrophic forgetting. By contrast, our proposed MME-SID mitigates this phenomenon by initializing with the trained code embeddings, thus preserving the distance information.*

## Ablation Study {#sec:exp:ablation}

We conduct ablation study on Beauty dataset and the results are depicted in Fig. [11](#fig:RQ4){reference-type="ref" reference="fig:RQ4"}(b). Specifically, to demonstrate that the improvement in the performance of MME-SID does not simply stem from an increase in the number of input parameters, we experiment on the modal variant 'MME-random', which has the same number of parameters in input as our MME-SID. Specifically, it replaces the quantized embedding with a new embedding table with randomly initialization of each modality while it is inferior to MME-SID because it can not leverage the intra- and inter-modal correlation from our proposed MM-RQ-VAE. Besides, we also experiment on the single-modal model variant 'SE-random' whose input is only the randomly initialized item ID embeddings. It has the same number of input parameters as E4SRec but achieves a pretty worse performance due to forgetting. Finally, we experiment on the model variant 'w/o Fusion' which removes the multimodal frequency-aware fusion module. The performance decrease indicates the significance of the multimodal frequency-aware fusion module.

# Related Work {#sec:relatedwork}

We summarize the related works on semantic IDs, multimodal recommendation, and large language model for recommendation.

## Semantic IDs for Recommendation {#sec:rw:sid}

Semantic IDs denotes a sequence of tokens to represent users or items in recommendation. Existing works can be categorized into two groups. First, generative models like LLMs use semantic IDs to conduct recommendation or retrieval task in a generative manner [rajput2023recommender; @sun2024learning; @zheng2024adapting; @wang2024learnable]. For example, TIGER [rajput2023recommender] proposes to use the content information of item to generate sequence of semantic tokens, which are further adopted to train the transformer model on the SR task. Nonetheless, they mainly discard the trained code embeddings which are randomly initialize on the downstream tasks, leading to catastrophic forgetting.

Besides, some works treat semantic ID as auxiliary information to enhance the performance of traditional RS [zhang2024learning; @zhang2024towards; @luo2024qarm]. QARM [luo2024qarm] adopts both vector quantization and residual quantization to generate quantitative codes as new features of downstream recommendation model. However, their improvement achieved is usually limited due to the constraints imposed by the traditional model structure. By contrast, our proposed MME-SID unleashes the power of LLMs by adopting multimodal embeddings and the trained quantized embeddings, thus achieving significant improvement on SR.

## LLM4Rec & Multimodal Recommendation

The early works on large language model for recommendation (LLM4Rec) like TALLRec [bao2023tallrec] merely formulate the recommendation task in the natural language format and tune the LLM. Afterward, some works focus on leveraging additional data in different modalities. For example, to integrate textual and collaborative semantic, LC-Rec [zheng2024adapting] first conduct item indexing and proposes different semantic alignment tasks. Nevertheless, they suffer from high inference latency of auto-regressive generation. By contrast, our MME-SID only leverages multimodal embeddings of items and directly calculate the score between output embedding and target item embeddings, which leads to high efficiency.

# Conclusion {#sec:conclusion}

In this paper, we first identify the embedding collapse and catastrophic forgetting issues in the existing works on large language model for sequential recommendation. To tackle them, we propose a novel MME-SID framework by leveraging both multimodal embeddings and semantic IDs whose embeddings are initialized with the trained code embeddings. To better preserve distance information and learn inter-modal connections, we propose a multimodal Residual Quantized Variational Autoencoder (MM-RQ-VAE) using maximum mean discrepancy as the reconstruction loss and a contrastive learning objective. Extensive experiments on three public datasets of Amazon validate the efficacy of the proposed method.

# Pseudo-code {#app:code}

**Stage 1: Encoding** 

Obtain the collaborative embedding from a pre-trained conventional sequential recommender system Obtain the textual and visual embedding using LLM2CLIP

Obtain multimodal semantic IDs and code embeddings

**Stage 2: Fine-tuning** 

The procedure of MME-SID is shown in Alg. [\[alg\]](#alg){reference-type="ref" reference="alg"}, which consists of two stages: (1) Encoding stage including Multimodal Embedding Encoding step (from Line 1 to 2) and Multimodal Embedding Quantization step (from Line 3 to 10); (2) Fine-tuning Stage.

# Experimental Settings {#app:a}

For the data processing, we remove the items lacking title or image in the original dataset. For implementation, AdamW [loshchilov2017fixing] optimizer is adopted and the hyper-parameters are shown in Tab. [\[tab:hyper\]](#tab:hyper){reference-type="ref" reference="tab:hyper"}. we set $\alpha=1$, $\beta=1$e-3, and $\gamma=1$. Besides, the target modules of LoRA are \[gate_proj, down_proj, up_proj\]. Finally, only about 0.19% of all parameters are updated in our experiments.

# ACKNOWLEDGEMENT {#acknowledgement .unnumbered}

This research was partially supported by Hong Kong Research Grants Council's Research Impact Fund (No.R1015-23), Collaborative Research Fund (No.C1043-24GF), General Research Fund (No.11218325), Institute of Digital Medicine of City University of Hong Kong (No.9229503), Tencent (CCF-Tencent Open Fund, Tencent Rhino-Bird Focused Research Program), and National Natural Science Foundation of China (No.62502404).

# GenAI Usage Disclosure {#genai-usage-disclosure .unnumbered}

No GenAI tools were used in any stage of the research and writing.

[^1]: []{#foot1 label="foot1"}<https://github.com/Applied-Machine-Learning-Lab/MME-SID>

[^2]: <https://jmcauley.ucsd.edu/data/amazon/index_2014.html>
