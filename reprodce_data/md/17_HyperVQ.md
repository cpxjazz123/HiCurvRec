# HyperVQ: MLR-based Vector Quantization in Hyperbolic Space {#hypervq-mlr-based-vector-quantization-in-hyperbolic-space .ltx_title .ltx_title_document}

::: ltx_authors
[ [Nabarun Goswami[{.ltx_orcidlogo}](https://orcid.org/0000-0002-3960-5627 "ORCID 0000-0002-3960-5627"){.ltx_ref .ltx_orcid} ]{.ltx_personname}[[ [[Affiliation: ]{.ltx_contact_name}The University of Tokyo, Japan ]{.ltx_contact .ltx_role_affiliation}]{.ltx_author_notes_content}]{.ltx_author_notes}]{.ltx_creator .ltx_role_author} [  ]{.ltx_author_before}[ [Yusuke Mukuta[{.ltx_orcidlogo}](https://orcid.org/0000-0002-7727-5681 "ORCID 0000-0002-7727-5681"){.ltx_ref .ltx_orcid} ]{.ltx_personname}[[ [[Affiliation: ]{.ltx_contact_name}The University of Tokyo, Japan ]{.ltx_contact .ltx_role_affiliation} [[Affiliation: ]{.ltx_contact_name}RIKEN, Japan ]{.ltx_contact .ltx_role_affiliation} [[E-mail ]{.ltx_contact_name}<%7Bnabarungoswami,mukuta,harada%7D@mi.t.u-tokyo.ac.jp> ]{.ltx_contact .ltx_role_email}]{.ltx_author_notes_content}]{.ltx_author_notes}]{.ltx_creator .ltx_role_author} [  ]{.ltx_author_before}[ [Tatsuya Harada[{.ltx_orcidlogo}](https://orcid.org/0000-0002-3712-3691 "ORCID 0000-0002-3712-3691"){.ltx_ref .ltx_orcid} ]{.ltx_personname}[[ [[Affiliation: ]{.ltx_contact_name}The University of Tokyo, Japan ]{.ltx_contact .ltx_role_affiliation} [[Affiliation: ]{.ltx_contact_name}RIKEN, Japan ]{.ltx_contact .ltx_role_affiliation} [[E-mail ]{.ltx_contact_name}<%7Bnabarungoswami,mukuta,harada%7D@mi.t.u-tokyo.ac.jp> ]{.ltx_contact .ltx_role_email}]{.ltx_author_notes_content}]{.ltx_author_notes}]{.ltx_creator .ltx_role_author}
:::

::: {#abstract1 .ltx_abstract}
###### Abstract {#abstract .ltx_title .ltx_title_abstract}

The success of models operating on tokenized data has led to an increased demand for effective tokenization methods, particularly when applied to vision or auditory tasks, which inherently involve non-discrete data. One of the most popular tokenization methods is Vector Quantization (VQ), a key component of several recent state-of-the-art methods across various domains. Typically, a VQ Variational Autoencoder (VQVAE) is trained to transform data to and from its tokenized representation. However, since the VQVAE is trained with a reconstruction objective, there is no constraint for the embeddings to be well disentangled, a crucial aspect for using them in discriminative tasks. Recently, several works have demonstrated the benefits of utilizing hyperbolic spaces for representation learning. Hyperbolic spaces induce compact latent representations due to their exponential volume growth and inherent ability to model hierarchical and structured data. In this work, we explore the use of hyperbolic spaces for vector quantization (HyperVQ), formulating the VQ operation as a hyperbolic Multinomial Logistic Regression (MLR) problem, in contrast to the Euclidean K-Means clustering used in VQVAE. Through extensive experiments, we demonstrate that hyperVQ performs comparably in reconstruction and generative tasks while outperforming VQ in discriminative tasks and learning a highly disentangled latent space.
:::

::: ltx_keywords
###### Keywords:  {#keywords .ltx_title .ltx_title_keywords}

Hyperbolic Neural Networks Vector Quantization
:::

::::::::: {#S1 .section .ltx_section}
## [1 ]{.ltx_tag .ltx_tag_section}Introduction {#introduction .ltx_title .ltx_title_section}

::: {#S1.p1 .ltx_para}
Tokenization has become an essential step in numerous data processing pipelines with the surge of transformer-based models applied to diverse tasks and domains. While tokenizing discrete data like text is straightforward, continuous data types such as images or audio demand a distinct approach.
:::

::: {#S1.p2 .ltx_para}
Typically, to discretize data, a VQVAE \[[35](#bib.bib35){.ltx_ref}\] is employed, and the resulting discrete tokens serve as input for training other token-based models. The choice of tokenization method significantly influences the model's performance, depending on the task. For instance, tokens trained with reconstruction objectives excel in generative tasks such as VQVAE \[[35](#bib.bib35){.ltx_ref}\] and soundstream \[[37](#bib.bib37){.ltx_ref}\], where the goal is to reconstruct input or generate new samples. In contrast, discriminative tasks like quality-independent representation learning for robust image classification \[[36](#bib.bib36){.ltx_ref}\] or learning semantic speech representations \[[3](#bib.bib3){.ltx_ref}\] utilize a discriminative objective, guiding tokens to be less redundant and more discriminative. Additionally, disentangled features simplify the learning process for other models built on top of tokenized representations. In this work, we explore a disentangled tokenization method suitable for both generative and discriminative tasks.
:::

::: {#S1.p3 .ltx_para}
Recent trends highlight the advantages of learning representations in non-Euclidean spaces, especially the capability of hyperbolic spaces to naturally represent hierarchical data and induce compact embeddings due to exponential volume growth with radius. Hyperbolic representations are known for better generalization, less overfitting, reduced computational complexity, lower data requirements, and preservation of local and geometric information \[[26](#bib.bib26){.ltx_ref}\]. Several works have explored hyperbolic spaces for learning text representations \[[23](#bib.bib23){.ltx_ref}\], images \[[15](#bib.bib15){.ltx_ref}, [1](#bib.bib1){.ltx_ref}\], audio \[[27](#bib.bib27){.ltx_ref}\], etc., demonstrating advantages over Euclidean counterparts.
:::

::: {#S1.p4 .ltx_para}
In this work, we harness the properties of hyperbolic spaces to develop a robust and efficient tokenization method. We propose formulating the nearest neighbor search problem in VQ as a multinomial logistic regression in hyperbolic space, with quantized vectors serving as representative points of hyperbolic decision hyperplanes. Our approach, HyperVQ, differs from Gumbel Vector quantization (GumbelVQ) \[[2](#bib.bib2){.ltx_ref}\], which predicts codebook vector indices and is trained using the straight-through estimator \[[4](#bib.bib4){.ltx_ref}\]. The key distinctions lie in our choice of the latent space and the selection of representative points as codebook vectors, rather than optimizing a separate codebook matrix. The hyperbolic MLR formulation encourages embeddings to be highly localized within regions enclosed by decision hyperplanes, thus inducing implicit disentanglement of the latent space. Moreover, selecting a representative point on the decision hyperplane as the codebook vector enhances robustness to noise and outliers, ensuring a stable training process less dependent on codebook vector initialization. Experimental results validate that the proposed method improves the discriminative performance of tokenization while maintaining generative performance.
:::

::: {#S1.p5 .ltx_para}
The contributions of this work are summarized as follows:
:::

::: {#S1.p6 .ltx_para}
- [[•]{.ltx_tag .ltx_tag_item}]{#S1.I1.i1}

  ::: {#S1.I1.i1.p1 .ltx_para}
  First realization, to the best of our knowledge, of a vector quantization method, a key building block of modern deep learning architectures, for hyperbolic spaces.
  :::
- [[•]{.ltx_tag .ltx_tag_item}]{#S1.I1.i2}

  ::: {#S1.I1.i2.p1 .ltx_para}
  Definition of geometrically constrained codebook vectors, leading to enhanced disentanglement and compact latent representations.
  :::
- [[•]{.ltx_tag .ltx_tag_item}]{#S1.I1.i3}

  ::: {#S1.I1.i3.p1 .ltx_para}
  Demonstration of HyperVQ's ability to improve discriminative performance while maintaining generative performance.
  :::
:::
:::::::::

::::::::::: {#S2 .section .ltx_section}
## [2 ]{.ltx_tag .ltx_tag_section}Related Work {#related-work .ltx_title .ltx_title_section}

:::::: {#S2.SS1 .section .ltx_subsection}
### [2.1 ]{.ltx_tag .ltx_tag_subsection}Discrete Representation Learning {#discrete-representation-learning .ltx_title .ltx_title_subsection}

::: {#S2.SS1.p1 .ltx_para}
Discrete representation of data is essential for various purposes, including compression and tokenization. While vector quantization \[[10](#bib.bib10){.ltx_ref}\] has been a critical component of classical signal processing methods, it has gained significant traction in the deep learning community. First proposed in \[[35](#bib.bib35){.ltx_ref}\], the VQVAE applies vector quantization to the latent space of a VAE, transitioning from a continuous to a discrete latent space. This approach offers advantages, such as learning powerful priors on the discrete space, as demonstrated by pixelCNN \[[24](#bib.bib24){.ltx_ref}\].
:::

::: {#S2.SS1.p2 .ltx_para}
More recently, tokenized image synthesis methods like VQGAN \[[8](#bib.bib8){.ltx_ref}\], VQGAN+CLIP \[[5](#bib.bib5){.ltx_ref}\], and VQ-Diffusion \[[11](#bib.bib11){.ltx_ref}\] have shown impressive results in image generation. While discrete representation has excelled in generative tasks, vector quantization has also been integrated into discriminative tasks. For instance, Yang et al. \[[36](#bib.bib36){.ltx_ref}\] proposed combining quantized representation with unquantized ones for quality-independent representation learning, and Lu et al. \[[21](#bib.bib21){.ltx_ref}\] introduced a hierarchical vector quantized transformer for unsupervised anomaly detection. Vector quantization's applicability extends beyond computer vision to domains such as audio \[[3](#bib.bib3){.ltx_ref}, [37](#bib.bib37){.ltx_ref}, [2](#bib.bib2){.ltx_ref}\].
:::

::: {#S2.SS1.p3 .ltx_para}
While several works have explored enhancing vector quantization operations to address issues like index collapse \[[19](#bib.bib19){.ltx_ref}, [29](#bib.bib29){.ltx_ref}, [34](#bib.bib34){.ltx_ref}\], to the best of our knowledge, no work has explored simultaneously improving the generative and discriminative capabilities of quantized representations.
:::
::::::

:::::: {#S2.SS2 .section .ltx_subsection}
### [2.2 ]{.ltx_tag .ltx_tag_subsection}Hyperbolic Deep Learning {#hyperbolic-deep-learning .ltx_title .ltx_title_subsection}

::: {#S2.SS2.p1 .ltx_para}
Non-Euclidean geometry offers a promising approach to uncover inherent geometrical structures in high-dimensional data. Hyperbolic spaces, known for their exponential volume growth with respect to radius, induce low-distortion embeddings and provide better model interpretation \[[26](#bib.bib26){.ltx_ref}\]. Hyperbolic embeddings exhibit robustness to noise and outliers and demonstrate better generalization capabilities with reduced overfitting, computational complexity, and data requirements \[[23](#bib.bib23){.ltx_ref}, [15](#bib.bib15){.ltx_ref}\].
:::

::: {#S2.SS2.p2 .ltx_para}
Various works, including \[[9](#bib.bib9){.ltx_ref}, [32](#bib.bib32){.ltx_ref}\], lay the mathematical foundation for creating neural networks in hyperbolic space. Building upon these foundations, methods have been proposed to address tasks such as image segmentation \[[1](#bib.bib1){.ltx_ref}\], audio source separation \[[27](#bib.bib27){.ltx_ref}\], image-text representation learning \[[7](#bib.bib7){.ltx_ref}\], and variational autoencoders \[[22](#bib.bib22){.ltx_ref}, [33](#bib.bib33){.ltx_ref}\].
:::

::: {#S2.SS2.p3 .ltx_para}
While a solid foundation of hyperbolic neural network building blocks have been laid, there still lacks a principled and effective vector quantization method utilizing the hyperbolic space. Since VQ is such an important mechanism of several modern neural network architectures across domains. In this work, we explore the definition of a VQ method for the hyperbolic space which can improve feature disentanglement while maining the geometric properties of the quantized latents.
:::
::::::
:::::::::::

::::::::::::::::::: {#S3 .section .ltx_section}
## [3 ]{.ltx_tag .ltx_tag_section}Preliminaries {#preliminaries .ltx_title .ltx_title_section}

::: {#S3.p1 .ltx_para}
In this section, we provide a concise overview of non-Euclidean geometry and relevant theories crucial for understanding the foundations of our work. While we touch upon the basics, for an in-depth exploration, we recommend referring to \[[9](#bib.bib9){.ltx_ref}\]. Additionally, we introduce the concepts of vector quantization and vector quantized variational autoencoders, laying the groundwork for the subsequent discussions.
:::

:::::::::::: {#S3.SS1 .section .ltx_subsection}
### [3.1 ]{.ltx_tag .ltx_tag_subsection}Hyperbolic Geometry {#hyperbolic-geometry .ltx_title .ltx_title_subsection}

:::: {#S3.SS1.SSSx1 .section .ltx_subsubsection}
#### Riemannian Manifold {#riemannian-manifold .ltx_title .ltx_title_subsubsection}

::: {#S3.SS1.SSSx1.p1 .ltx_para}
A manifold is a $n$-dimensional topological space $\mathcal{M}$, such that $\forall x\in\mathcal{M}$, the tangent space, $\mathcal{T}_{x}\mathcal{M}$ of $\mathcal{M}$ at $x$, can be approximated by $\mathbb{R}^{n}$. A manifold paired with a group of Riemannian metric tensors, $g_{x}:\mathcal{T}_{x}\mathcal{M}\times\mathcal{T}_{x}\mathcal{M}\rightarrow\mathbb{R}^{n}$, is called a Riemannian manifold $(\mathcal{M},g)$.
:::
::::

::::: {#S3.SS1.SSSx2 .section .ltx_subsubsection}
#### Hyperbolic Space and Poincaré Ball Model {#hyperbolic-space-and-poincaré-ball-model .ltx_title .ltx_title_subsubsection}

<figure id="S3.F1" class="ltx_figure ltx_align_floatright" style="width:50%;">

<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S3.F1.3" class="ltx_text" style="font-size:90%;">Figure 1</span>: </span><span id="S3.F1.4" class="ltx_text" style="font-size:90%;">Illustration of the Poincaré ball model and its associated exponential and logarithmic maps</span></figcaption>
</figure>

::: {#S3.SS1.SSSx2.p1 .ltx_para}
A Riemannian manifold is called a hyperbolic space if its sectional curvature is negative everywhere. There are several models to represent the $n$-dimensional hyperbolic space with constant negative curvature, such as the Hyperboloid model, the Poincaré ball model, the Beltrami-Klein model, etc.
:::

::: {#S3.SS1.SSSx2.p2 .ltx_para}
In this work, we use the Poincaré ball model, which is defined by the pairing of the manifold $\mathbb{P}_{c}^{n}=\left\{x\in\mathbb{R}^{n}\mid\|x\|<\frac{1}{\sqrt{c}}\right\}$ and the metric $g_{x}^{\mathbb{P}}=\lambda_{x}^{2}g_{x}^{\mathbb{R}^{n}}$ where $c$ is the radius of the ball, $g_{x}^{\mathbb{R}^{n}}$ is the Euclidean metric on $\mathbb{R}^{n}$ and $\lambda_{x}=2(1-\|x\|^{2})^{-1}$ is called the conformal factor between the two metrics. Two metrics are conformal if they define the same angles.
:::
:::::

:::: {#S3.SS1.SSSx3 .section .ltx_subsubsection}
#### Gyrovector Spaces and Poincaré Operations {#gyrovector-spaces-and-poincaré-operations .ltx_title .ltx_title_subsubsection}

::: {#S3.SS1.SSSx3.p1 .ltx_para}
Gyrovector spaces provide an algebraic structure to the hyperbolic space, which is analogous to the vector space structure of the Euclidean space. Several operations on the Poincaré ball model $\mathbb{P}_{c}^{n}$ are defined under this framework such as Möbius addition $\oplus_{c}$, distance between points on the manifold $d_{c}(x,y)$, exponential and logarithmic maps. We refer the reader to  \[[9](#bib.bib9){.ltx_ref}\] for a detailed explanation of these operations. Here we present the definitions of the exponential and logarithmic maps which are pertinent to our work. The following operations are defined under the framework of gyrovector spaces and considering the Poincaré ball model $\mathbb{P}_{c}^{n}$:

  -- -------------------------------- ------------------------------------------------------------------------------------------------------------------------------------------------------------ -- ----------------------------------------------------
     $\displaystyle\exp_{x}^{c}(v)$   $\displaystyle=x\oplus_{c}\left(\tanh\left(\sqrt{c}\frac{\lambda_{x}\|v\|}{2}\right)\frac{v}{\sqrt{c}\|v\|}\right)$                                             [(1)]{.ltx_tag .ltx_tag_equation .ltx_align_right}
     $\displaystyle\log_{x}^{c}(y)$   $\displaystyle=\frac{2}{\sqrt{c}\lambda_{x}}\tanh^{-1}\left(\sqrt{c}\left\|-x\oplus_{c}y\right\|\right)\frac{-x\oplus_{c}y}{\left\|-x\oplus_{c}y\right\|}$      [(2)]{.ltx_tag .ltx_tag_equation .ltx_align_right}
  -- -------------------------------- ------------------------------------------------------------------------------------------------------------------------------------------------------------ -- ----------------------------------------------------

The exponential and logarithmic maps allow us to move between the tangent space (Euclidean) and the manifold as shown in [[Fig.]{.ltx_text .ltx_ref_tag} [1]{.ltx_text .ltx_ref_tag}](#S3.F1 "In Hyperbolic Space and Poincaré Ball Model ‣ 3.1 Hyperbolic Geometry ‣ 3 Preliminaries ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}.
:::
::::

:::: {#S3.SS1.SSSx4 .section .ltx_subsubsection}
#### Poincaré Hyperplanes, MLR and Unidirectional MLR {#poincaré-hyperplanes-mlr-and-unidirectional-mlr .ltx_title .ltx_title_subsubsection}

::: {#S3.SS1.SSSx4.p1 .ltx_para}
In \[[9](#bib.bib9){.ltx_ref}\], the authors generalized the concept of a hyperplane in Euclidean space to hyperbolic space, by defining it as the set of all geodesics containing an arbitrary point $p\in\mathbb{P}_{c}^{n}$ and orthogonal to a tangent vector $a\in\mathcal{T}_{p}\mathbb{P}_{c}^{n}\setminus\{\mathbf{0}\}$.

  -- -------------------------------------------------------------------------------------------------- -- ----------------------------------------------------
     $$H_{a,p}^{c}=\left\{x\in\mathbb{P}_{c}^{n}:\left\langle-p\oplus_{c}x,a\right\rangle=0\right\}$$      [(3)]{.ltx_tag .ltx_tag_equation .ltx_align_right}
  -- -------------------------------------------------------------------------------------------------- -- ----------------------------------------------------

However, as shown in  \[[32](#bib.bib32){.ltx_ref}\], this definition causes over-parameterization of the hyperplane. They instead proposed an unidirectional hyperplane formulation by fixing the choice of the point on the manifold to be parallel to the normal vector. This is done by introducing a new scalar parameter $r_{k}\in\mathbb{R}$ which allows the definition of the bias vector in terms of $r_{k}$ and the normal vector $a_{k}$, as,

  -- -------------------------------------- -- ----------------------------------------------------
     $$q_{k}=\exp^{c}_{0}(r_{k}[a_{k}])$$      [(4)]{.ltx_tag .ltx_tag_equation .ltx_align_right}
  -- -------------------------------------- -- ----------------------------------------------------

and correspondingly, the hyperplane can be defined in terms of $q_{k}$ as,

  -- ---------------------------------------------------------------------------------------------------------------------------------------- -- ----------------------------------------------------
     $$\quad\bar{H}_{a_{k},r_{k}}^{c}\coloneqq\left\{x\in\mathbb{P}_{c}^{n}\mid\left\langle-q_{k}\oplus_{c}x,a_{k}\right\rangle=0\right\}$$      [(5)]{.ltx_tag .ltx_tag_equation .ltx_align_right}
  -- ---------------------------------------------------------------------------------------------------------------------------------------- -- ----------------------------------------------------

Following this new formulation, the hyperbolic multinomial logistic regression (MLR), which is a generalization of the Euclidean MLR formulation (from the perspective of distances to margin hyperplanes), to perform classification tasks in hyperbolic space was defined. The unidirectional hyperbolic MLR formulation given $K$ classes, $k\in\{1,2,\ldots,K\}$ and for all $x\in\mathbb{P}_{c}^{n}$ is defined as follows:

+---+-----------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------+---+---------------------------------------------------------+
|   | $\displaystyle v_{k}$ | $\displaystyle=p(y=k\mid x)$                                                                                                                                                |   | [(6)]{.ltx_tag .ltx_tag_equationgroup .ltx_align_right} |
+---+-----------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------+---+                                                         |
|   |                       | $\displaystyle\propto\operatorname{sign}\left(\left\langle-q_{k}\oplus_{c}x,a_{k}\right\rangle\right)\left\|a_{k}\right\|d_{c}\left(z_{h},\bar{H}_{a_{k},r_{k}}^{c}\right)$ |   |                                                         |
+---+-----------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------+---+---------------------------------------------------------+
:::
::::
::::::::::::

::::::: {#S3.SS2 .section .ltx_subsection}
### [3.2 ]{.ltx_tag .ltx_tag_subsection}Vector Quantization and VQVAE {#vector-quantization-and-vqvae .ltx_title .ltx_title_subsection}

::: {#S3.SS2.p1 .ltx_para}
Vector Quantization (VQ) is a data compression and signal processing technique that approximates a continuous input signal $z_{e}\in\mathbb{R}^{N}$ by mapping it to the nearest vector from a codebook $C=\{C_{1},C_{2},\ldots,C_{K}\}$ of $K$ codebook vectors. This mapping is defined as $k=q(z_{e})=\arg\min_{k}\lVert z_{e}-C_{k}\rVert$, where $k$ is the index of the nearest codebook vector, and the quantized approximation $\hat{z_{e}}=z_{q}=C_{k}$. VQ is crucial in image and speech compression, clustering, and quantization tasks, where it simplifies data while preserving essential information.
:::

::: {#S3.SS2.p2 .ltx_para}
Building on the concept of VQ, the Vector Quantized Variational Autoencoder (VQVAE) introduces a discrete latent representation between the encoder and decoder stages of a Variational Autoencoder (VAE). The encoder outputs a continuous latent representation $z_{e}$, which is quantized into $z_{q}$ using the VQ process for the decoder to reconstruct the input. To enable end-to-end training despite the non-differentiable nature of the quantization step, a straight-through estimator is employed, allowing gradients to pass through. The loss function incorporates a commitment loss to ensure the encoder reliably maps inputs to specific codebook vectors:
:::

::: {#S3.SS2.p3 .ltx_para}
  -- ------------------- ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- -- ----------------------------------------------------
     $\displaystyle L$   $\displaystyle=\log p\left(x\mid z_{q}\right)+\left\|\operatorname{sg}\left[z_{e}\right]-z_{q}\right\|_{2}^{2}+\beta\left\|z_{e}-\operatorname{sg}[z_{q}]\right\|_{2}^{2}$      [(7)]{.ltx_tag .ltx_tag_equation .ltx_align_right}
  -- ------------------- ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- -- ----------------------------------------------------
:::

::: {#S3.SS2.p4 .ltx_para}
Here, $\operatorname{sg}$ indicates the stop-gradient operation, and $\beta$ balances the commitment loss. Further developments in VQVAE have explored alternative quantization strategies, such as using Gumbel Softmax \[[4](#bib.bib4){.ltx_ref}\] for codebook vector selection  \[[2](#bib.bib2){.ltx_ref}\], enhancing the model's flexibility and application range.
:::
:::::::
:::::::::::::::::::

:::::::::::::::::::::::: {#S4 .section .ltx_section}
## [4 ]{.ltx_tag .ltx_tag_section}Method {#method .ltx_title .ltx_title_section}

::: {#S4.p1 .ltx_para}
We propose to formulate the Vector Quantization (VQ) operation as a multinomial logistic regression in hyperbolic space. To enhance the disentanglement of the codebook vectors, we suggest using the representative points of the decision hyperplanes as the codebook vectors, instead of learning a separate embedding matrix. [[Fig.]{.ltx_text .ltx_ref_tag} [2]{.ltx_text .ltx_ref_tag}](#S4.F2 "In 4 Method ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref} illustrates the overall pipeline of an encoder-decoder network with integrated HyperVQ. The encoder and decoder operate in Euclidean space, while vector quantization occurs in hyperbolic space. The architectures of the encoder and decoder can vary depending on the task at hand. [[Algorithm]{.ltx_text .ltx_ref_tag} [1]{.ltx_text .ltx_ref_tag}](#alg1 "In Geometrically Constrained Codebook Vectors ‣ 4.2 Difficulty of Central Measure in Hyperbolic Spaces ‣ 4 Method ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref} presents task-agnostic pseudocode for training models with HyperVQ.
:::

<figure id="S4.F2" class="ltx_figure">
<img src="2403.13015v1/pipeline.png" id="S4.F2.g1" class="ltx_graphics ltx_centering ltx_img_landscape" style="aspect-ratio:429/115;" width="429" height="115" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S4.F2.3" class="ltx_text" style="font-size:90%;">Figure 2</span>: </span><span id="S4.F2.4" class="ltx_text" style="font-size:90%;">Illustration of HyperVQ in a VQVAE setting. The key steps are the projection of the euclidean embeddings to the hyperbolic space, classification of the projected embeddings to one of <span class="math inline">\(K\)</span> classes, and utilization of the representative point on the hyperplane, <span class="math inline">\(q_{k}\)</span> as the codebook vector which is projected back to the Euclidean space.</span></figcaption>
</figure>

::: {#S4.p2 .ltx_para}
In the following subsections, we provide a detailed description of HyperVQ, followed by architecture descriptions tailored to different tasks.
:::

::::::: {#S4.SS1 .section .ltx_subsection}
### [4.1 ]{.ltx_tag .ltx_tag_subsection}HyperVQ {#hypervq .ltx_title .ltx_title_subsection}

:::::: {#S4.SS1.SSSx1 .section .ltx_subsubsection}
#### Projection {#projection .ltx_title .ltx_title_subsubsection}

::: {#S4.SS1.SSSx1.p1 .ltx_para}
The latent representation $z_{e}\in\mathbb{R}^{d}$ is projected onto the Poincaré ball $\mathbb{P}_{c}^{n}$ using the exponential map $\exp^{c}_{0}$ ([[Eq.]{.ltx_text .ltx_ref_tag} [1]{.ltx_text .ltx_ref_tag}](#S3.E1 "In Gyrovector Spaces and Poincaré Operations ‣ 3.1 Hyperbolic Geometry ‣ 3 Preliminaries ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}), which gives us the projected latent representation $z_{h}\in\mathbb{P}_{c}^{n}$. We also use the safe projection method suggested in \[[9](#bib.bib9){.ltx_ref}\],
:::

::: {#S4.SS1.SSSx1.p2 .ltx_para}
  -- ----------------------- ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- -- ----------------------------------------------------
     $\displaystyle z_{h}$   $\displaystyle=\begin{cases}\frac{\exp^{c}_{0}(z_{e})}{\|\exp^{c}_{0}(z_{e})\|_{2}}\cdot\frac{1-\epsilon}{\sqrt{c}}&\text{if }\|\exp^{c}_{0}(z_{e})\|_{2}>\frac{1-\epsilon}{\sqrt{c}}\\      [(8)]{.ltx_tag .ltx_tag_equation .ltx_align_right}
                             \exp^{c}_{0}(z_{e})&\text{otherwise}\end{cases}$                                                                                                                                             
  -- ----------------------- ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- -- ----------------------------------------------------
:::

::: {#S4.SS1.SSSx1.p3 .ltx_para}
which prevents numerical instability when the norm of the projected latent representation is close to the boundary of the Poincaré ball.
:::
::::::
:::::::

::::::::::: {#S4.SS2 .section .ltx_subsection}
### [4.2 ]{.ltx_tag .ltx_tag_subsection}Difficulty of Central Measure in Hyperbolic Spaces {#difficulty-of-central-measure-in-hyperbolic-spaces .ltx_title .ltx_title_subsection}

::::: {#S4.SS2.SSSx1 .section .ltx_subsubsection}
#### Hyperbolic MLR for Vector Quantization {#hyperbolic-mlr-for-vector-quantization .ltx_title .ltx_title_subsubsection}

::: {#S4.SS2.SSSx1.p1 .ltx_para}
Once we obtain the projected embeddings $z_{h}$, we need to map them to a codebook vector. In principle, we follow the Gumbel Vector Quantization \[[2](#bib.bib2){.ltx_ref}\] method to regress the logits for codebook vector selection. To accommodate the fact that our embeddings are projected onto the hyperbolic space, we perform hyperbolic multinomial logistic regression. The hyperplane formulation in [[Eq.]{.ltx_text .ltx_ref_tag} [3]{.ltx_text .ltx_ref_tag}](#S3.E3 "In Poincaré Hyperplanes, MLR and Unidirectional MLR ‣ 3.1 Hyperbolic Geometry ‣ 3 Preliminaries ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref} requires two $n$-dimensional parameters: an arbitrary bias vector $p_{k}$ lying on the manifold $\mathbb{P}_{c}^{n}$ and the normal vector $a_{k}$ lying on its tangent space $\mathcal{T}_{p_{k}}\mathbb{P}_{c}^{n}$. Instead we use the unidirectional MLR as given in [[Eq.]{.ltx_text .ltx_ref_tag} [5]{.ltx_text .ltx_ref_tag}](#S3.E5 "In Poincaré Hyperplanes, MLR and Unidirectional MLR ‣ 3.1 Hyperbolic Geometry ‣ 3 Preliminaries ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, which has several advantage. Firstly, it reduces the number of parameters from $2n$ to $n+1$. Secondly, it provides a way to succinctly capture all relevant information about the decision hyperplane using the bias vector on the manifold, $q_{k}$. Finally, since the parameter $r_{k}$ is scalar, and $a_{k}$ lies on the Euclidean tangent space, standard gradient optimization methods can be utilized for training.
:::

::: {#S4.SS2.SSSx1.p2 .ltx_para}
This allows us to predict the logits and choose $q_{k}$ as a fixed and single point representing each decision hyperplane. The logits from the MLR are converted to one-hot vectors using the Gumbel Softmax \[[14](#bib.bib14){.ltx_ref}\], and the gradients are passed through the quantization layer using the straight-through estimator \[[4](#bib.bib4){.ltx_ref}\].
:::
:::::

::::::: {#S4.SS2.SSSx2 .section .ltx_subsubsection}
#### Geometrically Constrained Codebook Vectors {#geometrically-constrained-codebook-vectors .ltx_title .ltx_title_subsubsection}

::: {#S4.SS2.SSSx2.p1 .ltx_para}
The choice of the codebook vector is crucial in training a vector quantized model. Typical choices include cluster centroids of online K-Means clustering in VQVAE or an embedding matrix in the case of Gumbel Vector Quantization (GumbelVQ). While cluster centroids from K-Means capture the underlying geometric properties of the latent space, the embedding matrix in case of GumbelVQ do not have such geometric properties and reconstruction objective tends to mold the vectors in a way that makes it easier to reconstruct the input.
:::

::: {#S4.SS2.SSSx2.p2 .ltx_para}
However, central measure computations in hyperbolic space are not straightforward \[[20](#bib.bib20){.ltx_ref}\] and require expensive iterative computations. Also, as the vectors get closer to the boundary of the Poincaré ball, distances grow exponentially, which can create numerical instability due to limitations of floating point arithmetic in computers. Apart from that, neither of these choices incentivizes the codebook vectors to be disentangled.
:::

::: {#S4.SS2.SSSx2.p3 .ltx_para}
Therefore, what we seek in a codebook vector is representation of the geometrical structure of embeddings assigned to it and disentanglement. One such entity is $q_{k}$, a point on the manifold that uniquely represents both the position and orientation of each of the $k$ decision hyperplanes. The added advantage of using the representative point of the decision hyperplanes is that they are naturally disentangled and are not influenced by outliers. Additionally, the decoder is forced to use these disentangled features for reconstruction, thereby retaining the high discriminative ability of the quantized features.
:::

::: {#S4.SS2.SSSx2.p4 .ltx_para}
Since our decoder is Euclidean, we need to project $q_{k}$ back to the Euclidean space, using the logarithmic map ([[Eq.]{.ltx_text .ltx_ref_tag} [2]{.ltx_text .ltx_ref_tag}](#S3.E2 "In Gyrovector Spaces and Poincaré Operations ‣ 3.1 Hyperbolic Geometry ‣ 3 Preliminaries ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}) and using [[Eq.]{.ltx_text .ltx_ref_tag} [4]{.ltx_text .ltx_ref_tag}](#S3.E4 "In Poincaré Hyperplanes, MLR and Unidirectional MLR ‣ 3.1 Hyperbolic Geometry ‣ 3 Preliminaries ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, we have,

+---+-------------------------------------------------------------+---+----------------------------------------------------+
|   | $\displaystyle\begin{split}z_{q}&=\log^{c}_{0}(q_{k})\\     |   | [(9)]{.ltx_tag .ltx_tag_equation .ltx_align_right} |
|   | &=\log^{c}_{0}(\exp^{c}_{0}(r_{k}[a_{k}]))\\                |   |                                                    |
|   | &=r_{k}[a_{k}]\end{split}$                                  |   |                                                    |
+---+-------------------------------------------------------------+---+----------------------------------------------------+

Thus, the codebook vector is the product of the normal vector $a_{k}$ and the scalar parameter $r_{k}$.
:::

<figure id="alg1" class="ltx_float ltx_float_algorithm ltx_framed ltx_framed_top">
<div id="alg1.4" class="ltx_listing ltx_framed ltx_framed_topbottom">
<div id="alg1.l1" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l1.1" class="ltx_text" style="font-size:80%;">1:</span></span> <span id="alg1.l1.3" class="ltx_text ltx_font_bold">Initialization:</span> Initial network parameters of Encoder (<span class="math inline">\(\theta_{E}\)</span>), Decoder (<span class="math inline">\(\theta_{D}\)</span>), and Quantizer (<span class="math inline">\(\theta_{Q}=\{a_{k},r_{k}\}\)</span> for <span class="math inline">\(k=0,1,\ldots,K\)</span> ) and temperature, <span class="math inline">\(\tau\in[\tau_{\text{max}},\tau_{\text{min}}]\)</span>, and decay factor <span class="math inline">\(\delta\)</span>
</div>
<div id="alg1.l2" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l2.1" class="ltx_text" style="font-size:80%;">2:</span></span> <span id="alg1.l2.3" class="ltx_text ltx_font_bold">Training:</span>
</div>
<div id="alg1.l3" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l3.1" class="ltx_text" style="font-size:80%;">3:</span></span> <span id="alg1.l3.3" class="ltx_text ltx_font_bold">for</span> each iteration, <span class="math inline">\(j\)</span> <span id="alg1.l3.4" class="ltx_text ltx_font_bold">do</span>
</div>
<div id="alg1.l4" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l4.1" class="ltx_text" style="font-size:80%;">4:</span></span>   sample data, <span class="math inline">\(x\)</span>
</div>
<div id="alg1.l5" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l5.1" class="ltx_text" style="font-size:80%;">5:</span></span>   <span class="math inline">\(z_{e}=\operatorname{Encoder}(x)\)</span>
</div>
<div id="alg1.l6" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l6.1" class="ltx_text" style="font-size:80%;">6:</span></span>   <span class="math inline">\(z_{h}=\exp^{c}_{0}(z_{e})\)</span>
</div>
<div id="alg1.l7" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l7.1" class="ltx_text" style="font-size:80%;">7:</span></span>   <span class="math inline">\(logits=\text{unidirectional\_mlr}(z_{h})\)</span> (<a href="#S3.E6" class="ltx_ref" title="In Poincaré Hyperplanes, MLR and Unidirectional MLR ‣ 3.1 Hyperbolic Geometry ‣ 3 Preliminaries ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"><span class="ltx_text ltx_ref_tag">Eq.</span> <span class="ltx_text ltx_ref_tag">6</span></a>)
</div>
<div id="alg1.l8" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l8.1" class="ltx_text" style="font-size:80%;">8:</span></span>   <span class="math inline">\(k=\operatorname{argmax}(\operatorname{gumbel\_softmax}(logits,\tau))\)</span>
</div>
<div id="alg1.l9" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l9.1" class="ltx_text" style="font-size:80%;">9:</span></span>   <span class="math inline">\(z_{q}=r_{k}[a_{k}]\)</span> (<a href="#S4.E9" class="ltx_ref" title="In Geometrically Constrained Codebook Vectors ‣ 4.2 Difficulty of Central Measure in Hyperbolic Spaces ‣ 4 Method ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"><span class="ltx_text ltx_ref_tag">Eq.</span> <span class="ltx_text ltx_ref_tag">9</span></a>)
</div>
<div id="alg1.l10" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l10.1" class="ltx_text" style="font-size:80%;">10:</span></span>   <span class="math inline">\(\tau=\max\left(\tau_{\max}\cdot\delta^{j},\tau_{\min}\right)\)</span>
</div>
<div id="alg1.l11" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l11.1" class="ltx_text" style="font-size:80%;">11:</span></span>   <span class="math inline">\(y=\operatorname{Decoder}(z_{q})\)</span>
</div>
<div id="alg1.l12" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l12.1" class="ltx_text" style="font-size:80%;">12:</span></span>   Update <span class="math inline">\(\theta_{E},\theta_{D},\theta_{Q}\)</span> by gradient descent
</div>
<div id="alg1.l13" class="ltx_listingline">
<span class="ltx_tag ltx_tag_listingline"><span id="alg1.l13.1" class="ltx_text" style="font-size:80%;">13:</span></span> <span id="alg1.l13.3" class="ltx_text ltx_font_bold">end</span> <span id="alg1.l13.4" class="ltx_text ltx_font_bold">for</span>
</div>
</div>
<figcaption><span class="ltx_tag ltx_tag_float"><span id="alg1.3" class="ltx_text ltx_font_bold">Algorithm 1</span> </span> HyperVQ Training</figcaption>
</figure>
:::::::
:::::::::::

::::::: {#S4.SS3 .section .ltx_subsection}
### [4.3 ]{.ltx_tag .ltx_tag_subsection}Model Architectures {#model-architectures .ltx_title .ltx_title_subsection}

:::: {#S4.SS3.SSSx1 .section .ltx_subsubsection}
#### VQVAE {#vqvae .ltx_title .ltx_title_subsubsection}

::: {#S4.SS3.SSSx1.p1 .ltx_para}
We utilize the architecture depicted in [[Fig.]{.ltx_text .ltx_ref_tag} [2]{.ltx_text .ltx_ref_tag}](#S4.F2 "In 4 Method ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref} for the VQVAE. The encoder comprises an initial convolutional encoder block, followed by a stack of residual blocks, before being passed through the quantization layer. The decoder is the inverse of the encoder, with the residual blocks and the convolutional encoder block replaced by a transposed convolutional decoder block for upsampling. The quantization layer adopts the hyperbolic MLR formulation, as described in [[Sec.]{.ltx_text .ltx_ref_tag} [4.1]{.ltx_text .ltx_ref_tag}](#S4.SS1 "4.1 HyperVQ ‣ 4 Method ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}. The model is trained end-to-end using the mean squared error (MSE) loss between the input and the reconstructed output.
:::
::::

:::: {#S4.SS3.SSSx2 .section .ltx_subsubsection}
#### Classification {#classification .ltx_title .ltx_title_subsubsection}

::: {#S4.SS3.SSSx2.p1 .ltx_para}
We employ the pretrained VQVAE as the feature extractor for the classification task. The architecture is depicted in [[Fig.]{.ltx_text .ltx_ref_tag} [3]{.ltx_text .ltx_ref_tag}](#S4.F3 "In Classification ‣ 4.3 Model Architectures ‣ 4 Method ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, where we utilize a lightweight classifier consisting of a convolutional layer with ReLU activation, followed by a global average pooling layer and two fully connected layers to obtain the logits. Only the classifier block is trained using the cross-entropy loss, while keeping the parameters of the convolutional encoder, residual blocks, and the quantization layer fixed. Since we use the codebook vectors given by [[Eq.]{.ltx_text .ltx_ref_tag} [9]{.ltx_text .ltx_ref_tag}](#S4.E9 "In Geometrically Constrained Codebook Vectors ‣ 4.2 Difficulty of Central Measure in Hyperbolic Spaces ‣ 4 Method ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, we can directly implement the classifier in Euclidean space.
:::

<figure id="S4.F3" class="ltx_figure">
<img src="2403.13015v1/classification_pipeline.png" id="S4.F3.g1" class="ltx_graphics ltx_img_landscape" style="aspect-ratio:476/152;" width="476" height="152" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S4.F3.3" class="ltx_text" style="font-size:90%;">Figure 3</span>: </span><span id="S4.F3.4" class="ltx_text" style="font-size:90%;">Classification pipeline with pretrained VQVAE. The encoder and vector quantizer are pre-trained and kept frozen and only the classifier block is trained.</span></figcaption>
</figure>
::::
:::::::
::::::::::::::::::::::::

:::::::::::::::::::::::::::: {#S5 .section .ltx_section}
## [5 ]{.ltx_tag .ltx_tag_section}Experiments {#experiments .ltx_title .ltx_title_section}

::: {#S5.p1 .ltx_para}
To assess the effectiveness of our proposed method, we conducted experiments across diverse tasks, encompassing image reconstruction, generative modeling, image classification, and feature disentanglement. The implementation details and results of each experiment are elaborated upon in the following subsections.
:::

:::: {#S5.SS1 .section .ltx_subsection}
### [5.1 ]{.ltx_tag .ltx_tag_subsection}Implementation Details {#implementation-details .ltx_title .ltx_title_subsection}

::: {#S5.SS1.p1 .ltx_para}
Our method was implemented using the PyTorch library \[[25](#bib.bib25){.ltx_ref}\]. Model training was conducted on 4 A100 GPUs utilizing the Adam optimizer \[[16](#bib.bib16){.ltx_ref}\], with a learning rate set at 3e-4 and a batch size of 128 per GPU, unless otherwise specified. For hyperbolic functions, we employed the geoopt library \[[17](#bib.bib17){.ltx_ref}\] and referenced the official implementation of hyperbolic neural networks++ \[[32](#bib.bib32){.ltx_ref}\].
:::
::::

:::::: {#S5.SS2 .section .ltx_subsection}
### [5.2 ]{.ltx_tag .ltx_tag_subsection}Reconstruction and Generative Modeling {#reconstruction-and-generative-modeling .ltx_title .ltx_title_subsection}

::: {#S5.SS2.p1 .ltx_para}
To assess the generative modeling capabilities of the proposed HyperVQ method, we conducted experiments on the Cifar100 \[[18](#bib.bib18){.ltx_ref}\] and ImageNet \[[30](#bib.bib30){.ltx_ref}\] datasets. We trained VQVAEs with the original formulation, referred to as KmeansVQ, and our proposed hyperbolic formulation, termed as HyperVQ, for varying numbers of codebook vectors $K$. The reconstruction results are presented in [[Tab.]{.ltx_text .ltx_ref_tag} [1]{.ltx_text .ltx_ref_tag}](#S5.T1 "In 5.2 Reconstruction and Generative Modeling ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}. By comparing the reconstruction mean squared error (MSE) of the two methods, we observed that our proposed method performs on par with the original formulation.
:::

<figure id="S5.T1" class="ltx_table">
<table id="S5.T1.5" class="ltx_tabular ltx_centering ltx_guessed_headers ltx_align_middle">
<thead class="ltx_thead">
<tr id="S5.T1.5.1" class="ltx_tr">
<th id="S5.T1.5.1.1" class="ltx_td ltx_th ltx_th_column ltx_th_row ltx_border_r ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt"></th>
<th colspan="3" id="S5.T1.5.1.2" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt">Cifar100 (32<span class="math inline">\(\times\)</span>32) ↓</th>
<th colspan="3" id="S5.T1.5.1.3" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt">ImageNet (128<span class="math inline">\(\times\)</span>128) ↓</th>
</tr>
<tr id="S5.T1.5.2" class="ltx_tr">
<th id="S5.T1.5.2.1" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_th_row ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt"><span class="math inline">\(K\)</span></th>
<th id="S5.T1.5.2.2" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">512</th>
<th id="S5.T1.5.2.3" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">256</th>
<th id="S5.T1.5.2.4" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">128</th>
<th id="S5.T1.5.2.5" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">512</th>
<th id="S5.T1.5.2.6" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">256</th>
<th id="S5.T1.5.2.7" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">128</th>
</tr>
</thead>
<tbody class="ltx_tbody">
<tr id="S5.T1.5.3" class="ltx_tr">
<th id="S5.T1.5.3.1" class="ltx_td ltx_align_center ltx_th ltx_th_row ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">KmeansVQ</th>
<td id="S5.T1.5.3.2" class="ltx_td ltx_align_center ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.264</td>
<td id="S5.T1.5.3.3" class="ltx_td ltx_align_center ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.264</td>
<td id="S5.T1.5.3.4" class="ltx_td ltx_align_center ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.250</td>
<td id="S5.T1.5.3.5" class="ltx_td ltx_align_center ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.175</td>
<td id="S5.T1.5.3.6" class="ltx_td ltx_align_center ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.199</td>
<td id="S5.T1.5.3.7" class="ltx_td ltx_align_center ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.225</td>
</tr>
<tr id="S5.T1.5.4" class="ltx_tr">
<th id="S5.T1.5.4.1" class="ltx_td ltx_align_center ltx_th ltx_th_row ltx_border_bb ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">HyperVQ</th>
<td id="S5.T1.5.4.2" class="ltx_td ltx_align_center ltx_border_bb ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.216</td>
<td id="S5.T1.5.4.3" class="ltx_td ltx_align_center ltx_border_bb ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.241</td>
<td id="S5.T1.5.4.4" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.256</td>
<td id="S5.T1.5.4.5" class="ltx_td ltx_align_center ltx_border_bb ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.175</td>
<td id="S5.T1.5.4.6" class="ltx_td ltx_align_center ltx_border_bb ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.202</td>
<td id="S5.T1.5.4.7" class="ltx_td ltx_align_center ltx_border_bb ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">0.217</td>
</tr>
</tbody>
</table>
<figcaption><span class="ltx_tag ltx_tag_table"><span id="S5.T1.3" class="ltx_text" style="font-size:90%;">Table 1</span>: </span><span id="S5.T1.4" class="ltx_text" style="font-size:90%;">Comparison of reconstruction mean squared error (MSE) for KmeansVQ and HyperVQ on Cifar100 and ImageNet datasets for different codebook sizes, <span class="math inline">\(K\)</span>.</span></figcaption>
</figure>

::: {#S5.SS2.p2 .ltx_para}
Following this, we trained a generative 15-layer GatedPixelCNN \[[24](#bib.bib24){.ltx_ref}\] model using the quantized representations obtained from VQVAE models trained on the ImageNet dataset with $K=512$ codebook vectors for 50 epochs.
:::

<figure id="S5.T2" class="ltx_table">
<table id="S5.T2.5" class="ltx_tabular ltx_centering ltx_guessed_headers ltx_align_middle">
<thead class="ltx_thead">
<tr id="S5.T2.5.1" class="ltx_tr">
<th id="S5.T2.5.1.1" class="ltx_td ltx_th ltx_th_column ltx_border_r ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt"></th>
<th id="S5.T2.5.1.2" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt">FID ↓</th>
<th id="S5.T2.5.1.3" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt">IS ↑</th>
</tr>
</thead>
<tbody class="ltx_tbody">
<tr id="S5.T2.5.2" class="ltx_tr">
<td id="S5.T2.5.2.1" class="ltx_td ltx_align_center ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">KmeansVQ</td>
<td id="S5.T2.5.2.2" class="ltx_td ltx_align_center ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">143.78</td>
<td id="S5.T2.5.2.3" class="ltx_td ltx_align_center ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">5.50 ± 0.07</td>
</tr>
<tr id="S5.T2.5.3" class="ltx_tr">
<td id="S5.T2.5.3.1" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">HyperVQ</td>
<td id="S5.T2.5.3.2" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt"><span id="S5.T2.5.3.2.1" class="ltx_text ltx_font_bold">130.31</span></td>
<td id="S5.T2.5.3.3" class="ltx_td ltx_align_center ltx_border_bb ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt"><span id="S5.T2.5.3.3.1" class="ltx_text ltx_font_bold">5.77 ± 0.05</span></td>
</tr>
</tbody>
</table>
<figcaption><span class="ltx_tag ltx_tag_table"><span id="S5.T2.3" class="ltx_text" style="font-size:90%;">Table 2</span>: </span><span id="S5.T2.4" class="ltx_text" style="font-size:90%;">Generative modeling performance of GatedPixelCNN with VQVAE quantized representations on ImageNet, comparing HyperVQ and the original formulation in terms of Fréchet Inception Distance (FID) and Inception Score (IS)</span></figcaption>
</figure>

::: {#S5.SS2.p3 .ltx_para}
As shown in [[Tab.]{.ltx_text .ltx_ref_tag} [2]{.ltx_text .ltx_ref_tag}](#S5.T2 "In 5.2 Reconstruction and Generative Modeling ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, HyperVQ demonstrates superior generative modeling performance compared to the original formulation, measured by the Fréchet Inception Distance (FID)\[[13](#bib.bib13){.ltx_ref}\] and Inception Score (IS)\[[31](#bib.bib31){.ltx_ref}\]. Additionally, [[Fig.]{.ltx_text .ltx_ref_tag} [4(a)]{.ltx_text .ltx_ref_tag}](#S5.F4.sf1 "In Figure 4 ‣ 5.2 Reconstruction and Generative Modeling ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref} displays some reconstructions achieved with HyperVQ on the ImageNet validation set (128$\times$`<!-- -->`{=html}128), while [[Fig.]{.ltx_text .ltx_ref_tag} [4(b)]{.ltx_text .ltx_ref_tag}](#S5.F4.sf2 "In Figure 4 ‣ 5.2 Reconstruction and Generative Modeling ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref} presents samples generated by the GatedPixelCNN model.
:::

<figure id="S5.F4" class="ltx_figure">
<div class="ltx_flex_figure">
<div class="ltx_flex_cell ltx_flex_size_1">
<figure id="S5.F4.sf1" class="ltx_figure ltx_figure_panel ltx_align_center">
<img src="2403.13015v1/images/hypervq_recon.png" id="S5.F4.sf1.g1" class="ltx_graphics ltx_img_landscape" style="aspect-ratio:476/90;" width="476" height="90" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F4.sf1.3" class="ltx_text" style="font-size:90%;">(a)</span> </span><span id="S5.F4.sf1.4" class="ltx_text" style="font-size:90%;">HyperVQ reconstruction</span></figcaption>
</figure>
</div>
<div class="ltx_flex_break">

</div>
<div class="ltx_flex_cell ltx_flex_size_1">
<figure id="S5.F4.sf2" class="ltx_figure ltx_figure_panel ltx_align_center">
<img src="2403.13015v1/images/hypervq_pixelcnn.png" id="S5.F4.sf2.g1" class="ltx_graphics ltx_img_landscape" style="aspect-ratio:476/120;" width="476" height="120" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F4.sf2.3" class="ltx_text" style="font-size:90%;">(b)</span> </span><span id="S5.F4.sf2.4" class="ltx_text" style="font-size:90%;">Samples from GatedPixelCNN trained on top of HyperVQ encodings</span></figcaption>
</figure>
</div>
</div>
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F4.3" class="ltx_text" style="font-size:90%;">Figure 4</span>: </span><span id="S5.F4.4" class="ltx_text" style="font-size:90%;">Image reconstruction and generative modeling results on ImageNet.</span></figcaption>
</figure>
::::::

::::::::::::: {#S5.SS3 .section .ltx_subsection}
### [5.3 ]{.ltx_tag .ltx_tag_subsection}Image Classification {#image-classification .ltx_title .ltx_title_subsection}

::: {#S5.SS3.p1 .ltx_para}
To substantiate our claim that HyperVQ learns a more disentangled representation, thereby enhancing discriminative performance, we conducted experiments on the Cifar100 dataset. In these experiments, we initially trained VQVAEs with various quantization methods and a varying number of codebook vectors, $K$. Subsequently, we employed the pre-trained VQVAE as a feature extractor and trained a lightweight classifier atop it, as detailed in [[Sec.]{.ltx_text .ltx_ref_tag} [4.3]{.ltx_text .ltx_ref_tag}](#S4.SS3.SSSx2 "Classification ‣ 4.3 Model Architectures ‣ 4 Method ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}. The goal of this experiment is to show the effectiveness of HyperVQ embeddings and not to achieve state-of-the-art accuracy.
:::

::: {#S5.SS3.p2 .ltx_para}
For this experiment, in addition to KmeansVQ and HyperVQ, we also included GumbelVQ for comparison. All models underwent training for 500 epochs, utilizing the same settings as described in [[Sec.]{.ltx_text .ltx_ref_tag} [5.1]{.ltx_text .ltx_ref_tag}](#S5.SS1 "5.1 Implementation Details ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}.
:::

<figure id="S5.T4" class="ltx_table">
<div class="ltx_flex_figure ltx_flex_table">
<div class="ltx_flex_cell ltx_flex_size_2">
<figure id="S5.T4.fig1" class="ltx_figure ltx_figure_panel ltx_minipage ltx_align_center ltx_align_top" style="width:165.6pt;">
<table id="S5.T4.fig1.5" class="ltx_tabular ltx_centering ltx_guessed_headers ltx_align_middle">
<thead class="ltx_thead">
<tr id="S5.T4.fig1.5.1" class="ltx_tr">
<th id="S5.T4.fig1.5.1.1" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_tt"><span class="math inline">\(K\)</span></th>
<th id="S5.T4.fig1.5.1.2" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_tt"><span id="S5.T4.fig1.5.1.2.1" class="ltx_text" style="font-size:80%;">512</span></th>
<th id="S5.T4.fig1.5.1.3" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_tt"><span id="S5.T4.fig1.5.1.3.1" class="ltx_text" style="font-size:80%;">256</span></th>
<th id="S5.T4.fig1.5.1.4" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_tt"><span id="S5.T4.fig1.5.1.4.1" class="ltx_text" style="font-size:80%;">128</span></th>
<th id="S5.T4.fig1.5.1.5" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_tt"><span id="S5.T4.fig1.5.1.5.1" class="ltx_text" style="font-size:80%;">64</span></th>
</tr>
</thead>
<tbody class="ltx_tbody">
<tr id="S5.T4.fig1.5.2" class="ltx_tr">
<td id="S5.T4.fig1.5.2.1" class="ltx_td ltx_align_center ltx_border_r ltx_border_t"><span id="S5.T4.fig1.5.2.1.1" class="ltx_text" style="font-size:80%;">KmeansVQ</span></td>
<td id="S5.T4.fig1.5.2.2" class="ltx_td ltx_align_center ltx_border_r ltx_border_t"><span id="S5.T4.fig1.5.2.2.1" class="ltx_text" style="font-size:80%;">30.04</span></td>
<td id="S5.T4.fig1.5.2.3" class="ltx_td ltx_align_center ltx_border_r ltx_border_t"><span id="S5.T4.fig1.5.2.3.1" class="ltx_text" style="font-size:80%;">29.54</span></td>
<td id="S5.T4.fig1.5.2.4" class="ltx_td ltx_align_center ltx_border_r ltx_border_t"><span id="S5.T4.fig1.5.2.4.1" class="ltx_text" style="font-size:80%;">30.23</span></td>
<td id="S5.T4.fig1.5.2.5" class="ltx_td ltx_align_center ltx_border_t"><span id="S5.T4.fig1.5.2.5.1" class="ltx_text" style="font-size:80%;">29.58</span></td>
</tr>
<tr id="S5.T4.fig1.5.3" class="ltx_tr">
<td id="S5.T4.fig1.5.3.1" class="ltx_td ltx_align_center ltx_border_r"><span id="S5.T4.fig1.5.3.1.1" class="ltx_text" style="font-size:80%;">GumbelVQ</span></td>
<td id="S5.T4.fig1.5.3.2" class="ltx_td ltx_align_center ltx_border_r"><span id="S5.T4.fig1.5.3.2.1" class="ltx_text" style="font-size:80%;">25.99</span></td>
<td id="S5.T4.fig1.5.3.3" class="ltx_td ltx_align_center ltx_border_r"><span id="S5.T4.fig1.5.3.3.1" class="ltx_text" style="font-size:80%;">26.93</span></td>
<td id="S5.T4.fig1.5.3.4" class="ltx_td ltx_align_center ltx_border_r"><span id="S5.T4.fig1.5.3.4.1" class="ltx_text" style="font-size:80%;">26.94</span></td>
<td id="S5.T4.fig1.5.3.5" class="ltx_td ltx_align_center"><span id="S5.T4.fig1.5.3.5.1" class="ltx_text" style="font-size:80%;">27.45</span></td>
</tr>
<tr id="S5.T4.fig1.5.4" class="ltx_tr">
<td id="S5.T4.fig1.5.4.1" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r"><span id="S5.T4.fig1.5.4.1.1" class="ltx_text" style="font-size:80%;">HyperVQ</span></td>
<td id="S5.T4.fig1.5.4.2" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r"><span id="S5.T4.fig1.5.4.2.1" class="ltx_text ltx_font_bold" style="font-size:80%;">31.59</span></td>
<td id="S5.T4.fig1.5.4.3" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r"><span id="S5.T4.fig1.5.4.3.1" class="ltx_text ltx_font_bold" style="font-size:80%;">31.06</span></td>
<td id="S5.T4.fig1.5.4.4" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r"><span id="S5.T4.fig1.5.4.4.1" class="ltx_text ltx_font_bold" style="font-size:80%;">30.63</span></td>
<td id="S5.T4.fig1.5.4.5" class="ltx_td ltx_align_center ltx_border_bb"><span id="S5.T4.fig1.5.4.5.1" class="ltx_text ltx_font_bold" style="font-size:80%;">30.14</span></td>
</tr>
</tbody>
</table>
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.T4.fig1.3" class="ltx_text" style="font-size:113%;">Table 3</span>: </span><span id="S5.T4.fig1.4" class="ltx_text" style="font-size:113%;">Evaluation of discriminative performance using pre-trained encoder and quantizer of a VQVAE as feature extractors on the Cifar100 test set.</span></figcaption>
</figure>
</div>
<div class="ltx_flex_cell ltx_flex_size_2">
<figure id="S5.T4.fig2" class="ltx_figure ltx_figure_panel ltx_minipage ltx_align_center ltx_align_top" style="width:165.6pt;">
<table id="S5.T4.fig2.5" class="ltx_tabular ltx_centering ltx_guessed_headers ltx_align_middle">
<thead class="ltx_thead">
<tr id="S5.T4.fig2.5.1" class="ltx_tr">
<th id="S5.T4.fig2.5.1.1" class="ltx_td ltx_th ltx_th_column ltx_border_r ltx_border_tt"></th>
<th id="S5.T4.fig2.5.1.2" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_tt"><span id="S5.T4.fig2.5.1.2.1" class="ltx_text" style="font-size:80%;">Perplexity (</span><span class="math inline">\(K=512\)</span><span id="S5.T4.fig2.5.1.2.2" class="ltx_text" style="font-size:80%;">)</span></th>
</tr>
</thead>
<tbody class="ltx_tbody">
<tr id="S5.T4.fig2.5.2" class="ltx_tr">
<td id="S5.T4.fig2.5.2.1" class="ltx_td ltx_align_center ltx_border_r ltx_border_t"><span id="S5.T4.fig2.5.2.1.1" class="ltx_text" style="font-size:80%;">KmeansVQ</span></td>
<td id="S5.T4.fig2.5.2.2" class="ltx_td ltx_align_center ltx_border_t"><span id="S5.T4.fig2.5.2.2.1" class="ltx_text" style="font-size:80%;">58.09</span></td>
</tr>
<tr id="S5.T4.fig2.5.3" class="ltx_tr">
<td id="S5.T4.fig2.5.3.1" class="ltx_td ltx_align_center ltx_border_r"><span id="S5.T4.fig2.5.3.1.1" class="ltx_text" style="font-size:80%;">GumbelVQ</span></td>
<td id="S5.T4.fig2.5.3.2" class="ltx_td ltx_align_center"><span id="S5.T4.fig2.5.3.2.1" class="ltx_text" style="font-size:80%;">169.59</span></td>
</tr>
<tr id="S5.T4.fig2.5.4" class="ltx_tr">
<td id="S5.T4.fig2.5.4.1" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r"><span id="S5.T4.fig2.5.4.1.1" class="ltx_text" style="font-size:80%;">HyperVQ</span></td>
<td id="S5.T4.fig2.5.4.2" class="ltx_td ltx_align_center ltx_border_bb"><span id="S5.T4.fig2.5.4.2.1" class="ltx_text ltx_font_bold" style="font-size:80%;">220.22</span></td>
</tr>
</tbody>
</table>
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.T4.fig2.3" class="ltx_text" style="font-size:113%;">Table 4</span>: </span><span id="S5.T4.fig2.4" class="ltx_text" style="font-size:113%;">Evaluation of codebook usage of the different quantization methods, as measured by average perplexity over the Cifar100 test set.</span></figcaption>
</figure>
</div>
</div>
</figure>

::: {#S5.SS3.p3 .ltx_para}
The results presented in [[Tab.]{.ltx_text .ltx_ref_tag} [4]{.ltx_text .ltx_ref_tag}](#S5.T4 "In 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref} indicate that HyperVQ consistently outperforms other methods in terms of classification accuracy, irrespective of the number of codebook vectors.
:::

::: {#S5.SS3.p4 .ltx_para}
To gain insights into the reasons behind this improved performance, we visualize the codebook vectors learned by different methods in [[Fig.]{.ltx_text .ltx_ref_tag} [5]{.ltx_text .ltx_ref_tag}](#S5.F5 "In 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref} and compare the codebook usage for reconstruction based on the perplexity on the test set, as shown in [[Tab.]{.ltx_text .ltx_ref_tag} [4]{.ltx_text .ltx_ref_tag}](#S5.T4 "In 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}. We treat the codebook vector as a latent representation with $1\times 1$ spatial dimensions and decode it using the corresponding pretrained VQVAE decoder for visualization purposes.
:::

<figure id="S5.F5" class="ltx_figure">
<div class="ltx_flex_figure">
<div class="ltx_flex_cell ltx_flex_size_3">
<figure id="S5.F5.sf1" class="ltx_figure ltx_figure_panel ltx_align_center">
<img src="2403.13015v1/images/codebook_analysis/kmeans.png" id="S5.F5.sf1.g1" class="ltx_graphics ltx_img_square" style="aspect-ratio:476/519;" width="476" height="519" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F5.sf1.3" class="ltx_text" style="font-size:90%;">(a)</span> </span><span id="S5.F5.sf1.4" class="ltx_text" style="font-size:90%;">KmeansVQ</span></figcaption>
</figure>
</div>
<div class="ltx_flex_cell ltx_flex_size_3">
<figure id="S5.F5.sf2" class="ltx_figure ltx_figure_panel ltx_align_center">
<img src="2403.13015v1/images/codebook_analysis/gumbel.png" id="S5.F5.sf2.g1" class="ltx_graphics ltx_img_square" style="aspect-ratio:476/519;" width="476" height="519" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F5.sf2.3" class="ltx_text" style="font-size:90%;">(b)</span> </span><span id="S5.F5.sf2.4" class="ltx_text" style="font-size:90%;">GumbelVQ</span></figcaption>
</figure>
</div>
<div class="ltx_flex_cell ltx_flex_size_3">
<figure id="S5.F5.sf3" class="ltx_figure ltx_figure_panel ltx_align_center">
<img src="2403.13015v1/images/codebook_analysis/hypervq.png" id="S5.F5.sf3.g1" class="ltx_graphics ltx_img_square" style="aspect-ratio:476/519;" width="476" height="519" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F5.sf3.3" class="ltx_text" style="font-size:90%;">(c)</span> </span><span id="S5.F5.sf3.4" class="ltx_text" style="font-size:90%;">HyperVQ</span></figcaption>
</figure>
</div>
</div>
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F5.3" class="ltx_text" style="font-size:90%;">Figure 5</span>: </span><span id="S5.F5.4" class="ltx_text" style="font-size:90%;">Visualization of the codebook vectors for VQVAE trained on Cifar100 with different quantization methods for <span class="math inline">\(K=512\)</span>.</span></figcaption>
</figure>

::: {#S5.SS3.p5 .ltx_para}
Insights drawn from the codebook visualization and perplexities yield several interesting observations. Firstly, it is evident that KmeansVQ exhibits low codebook usage, as illustrated in [[Fig.]{.ltx_text .ltx_ref_tag} [5(a)]{.ltx_text .ltx_ref_tag}](#S5.F5.sf1 "In Figure 5 ‣ 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, where a substantial portion of the codebook vectors appears to be invalid and unused. While GumbelVQ demonstrates higher codebook usage compared to KmeansVQ and learns valid codebook vectors, the vectors themselves lack strong discriminative qualities. This limitation stems from their optimization for reconstruction, leading to some redundancy in the codebook visualizations ([[Fig.]{.ltx_text .ltx_ref_tag} [5(b)]{.ltx_text .ltx_ref_tag}](#S5.F5.sf2 "In Figure 5 ‣ 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}), ultimately resulting in lower classification accuracy compared to KmeansVQ.
:::

::: {#S5.SS3.p6 .ltx_para}
Contrastingly, the codebook vectors learned by HyperVQ exhibit both the highest perplexity ([[Tab.]{.ltx_text .ltx_ref_tag} [4]{.ltx_text .ltx_ref_tag}](#S5.T4 "In 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}) and less redundancy ([[Fig.]{.ltx_text .ltx_ref_tag} [5(c)]{.ltx_text .ltx_ref_tag}](#S5.F5.sf3 "In Figure 5 ‣ 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}). This characteristic enhances the discriminative ability of the quantized embeddings, translating into the highest classification accuracy among the methods considered.
:::

:::::: {#S5.SS3.SSSx1 .section .ltx_subsubsection}
#### Disentanglement and Cluster Quality {#disentanglement-and-cluster-quality .ltx_title .ltx_title_subsubsection}

::: {#S5.SS3.SSSx1.p1 .ltx_para}
To assess whether HyperVQ is capable of learning a more disentangled representation, we trained a HyperVQVAE model on the simple MNIST dataset. We maintained the latent dimension as 3, with 16 codebook vectors, for easy visualization without any post-processing. For comparison, we also trained a KmeansVQVAE model with the same configuration. To facilitate visualization, we sampled 1000 embeddings and plotted them against 3 codebook vectors each for HyperVQ and KmeansVQ.
:::

<figure id="S5.F6" class="ltx_figure">
<div class="ltx_flex_figure">
<div class="ltx_flex_cell ltx_flex_size_3">
<figure id="S5.F6.sf1" class="ltx_figure ltx_figure_panel ltx_align_center">
<img src="2403.13015v1/images/embedding_visualizations/hyper_vq_mnist_euc.png" id="S5.F6.sf1.g1" class="ltx_graphics ltx_img_landscape" style="aspect-ratio:476/312;" width="476" height="312" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F6.sf1.6" class="ltx_text" style="font-size:113%;">(a)</span> </span><span id="S5.F6.sf1.7" class="ltx_text" style="font-size:113%;">HyperVQ (<span class="math inline">\(z_{e}\)</span>)</span></figcaption>
</figure>
</div>
<div class="ltx_flex_cell ltx_flex_size_3">
<figure id="S5.F6.sf2" class="ltx_figure ltx_figure_panel ltx_align_center">
<img src="2403.13015v1/images/embedding_visualizations/hyper_vq_mnist.png" id="S5.F6.sf2.g1" class="ltx_graphics ltx_img_landscape" style="aspect-ratio:476/311;" width="476" height="311" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F6.sf2.7" class="ltx_text" style="font-size:113%;">(b)</span> </span><span id="S5.F6.sf2.8" class="ltx_text" style="font-size:113%;">HyperVQ (<span class="math inline">\(z_{h}\)</span>and<span class="math inline">\(\bar{H}_{a_{k},r_{k}}^{c}\)</span>)</span></figcaption>
</figure>
</div>
<div class="ltx_flex_cell ltx_flex_size_3">
<figure id="S5.F6.sf3" class="ltx_figure ltx_figure_panel ltx_align_center">
<img src="2403.13015v1/images/embedding_visualizations/kmeans_vq_mnist.png" id="S5.F6.sf3.g1" class="ltx_graphics ltx_img_landscape" style="aspect-ratio:476/307;" width="476" height="307" alt="Refer to caption" />
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F6.sf3.6" class="ltx_text" style="font-size:113%;">(c)</span> </span><span id="S5.F6.sf3.7" class="ltx_text" style="font-size:113%;">KmeansVQ (<span class="math inline">\(z_{e}\)</span>)</span></figcaption>
</figure>
</div>
</div>
<figcaption><span class="ltx_tag ltx_tag_figure"><span id="S5.F6.8" class="ltx_text" style="font-size:113%;">Figure 6</span>: </span><span id="S5.F6.9" class="ltx_text" style="font-size:113%;">Vizualization and comparison of the embeddings learnt by the KmeansVQVAE and HyperVQVAE models on MNIST dataset. <a href="#S5.F6.sf1" class="ltx_ref" title="In Figure 6 ‣ Disentanglement and Cluster Quality ‣ 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"><span class="ltx_text ltx_ref_tag">Fig.</span> <span class="ltx_text ltx_ref_tag">6(a)</span></a> shows the pre-pojection Euclidean embeddings learnt by the HyperVQ, and <a href="#S5.F6.sf2" class="ltx_ref" title="In Figure 6 ‣ Disentanglement and Cluster Quality ‣ 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"><span class="ltx_text ltx_ref_tag">Fig.</span> <span class="ltx_text ltx_ref_tag">6(b)</span></a> shows the projected embeddings along with the decision hyperplanes. <a href="#S5.F6.sf3" class="ltx_ref" title="In Figure 6 ‣ Disentanglement and Cluster Quality ‣ 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"><span class="ltx_text ltx_ref_tag">Fig.</span> <span class="ltx_text ltx_ref_tag">6(c)</span></a> shows the embeddings learnt by the KmeansVQ model, </span></figcaption>
</figure>

<figure id="S5.T5" class="ltx_table">
<table id="S5.T5.5" class="ltx_tabular ltx_centering ltx_guessed_headers ltx_align_middle">
<thead class="ltx_thead">
<tr id="S5.T5.5.1" class="ltx_tr">
<th id="S5.T5.5.1.1" class="ltx_td ltx_th ltx_th_column ltx_th_row ltx_border_r ltx_border_tt"></th>
<th colspan="2" id="S5.T5.5.1.2" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_tt">Standard Conditions</th>
<th colspan="2" id="S5.T5.5.1.3" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_tt">Noisy Conditions</th>
</tr>
<tr id="S5.T5.5.2" class="ltx_tr">
<th id="S5.T5.5.2.1" class="ltx_td ltx_th ltx_th_column ltx_th_row ltx_border_r"></th>
<th id="S5.T5.5.2.2" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_t">Silhouette Score↑</th>
<th id="S5.T5.5.2.3" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_t">DB Index↓</th>
<th id="S5.T5.5.2.4" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_r ltx_border_t">Silhouette Score↑</th>
<th id="S5.T5.5.2.5" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_t">DB Index↓</th>
</tr>
</thead>
<tbody class="ltx_tbody">
<tr id="S5.T5.5.3" class="ltx_tr">
<th id="S5.T5.5.3.1" class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_r ltx_border_t">KmeansVQ</th>
<td id="S5.T5.5.3.2" class="ltx_td ltx_align_center ltx_border_r ltx_border_t">0.487</td>
<td id="S5.T5.5.3.3" class="ltx_td ltx_align_center ltx_border_r ltx_border_t">0.732</td>
<td id="S5.T5.5.3.4" class="ltx_td ltx_align_center ltx_border_r ltx_border_t">0.310</td>
<td id="S5.T5.5.3.5" class="ltx_td ltx_align_center ltx_border_t">0.915</td>
</tr>
<tr id="S5.T5.5.4" class="ltx_tr">
<th id="S5.T5.5.4.1" class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_bb ltx_border_r">HyperVQ</th>
<td id="S5.T5.5.4.2" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r"><span id="S5.T5.5.4.2.1" class="ltx_text ltx_font_bold">0.565</span></td>
<td id="S5.T5.5.4.3" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r"><span id="S5.T5.5.4.3.1" class="ltx_text ltx_font_bold">0.553</span></td>
<td id="S5.T5.5.4.4" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r"><span id="S5.T5.5.4.4.1" class="ltx_text ltx_font_bold">0.564</span></td>
<td id="S5.T5.5.4.5" class="ltx_td ltx_align_center ltx_border_bb"><span id="S5.T5.5.4.5.1" class="ltx_text ltx_font_bold">0.560</span></td>
</tr>
</tbody>
</table>
<figcaption><span class="ltx_tag ltx_tag_table"><span id="S5.T5.3" class="ltx_text" style="font-size:90%;">Table 5</span>: </span><span id="S5.T5.4" class="ltx_text" style="font-size:90%;">Cluster quality and robustness assessment under standard and noisy conditions, comparing Silhouette score and Davies-Bouldin Index for KmeansVQ and HyperVQ.</span></figcaption>
</figure>

::: {#S5.SS3.SSSx1.p2 .ltx_para}
As depicted in [[Fig.]{.ltx_text .ltx_ref_tag} [6]{.ltx_text .ltx_ref_tag}](#S5.F6 "In Disentanglement and Cluster Quality ‣ 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, the clusters of the HyperVQVAE are more compact and disentangled than those of the VQVAE. This phenomenon arises because the hyperbolic MLR formulation encourages embeddings to be highly localized within the regions enclosed by the decision hyperplanes, thus inducing implicit disentanglement of the latent space.
:::

::: {#S5.SS3.SSSx1.p3 .ltx_para}
Apart from the visualization, we also performed cluster quality assessment by computing the Silhoutte score \[[28](#bib.bib28){.ltx_ref}\] and Davies-Bouldin Index \[[6](#bib.bib6){.ltx_ref}\]. To test the robustness, we applied random noise in the form of random rotations, flip, and gaussian noise and computed the above scores. From [[Tab.]{.ltx_text .ltx_ref_tag} [5]{.ltx_text .ltx_ref_tag}](#S5.T5 "In Disentanglement and Cluster Quality ‣ 5.3 Image Classification ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, we can see that HyperVQ is more robust towards noisy inputs and maintains its cluster compactness even under noisy conditions and in general performs better than KmeansVQ.
:::
::::::
:::::::::::::

::::: {#S5.SS4 .section .ltx_subsection}
### [5.4 ]{.ltx_tag .ltx_tag_subsection}Quality Independent Representation Learning {#quality-independent-representation-learning .ltx_title .ltx_title_subsection}

::: {#S5.SS4.p1 .ltx_para}
We also applied HyperVQ to the VQ-SA model \[[36](#bib.bib36){.ltx_ref}\]. This model introduces a VQ layer and a self-attention layer, combining quantized and unquantized features before the final classifier of a pretrained backbone network. This augmentation aims to enhance robustness to corruptions by learning quality-independent features. The VQ-SA model undergoes training on the ImageNet dataset, incorporating corruptions from the ImageNet-C dataset \[[12](#bib.bib12){.ltx_ref}\] for data augmentation. In the original work, they employed $K=10000$ and trained for 300 epochs. In our case, to conserve computational resources, we used $K=1024$ and trained for 50 epochs. We also trained the original VQ-SA model under the same settings for fair comparison.
:::

<figure id="S5.T6" class="ltx_table">
<table id="S5.T6.5" class="ltx_tabular ltx_centering ltx_guessed_headers ltx_align_middle">
<tbody class="ltx_tbody">
<tr id="S5.T6.5.1" class="ltx_tr">
<th id="S5.T6.5.1.1" class="ltx_td ltx_th ltx_th_row ltx_border_r ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt"></th>
<td id="S5.T6.5.1.2" class="ltx_td ltx_align_center ltx_border_r ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt">Clean ↑</td>
<td id="S5.T6.5.1.3" class="ltx_td ltx_align_center ltx_border_r ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt">Known ↑</td>
<td id="S5.T6.5.1.4" class="ltx_td ltx_align_center ltx_border_r ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt">Unknown ↑</td>
<td id="S5.T6.5.1.5" class="ltx_td ltx_align_center ltx_border_tt" style="padding-left: 10.0pt; padding-right: 10.0pt">mCE ↓</td>
</tr>
<tr id="S5.T6.5.2" class="ltx_tr">
<th id="S5.T6.5.2.1" class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">ResNet50</th>
<td id="S5.T6.5.2.2" class="ltx_td ltx_align_center ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt"><span id="S5.T6.5.2.2.1" class="ltx_text ltx_font_bold">75.704</span></td>
<td id="S5.T6.5.2.3" class="ltx_td ltx_align_center ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">37.39</td>
<td id="S5.T6.5.2.4" class="ltx_td ltx_align_center ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">48.94</td>
<td id="S5.T6.5.2.5" class="ltx_td ltx_align_center ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">76.43</td>
</tr>
<tr id="S5.T6.5.3" class="ltx_tr">
<th id="S5.T6.5.3.1" class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">VQ-SA</th>
<td id="S5.T6.5.3.2" class="ltx_td ltx_align_center ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">70.178</td>
<td id="S5.T6.5.3.3" class="ltx_td ltx_align_center ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">58.64</td>
<td id="S5.T6.5.3.4" class="ltx_td ltx_align_center ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">53.55</td>
<td id="S5.T6.5.3.5" class="ltx_td ltx_align_center ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">52.65</td>
</tr>
<tr id="S5.T6.5.4" class="ltx_tr">
<th id="S5.T6.5.4.1" class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_bb ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">HyperVQ-SA</th>
<td id="S5.T6.5.4.2" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt">74.344</td>
<td id="S5.T6.5.4.3" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt"><span id="S5.T6.5.4.3.1" class="ltx_text ltx_font_bold">62.30</span></td>
<td id="S5.T6.5.4.4" class="ltx_td ltx_align_center ltx_border_bb ltx_border_r ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt"><span id="S5.T6.5.4.4.1" class="ltx_text ltx_font_bold">56.09</span></td>
<td id="S5.T6.5.4.5" class="ltx_td ltx_align_center ltx_border_bb ltx_border_t" style="padding-left: 10.0pt; padding-right: 10.0pt"><span id="S5.T6.5.4.5.1" class="ltx_text ltx_font_bold">47.61</span></td>
</tr>
</tbody>
</table>
<figcaption><span class="ltx_tag ltx_tag_table"><span id="S5.T6.3" class="ltx_text" style="font-size:90%;">Table 6</span>: </span><span id="S5.T6.4" class="ltx_text" style="font-size:90%;">Classification accuracy on ImageNet and ImageNet-C for the VQ-SA method with different quantization methods.</span></figcaption>
</figure>

::: {#S5.SS4.p2 .ltx_para}
Classification accuracy is reported on the clean validation set of ImageNet, along with accuracy on known and unknown corruptions in the ImageNet-C dataset. Additionally, we report the mean corruption error (mCE) \[[12](#bib.bib12){.ltx_ref}\]. From the [[Tab.]{.ltx_text .ltx_ref_tag} [6]{.ltx_text .ltx_ref_tag}](#S5.T6 "In 5.4 Quality Independent Representation Learning ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, we can see that the hyperVQ-SA method significantly outperforms the original VQ-SA
:::
:::::

:::::: {#S5.SS5 .section .ltx_subsection}
### [5.5 ]{.ltx_tag .ltx_tag_subsection}Ablation Study {#ablation-study .ltx_title .ltx_title_subsection}

::: {#S5.SS5.p1 .ltx_para}
We conducted an ablation study to understand the individual and combined impacts of the hyperbolic Multinomial Logistic Regression (MLR) formulation and the use of the representative point on the decision hyperplane as the codebook vector in our proposed method.
:::

<figure id="S5.T7" class="ltx_table ltx_align_floatright" style="width:50%;">
<table id="S5.T7.5" class="ltx_tabular ltx_centering ltx_guessed_headers ltx_align_middle">
<thead class="ltx_thead">
<tr id="S5.T7.5.1" class="ltx_tr">
<th id="S5.T7.5.1.1" class="ltx_td ltx_th ltx_th_row ltx_border_tt"></th>
<th id="S5.T7.5.1.2" class="ltx_td ltx_align_center ltx_th ltx_th_column ltx_border_tt">Accuracy (%)</th>
</tr>
</thead>
<tbody class="ltx_tbody">
<tr id="S5.T7.5.2" class="ltx_tr">
<th id="S5.T7.5.2.1" class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_t">KmeansVQ</th>
<td id="S5.T7.5.2.2" class="ltx_td ltx_align_center ltx_border_t">30.04</td>
</tr>
<tr id="S5.T7.5.3" class="ltx_tr">
<th id="S5.T7.5.3.1" class="ltx_td ltx_align_left ltx_th ltx_th_row">HyperKmeansVQ</th>
<td id="S5.T7.5.3.2" class="ltx_td ltx_align_center">22.42</td>
</tr>
<tr id="S5.T7.5.4" class="ltx_tr">
<th id="S5.T7.5.4.1" class="ltx_td ltx_align_left ltx_th ltx_th_row">GumbelVQ</th>
<td id="S5.T7.5.4.2" class="ltx_td ltx_align_center">25.99</td>
</tr>
<tr id="S5.T7.5.5" class="ltx_tr">
<th id="S5.T7.5.5.1" class="ltx_td ltx_align_left ltx_th ltx_th_row">HyperEmbMatVQ</th>
<td id="S5.T7.5.5.2" class="ltx_td ltx_align_center">28.28</td>
</tr>
<tr id="S5.T7.5.6" class="ltx_tr">
<th id="S5.T7.5.6.1" class="ltx_td ltx_align_left ltx_th ltx_th_row ltx_border_bb">HyperVQ</th>
<td id="S5.T7.5.6.2" class="ltx_td ltx_align_center ltx_border_bb"><span id="S5.T7.5.6.2.1" class="ltx_text ltx_font_bold">31.59</span></td>
</tr>
</tbody>
</table>
<figcaption><span class="ltx_tag ltx_tag_table"><span id="S5.T7.3" class="ltx_text" style="font-size:90%;">Table 7</span>: </span><span id="S5.T7.4" class="ltx_text" style="font-size:90%;">Comparison of Classification Accuracy on CIFAR-100 for various vector quantization methods with a codebook size of 512.</span></figcaption>
</figure>

::: {#S5.SS5.p2 .ltx_para}
Our evaluation compared the performance of our HyperVQ method against traditional vector quantization approaches such as KmeansVQ and GumbelVQ, as well as two variants designed for this study: HyperKmeansVQ, which uses codebook vectors in hyperbolic space learned with the KmeansVQ mechanism and distances induced by the Poincaré ball model; and HyperEmbMatVQ, which applies the hyperbolic MLR formulation but uses the embedding matrix as the codebook vectors, similar to GumbelVQ but with logits derived from the hyperbolic MLR.
:::

::: {#S5.SS5.p3 .ltx_para}
The findings from our study, as depicted in Table [[7]{.ltx_text .ltx_ref_tag}](#S5.T7 "Table 7 ‣ 5.5 Ablation Study ‣ 5 Experiments ‣ HyperVQ: MLR-based Vector Quantization in Hyperbolic Space"){.ltx_ref}, highlight the benefits of incorporating the hyperbolic MLR formulation with the embedding matrix, which notably improves classification accuracy over the GumbelVQ model. Additionally, leveraging the representative point on the decision hyperplane as the codebook vector further enhances classification performance, establishing our HyperVQ method as the superior approach among those tested.
:::
::::::
::::::::::::::::::::::::::::

::::: {#S6 .section .ltx_section}
## [6 ]{.ltx_tag .ltx_tag_section}Limitations and Conclusion {#limitations-and-conclusion .ltx_title .ltx_title_section}

::: {#S6.p1 .ltx_para}
We proposed an alternative formulation for vector quantization utilizing hyperbolic space, demonstrating its effectiveness in enhancing the discriminative power of quantized embeddings while preserving the generative capabilities of the VQVAE. The hyperbolic MLR formulation was shown to encourage a more compact representation in the pre-quantized Euclidean latent space. Through various experiments, we illustrated that HyperVQ can serve as a drop-in replacement for multiple methods across domains, improving their performance.
:::

::: {#S6.p2 .ltx_para}
However, it is important to note that the projections to and from the hyperbolic space exhibit sensitivity to numerical instability, particularly near the boundary of the Poincaré ball. This sensitivity raises concerns, especially when employing low-precision methods, such as 16-bit floating-point numbers, during model training, as it may lead to instability. Consequently, this limitation could restrict the application of HyperVQ in very large models, which are typically trained using low or mixed precision. Further analysis of the stability of HyperVQ under low-precision training is left for future work.
:::
:::::

:::: {#S7 .section .ltx_section}
## [7 ]{.ltx_tag .ltx_tag_section}Acknowledgements {#acknowledgements .ltx_title .ltx_title_section}

::: {#S7.p1 .ltx_para}
This work was partially supported by JST Moonshot R&D Grant Number JPMJPS2011, CREST Grant Number JPMJCR2015 and Basic Research Grant (Super AI) of Institute for AI and Beyond of the University of Tokyo.
:::
::::

::: {#bib .section .ltx_bibliography}
## References {#references .ltx_title .ltx_title_bibliography}

- [[\[1\]]{.ltx_tag .ltx_tag_bibitem} [ Atigh, M.G., Schoep, J., Acar, E., Van Noord, N., Mettes, P.: Hyperbolic image segmentation. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 4453--4462 (2022) ]{.ltx_bibblock}]{#bib.bib1}
- [[\[2\]]{.ltx_tag .ltx_tag_bibitem} [ Baevski, A., Schneider, S., Auli, M.: vq-wav2vec: Self-supervised learning of discrete speech representations. In: International Conference on Learning Representations (2020), [https://openreview.net/forum?id=rylwJxrYDS](https://openreview.net/forum?id=rylwJxrYDS){.ltx_ref .ltx_url .ltx_font_typewriter} ]{.ltx_bibblock}]{#bib.bib2}
- [[\[3\]]{.ltx_tag .ltx_tag_bibitem} [ Baevski, A., Zhou, Y., Mohamed, A., Auli, M.: wav2vec 2.0: A framework for self-supervised learning of speech representations. Advances in neural information processing systems [33]{#bib.bib3.2 .ltx_text .ltx_font_bold}, 12449--12460 (2020) ]{.ltx_bibblock}]{#bib.bib3}
- [[\[4\]]{.ltx_tag .ltx_tag_bibitem} [ Bengio, Y., Léonard, N., Courville, A.C.: Estimating or propagating gradients through stochastic neurons for conditional computation. CoRR [abs/1308.3432]{#bib.bib4.2 .ltx_text .ltx_font_bold} (2013) ]{.ltx_bibblock}]{#bib.bib4}
- [[\[5\]]{.ltx_tag .ltx_tag_bibitem} [ Crowson, K., Biderman, S., Kornis, D., Stander, D., Hallahan, E., Castricato, L., Raff, E.: Vqgan-clip: Open domain image generation and editing with natural language guidance. In: European Conference on Computer Vision. pp. 88--105. Springer (2022) ]{.ltx_bibblock}]{#bib.bib5}
- [[\[6\]]{.ltx_tag .ltx_tag_bibitem} [ Davies, D.L., Bouldin, D.W.: A cluster separation measure. IEEE Transactions on Pattern Analysis and Machine Intelligence [PAMI-1]{#bib.bib6.2 .ltx_text .ltx_font_bold}(2), 224--227 (1979). https://doi.org/10.1109/TPAMI.1979.4766909 ]{.ltx_bibblock}]{#bib.bib6}
- [[\[7\]]{.ltx_tag .ltx_tag_bibitem} [ Desai, K., Nickel, M., Rajpurohit, T., Johnson, J., Vedantam, S.R.: Hyperbolic image-text representations. In: International Conference on Machine Learning. pp. 7694--7731. PMLR (2023) ]{.ltx_bibblock}]{#bib.bib7}
- [[\[8\]]{.ltx_tag .ltx_tag_bibitem} [ Esser, P., Rombach, R., Ommer, B.: Taming transformers for high-resolution image synthesis. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 12873--12883 (2021) ]{.ltx_bibblock}]{#bib.bib8}
- [[\[9\]]{.ltx_tag .ltx_tag_bibitem} [ Ganea, O., Bécigneul, G., Hofmann, T.: Hyperbolic neural networks. Advances in neural information processing systems [31]{#bib.bib9.2 .ltx_text .ltx_font_bold} (2018) ]{.ltx_bibblock}]{#bib.bib9}
- [[\[10\]]{.ltx_tag .ltx_tag_bibitem} [ Gray, R.: Vector quantization. IEEE ASSP Magazine [1]{#bib.bib10.2 .ltx_text .ltx_font_bold}(2), 4--29 (1984). https://doi.org/10.1109/MASSP.1984.1162229 ]{.ltx_bibblock}]{#bib.bib10}
- [[\[11\]]{.ltx_tag .ltx_tag_bibitem} [ Gu, S., Chen, D., Bao, J., Wen, F., Zhang, B., Chen, D., Yuan, L., Guo, B.: Vector quantized diffusion model for text-to-image synthesis. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 10696--10706 (2022) ]{.ltx_bibblock}]{#bib.bib11}
- [[\[12\]]{.ltx_tag .ltx_tag_bibitem} [ Hendrycks, D., Dietterich, T.: Benchmarking neural network robustness to common corruptions and perturbations. Proceedings of the International Conference on Learning Representations (2019) ]{.ltx_bibblock}]{#bib.bib12}
- [[\[13\]]{.ltx_tag .ltx_tag_bibitem} [ Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., Hochreiter, S.: Gans trained by a two time-scale update rule converge to a local nash equilibrium. Advances in neural information processing systems [30]{#bib.bib13.2 .ltx_text .ltx_font_bold} (2017) ]{.ltx_bibblock}]{#bib.bib13}
- [[\[14\]]{.ltx_tag .ltx_tag_bibitem} [ Jang, E., Gu, S., Poole, B.: Categorical reparameterization with gumbel-softmax. In: International Conference on Learning Representations (2017), [https://openreview.net/forum?id=rkE3y85ee](https://openreview.net/forum?id=rkE3y85ee){.ltx_ref .ltx_url .ltx_font_typewriter} ]{.ltx_bibblock}]{#bib.bib14}
- [[\[15\]]{.ltx_tag .ltx_tag_bibitem} [ Khrulkov, V., Mirvakhabova, L., Ustinova, E., Oseledets, I., Lempitsky, V.: Hyperbolic image embeddings. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 6418--6428 (2020) ]{.ltx_bibblock}]{#bib.bib15}
- [[\[16\]]{.ltx_tag .ltx_tag_bibitem} [ Kingma, D.P., Ba, J.: Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980 (2014) ]{.ltx_bibblock}]{#bib.bib16}
- [[\[17\]]{.ltx_tag .ltx_tag_bibitem} [ Kochurov, M., Karimov, R., Kozlukov, S.: Geoopt: Riemannian optimization in pytorch (2020) ]{.ltx_bibblock}]{#bib.bib17}
- [[\[18\]]{.ltx_tag .ltx_tag_bibitem} [ Krizhevsky, A.: Learning multiple layers of features from tiny images. Master's thesis, Department of Computer Science, University of Toronto (2009) ]{.ltx_bibblock}]{#bib.bib18}
- [[\[19\]]{.ltx_tag .ltx_tag_bibitem} [ Łańcucki, A., Chorowski, J., Sanchez, G., Marxer, R., Chen, N., Dolfing, H.J., Khurana, S., Alumäe, T., Laurent, A.: Robust training of vector quantized bottleneck models. In: 2020 International Joint Conference on Neural Networks (IJCNN). pp. 1--7. IEEE (2020) ]{.ltx_bibblock}]{#bib.bib19}
- [[\[20\]]{.ltx_tag .ltx_tag_bibitem} [ Lou, A., Katsman, I., Jiang, Q., Belongie, S., Lim, S.N., De Sa, C.: Differentiating through the fréchet mean. In: International Conference on Machine Learning. pp. 6393--6403. PMLR (2020) ]{.ltx_bibblock}]{#bib.bib20}
- [[\[21\]]{.ltx_tag .ltx_tag_bibitem} [ Lu, R., Wu, Y., Tian, L., Wang, D., Chen, B., Liu, X., Hu, R.: Hierarchical vector quantized transformer for multi-class unsupervised anomaly detection. In: Thirty-seventh Conference on Neural Information Processing Systems (2023), [https://openreview.net/forum?id=clJTNssgn6](https://openreview.net/forum?id=clJTNssgn6){.ltx_ref .ltx_url .ltx_font_typewriter} ]{.ltx_bibblock}]{#bib.bib21}
- [[\[22\]]{.ltx_tag .ltx_tag_bibitem} [ Mathieu, E., Le Lan, C., Maddison, C.J., Tomioka, R., Teh, Y.W.: Continuous hierarchical representations with poincaré variational auto-encoders. Advances in neural information processing systems [32]{#bib.bib22.2 .ltx_text .ltx_font_bold} (2019) ]{.ltx_bibblock}]{#bib.bib22}
- [[\[23\]]{.ltx_tag .ltx_tag_bibitem} [ Nickel, M., Kiela, D.: Poincaré embeddings for learning hierarchical representations. Advances in neural information processing systems [30]{#bib.bib23.2 .ltx_text .ltx_font_bold} (2017) ]{.ltx_bibblock}]{#bib.bib23}
- [[\[24\]]{.ltx_tag .ltx_tag_bibitem} [ Van den Oord, A., Kalchbrenner, N., Espeholt, L., Vinyals, O., Graves, A., et al.: Conditional image generation with pixelcnn decoders. Advances in neural information processing systems [29]{#bib.bib24.2 .ltx_text .ltx_font_bold} (2016) ]{.ltx_bibblock}]{#bib.bib24}
- [[\[25\]]{.ltx_tag .ltx_tag_bibitem} [ Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Kopf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., Chintala, S.: Pytorch: An imperative style, high-performance deep learning library. In: Advances in Neural Information Processing Systems 32, pp. 8024--8035. Curran Associates, Inc. (2019), [http://papers.neurips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library.pdf](http://papers.neurips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library.pdf){.ltx_ref .ltx_url .ltx_font_typewriter} ]{.ltx_bibblock}]{#bib.bib25}
- [[\[26\]]{.ltx_tag .ltx_tag_bibitem} [ Peng, W., Varanka, T., Mostafa, A., Shi, H., Zhao, G.: Hyperbolic deep neural networks: A survey. IEEE Transactions on pattern analysis and machine intelligence [44]{#bib.bib26.2 .ltx_text .ltx_font_bold}(12), 10023--10044 (2021) ]{.ltx_bibblock}]{#bib.bib26}
- [[\[27\]]{.ltx_tag .ltx_tag_bibitem} [ Petermann, D., Wichern, G., Subramanian, A., Le Roux, J.: Hyperbolic audio source separation. In: ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP). pp. 1--5. IEEE (2023) ]{.ltx_bibblock}]{#bib.bib27}
- [[\[28\]]{.ltx_tag .ltx_tag_bibitem} [ Rousseeuw, P.J.: Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics [20]{#bib.bib28.2 .ltx_text .ltx_font_bold}, 53--65 (1987). https://doi.org/https://doi.org/10.1016/0377-0427(87)90125-7, [https://www.sciencedirect.com/science/article/pii/0377042787901257](https://www.sciencedirect.com/science/article/pii/0377042787901257){.ltx_ref .ltx_url .ltx_font_typewriter} ]{.ltx_bibblock}]{#bib.bib28}
- [[\[29\]]{.ltx_tag .ltx_tag_bibitem} [ Roy, A., Vaswani, A., Neelakantan, A., Parmar, N.: Theory and experiments on vector quantized autoencoders. CoRR [abs/1805.11063]{#bib.bib29.2 .ltx_text .ltx_font_bold} (2018) ]{.ltx_bibblock}]{#bib.bib29}
- [[\[30\]]{.ltx_tag .ltx_tag_bibitem} [ Russakovsky, O., Deng, J., Su, H., Krause, J., Satheesh, S., Ma, S., Huang, Z., Karpathy, A., Khosla, A., Bernstein, M., Berg, A.C., Fei-Fei, L.: Imagenet large scale visual recognition challenge. International Journal of Computer Vision (IJCV) [115]{#bib.bib30.2 .ltx_text .ltx_font_bold}(3), 211--252 (2015) ]{.ltx_bibblock}]{#bib.bib30}
- [[\[31\]]{.ltx_tag .ltx_tag_bibitem} [ Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., Chen, X.: Improved techniques for training gans. Advances in neural information processing systems [29]{#bib.bib31.2 .ltx_text .ltx_font_bold} (2016) ]{.ltx_bibblock}]{#bib.bib31}
- [[\[32\]]{.ltx_tag .ltx_tag_bibitem} [ Shimizu, R., Mukuta, Y., Harada, T.: Hyperbolic neural networks++. In: International Conference on Learning Representations (2021), [https://openreview.net/forum?id=Ec85b0tUwbA](https://openreview.net/forum?id=Ec85b0tUwbA){.ltx_ref .ltx_url .ltx_font_typewriter} ]{.ltx_bibblock}]{#bib.bib32}
- [[\[33\]]{.ltx_tag .ltx_tag_bibitem} [ Skopek, O., Ganea, O.E., Bécigneul, G.: Mixed-curvature variational autoencoders. In: 8th International Conference on Learning Representations (ICLR 2020)(virtual). International Conference on Learning Representations (2020) ]{.ltx_bibblock}]{#bib.bib33}
- [[\[34\]]{.ltx_tag .ltx_tag_bibitem} [ Takida, Y., Shibuya, T., Liao, W., Lai, C.H., Ohmura, J., Uesaka, T., Murata, N., Takahashi, S., Kumakura, T., Mitsufuji, Y.: Sq-vae: Variational bayes on discrete representation with self-annealed stochastic quantization. arXiv preprint arXiv:2205.07547 (2022) ]{.ltx_bibblock}]{#bib.bib34}
- [[\[35\]]{.ltx_tag .ltx_tag_bibitem} [ Van Den Oord, A., Vinyals, O., et al.: Neural discrete representation learning. Advances in neural information processing systems [30]{#bib.bib35.2 .ltx_text .ltx_font_bold} (2017) ]{.ltx_bibblock}]{#bib.bib35}
- [[\[36\]]{.ltx_tag .ltx_tag_bibitem} [ Yang, Z., Dong, W., Li, X., Huang, M., Sun, Y., Shi, G.: Vector quantization with self-attention for quality-independent representation learning. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 24438--24448 (2023) ]{.ltx_bibblock}]{#bib.bib36}
- [[\[37\]]{.ltx_tag .ltx_tag_bibitem} [ Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., Tagliasacchi, M.: Soundstream: An end-to-end neural audio codec. IEEE/ACM Transactions on Audio, Speech, and Language Processing [30]{#bib.bib37.2 .ltx_text .ltx_font_bold}, 495--507 (2021) ]{.ltx_bibblock}]{#bib.bib37}
:::
