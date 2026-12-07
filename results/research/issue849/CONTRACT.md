# Issue #849 CONTRACT — K_geo v24 (1/5) five-motif diagnosis, no training

- issue: #849
- title: 【图结构监督迭代】K_geo 机制诊断与改进（v24，1/5）：五模体 v23 全链收口诊断与突破 L1 瓶颈的统一核探索（禁训）
- body sha256: e2a328e63592f6ef4e8d6d892246ca6e1cf440dadd70e42da0e72a95f908a542
- locked repo SHA: f3ceb7958dc0a760143e737506804a4ed7ea7c16
- INFRA_MODE: **FROZEN**（正文只允许在 results/research/issue849/ 与（如成立）新建候选树
  stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v24_rq/；禁止改 tools/、stage3_T5Train/、assets/）
- training: **NONE** — Stage2/SID export/Stage3/Stage4 全部禁跑

## Acceptance checklist (verbatim → testable)

C1. DIAGNOSIS.md/DIAGNOSIS.json 汇总五模体 v23 全链结果表，定量检验新方向假说
    （五模体离线兼容性/Procrustes/谱/L1 类簇可分性指标）。
    judge: files exist, JSON schema valid, every hypothesis has H0–Hk verdict + numbers.
C2. 如产出 K_geo v24 候选：基线 Git SHA、逐文件 SHA-256、model/*.py 零 diff；
    全部 pytest（零曲率 K≡1、c→0 连续、混合/全正兼容、去自环、同度拓扑、未排序 CSR、
    gradcheck、零权重、无模体分支/无查表/无 K_-*K_+）；
    真实 world_size=4 DDP smoke（gloo 4 ranks）与红证捕获。
C3. 证据写入 results/research/issue849/；完成后关闭 issue 等待白盒审查。

## Hypothesis space (from §1)

- H1 SECOND_ORDER diffusion weight / symmetric-vs-row normalization in the diffusion coordinates.
- H2 spectral truncation / whitening of the diffusion-coordinate basis.
- H3 graphcoord target-alignment loss / curvdiff curvature regularization influence on l1_hard_er.
- H4 L1 cluster separability as a function of the above, measured offline on the frozen targets.
