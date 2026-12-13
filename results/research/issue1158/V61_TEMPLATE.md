# v61 hypothesis template (Issue #1158)

- 假设名称与一句话机制（纯 Stage-2，非调参，与图曲率/几何结构相关）：
- 零流恒等与单卡/多卡兼容边界（改动文件仅限 `stage2_RQ-VAE` / `model/*.py`）：
- G1 双列冻结设计（col1=0/9,922, col2=0/9,922, col3 允许变化）：
- G2 L1/L2/L3 分布 Jaccard 预期：
- G3 是否涉及归因及 per-query dump 预授权状态：
- G4 对 "L3|L2 升 vs L1 降" 结构性权衡的机理解释：

## Required attachments before launch

- SID freeze check output (`g1_check.py`) against Phase-1 `221404d6...`;
- L1/L2/L3 Jaccard table;
- per-query dump authorization or `COUNT_ONLY` underpowered declaration;
- G4 equation/assignment-level explanation with a falsifiable prediction.
