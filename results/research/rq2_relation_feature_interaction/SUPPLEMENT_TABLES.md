# Issue #1205 补充表与完整统计说明

所有统计的机器可读版本见 `results.json`；本文件完整列出所有特征分组的阈值、Recall、相对完整共购图差值、discordant hit、交互组均值、固定目标覆盖率与案例。所有表均未按显著性筛选。

## 表 S0：八特征定义、训练阈值、缺失率与分组样本量

| 特征 | 固定规则/阈值（训练集） | 训练缺失 | 测试缺失 | 测试零值数 | 测试分组样本量 |
| --- | --- | --- | --- | --- | --- |
| semantic_cosine | continuous transform=identity, zero_isolated=True, train_zero=0, thresholds=[0.62396, 0.704978, 0.786179] | 0 (0.00%) | 0 (0.00%) | 0 | Q1:n=6187, Q2:n=6147, Q3:n=6189, Q4:n=6249 |
| category_distance | continuous transform=identity, zero_isolated=True, train_zero=9226, thresholds=[0.428571, 0.714286, 0.777778] | 11,126 (8.44%) | 1,978 (7.98%) | 1738 | zero:n=1738, Q1:n=5617, Q2:n=5963, Q3:n=6856, Q4:n=2620, missing:n=1978 |
| brand_same | categorical categories=[0.0, 1.0] | 6,768 (5.13%) | 1,108 (4.47%) | 21144 | 0:n=21144, 1:n=2520, missing:n=1108 |
| price_log_ratio | continuous transform=identity, zero_isolated=True, train_zero=2990, thresholds=[0.412722, 0.941752, 1.806383] | 39,216 (29.75%) | 6,660 (26.89%) | 638 | zero:n=638, Q1:n=4207, Q2:n=4451, Q3:n=4418, Q4:n=4398, missing:n=6660 |
| copurchase_lift | continuous transform=log1p, zero_isolated=True, train_zero=0, thresholds=[2.25571, 3.453939, 4.82558] | 0 (0.00%) | 0 (0.00%) | 17403 | zero:n=17403, Q1:n=3598, Q2:n=2057, Q3:n=955, Q4:n=759 |
| neighbor_jaccard | continuous transform=identity, zero_isolated=True, train_zero=0, thresholds=[0.040105, 0.072835, 0.126087] | 0 (0.00%) | 0 (0.00%) | 1442 | zero:n=1442, Q1:n=10704, Q2:n=4815, Q3:n=3840, Q4:n=3971 |
| next_dist_similarity | continuous transform=identity, zero_isolated=True, train_zero=41781, thresholds=[0.0, 0.019245, 0.044721] | 38 (0.03%) | 176 (0.71%) | 8985 | zero:n=8985, Q1:n=4627, Q2:n=3660, Q3:n=3760, Q4:n=3564, missing:n=176 |
| transition_directionality | continuous transform=identity, zero_isolated=True, train_zero=64, thresholds=[0.016941, 0.047619, 0.125] | 0 (0.00%) | 0 (0.00%) | 20918 | zero:n=20918, Q1:n=1492, Q2:n=812, Q3:n=669, Q4:n=881 |

低支持规则：n < 30 或目标商品数 < 10；本分析组数=40，没有组触发低支持规则。

阈值来源：`train.parquet` 全部 131,837 个 `(history[-1], target)` 训练对的非缺失特征；精确零值独立为 `zero` 组（对所有连续特征统一）；非零值训练四分位 `np.quantile(..., [0.25,0.5,0.75], method='linear')` 去重后按 `<=` 分箱；测试集从未用于阈值计算。`feature_audit` 另记录 train/test 的 min/q25/median/q75/max/mean/zeros。

## 表 S1：所有特征与分组的七模型 Recall@10 与单模体相对完整共购图差值（百分点）

| 特征 | 组 | n | 目标数 | TIGER | 完整共购图 | P4 | K1,3 | C4 | 均匀融合 | 任务导向融合 | P4−Full | K1,3−Full | C4−Full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| semantic_cosine | Q1 | 6187 | 3195 | 0.03734 | 0.04429 | 0.04914 | 0.04057 | 0.04558 | 0.04752 | 0.05107 | 0.485 | -0.372 | 0.129 |
| semantic_cosine | Q2 | 6147 | 3338 | 0.05271 | 0.06117 | 0.06768 | 0.05124 | 0.05970 | 0.06101 | 0.06458 | 0.651 | -0.992 | -0.146 |
| semantic_cosine | Q3 | 6189 | 3245 | 0.08564 | 0.09194 | 0.09048 | 0.07529 | 0.08677 | 0.08935 | 0.09323 | -0.145 | -1.664 | -0.517 |
| semantic_cosine | Q4 | 6249 | 2760 | 0.20163 | 0.20003 | 0.20451 | 0.18771 | 0.20227 | 0.19795 | 0.20627 | 0.448 | -1.232 | 0.224 |
| category_distance | zero | 1738 | 1011 | 0.28021 | 0.27733 | 0.27560 | 0.24971 | 0.28251 | 0.27215 | 0.28884 | -0.173 | -2.762 | 0.518 |
| category_distance | Q1 | 5617 | 2671 | 0.07513 | 0.08403 | 0.08741 | 0.07175 | 0.08385 | 0.08189 | 0.08830 | 0.338 | -1.228 | -0.018 |
| category_distance | Q2 | 5963 | 2810 | 0.15546 | 0.15915 | 0.16451 | 0.15127 | 0.15428 | 0.16099 | 0.16099 | 0.537 | -0.788 | -0.486 |
| category_distance | Q3 | 6856 | 3271 | 0.04201 | 0.04711 | 0.05076 | 0.04011 | 0.04565 | 0.04565 | 0.05163 | 0.365 | -0.700 | -0.146 |
| category_distance | Q4 | 2620 | 1577 | 0.04160 | 0.05115 | 0.05573 | 0.03855 | 0.05229 | 0.05534 | 0.05458 | 0.458 | -1.260 | 0.115 |
| category_distance | missing | 1978 | 1186 | 0.05662 | 0.05511 | 0.05713 | 0.04550 | 0.05966 | 0.05460 | 0.06269 | 0.202 | -0.961 | 0.455 |
| brand_same | 0 | 21144 | 6550 | 0.06167 | 0.06617 | 0.06948 | 0.05737 | 0.06522 | 0.06650 | 0.07000 | 0.331 | -0.880 | -0.095 |
| brand_same | 1 | 2520 | 1148 | 0.39444 | 0.40000 | 0.40873 | 0.37619 | 0.40357 | 0.39563 | 0.40992 | 0.873 | -2.381 | 0.357 |
| brand_same | missing | 1108 | 712 | 0.04242 | 0.05596 | 0.05325 | 0.03971 | 0.04874 | 0.05054 | 0.05957 | -0.271 | -1.625 | -0.722 |
| price_log_ratio | zero | 638 | 460 | 0.14890 | 0.13636 | 0.16144 | 0.11129 | 0.15987 | 0.13636 | 0.15831 | 2.508 | -2.508 | 2.351 |
| price_log_ratio | Q1 | 4207 | 1956 | 0.18184 | 0.19135 | 0.19539 | 0.18208 | 0.18945 | 0.18517 | 0.19634 | 0.404 | -0.927 | -0.190 |
| price_log_ratio | Q2 | 4451 | 2293 | 0.11503 | 0.12155 | 0.12447 | 0.10896 | 0.12357 | 0.12267 | 0.12514 | 0.292 | -1.258 | 0.202 |
| price_log_ratio | Q3 | 4418 | 2424 | 0.07990 | 0.08171 | 0.08850 | 0.07175 | 0.07945 | 0.08556 | 0.08533 | 0.679 | -0.996 | -0.226 |
| price_log_ratio | Q4 | 4398 | 2376 | 0.08481 | 0.08640 | 0.09459 | 0.08231 | 0.08890 | 0.09050 | 0.09482 | 0.819 | -0.409 | 0.250 |
| price_log_ratio | missing | 6660 | 3477 | 0.03709 | 0.04429 | 0.04084 | 0.03063 | 0.03889 | 0.04069 | 0.04520 | -0.345 | -1.366 | -0.541 |
| copurchase_lift | zero | 17403 | 6671 | 0.02477 | 0.02580 | 0.02816 | 0.02028 | 0.02557 | 0.02597 | 0.02798 | 0.236 | -0.552 | -0.023 |
| copurchase_lift | Q1 | 3598 | 988 | 0.21512 | 0.22957 | 0.23708 | 0.21707 | 0.22540 | 0.23013 | 0.24125 | 0.750 | -1.251 | -0.417 |
| copurchase_lift | Q2 | 2057 | 849 | 0.44482 | 0.46184 | 0.47010 | 0.43607 | 0.45698 | 0.46427 | 0.46087 | 0.826 | -2.577 | -0.486 |
| copurchase_lift | Q3 | 955 | 696 | 0.15393 | 0.18010 | 0.18325 | 0.12670 | 0.18115 | 0.16649 | 0.19058 | 0.314 | -5.340 | 0.105 |
| copurchase_lift | Q4 | 759 | 573 | 0.10277 | 0.09486 | 0.09618 | 0.06983 | 0.10672 | 0.08564 | 0.12385 | 0.132 | -2.503 | 1.186 |
| neighbor_jaccard | zero | 1442 | 1175 | 0.00347 | 0.00347 | 0.00347 | 0.00208 | 0.00416 | 0.00277 | 0.00277 | 0.000 | -0.139 | 0.069 |
| neighbor_jaccard | Q1 | 10704 | 5466 | 0.03401 | 0.03447 | 0.03709 | 0.03055 | 0.03587 | 0.03429 | 0.03821 | 0.262 | -0.392 | 0.140 |
| neighbor_jaccard | Q2 | 4815 | 2592 | 0.04611 | 0.05213 | 0.05462 | 0.04237 | 0.04901 | 0.05421 | 0.05358 | 0.249 | -0.976 | -0.312 |
| neighbor_jaccard | Q3 | 3840 | 1558 | 0.07526 | 0.08490 | 0.08620 | 0.06563 | 0.07786 | 0.08568 | 0.08594 | 0.130 | -1.927 | -0.703 |
| neighbor_jaccard | Q4 | 3971 | 928 | 0.36892 | 0.38227 | 0.39335 | 0.35734 | 0.38403 | 0.37723 | 0.39738 | 1.108 | -2.493 | 0.176 |
| next_dist_similarity | zero | 8985 | 4668 | 0.01547 | 0.01614 | 0.01736 | 0.01224 | 0.01658 | 0.01603 | 0.01925 | 0.122 | -0.390 | 0.045 |
| next_dist_similarity | Q1 | 4627 | 2616 | 0.01210 | 0.01448 | 0.01362 | 0.01016 | 0.01448 | 0.01318 | 0.01729 | -0.086 | -0.432 | 0.000 |
| next_dist_similarity | Q2 | 3660 | 1731 | 0.10464 | 0.10383 | 0.11175 | 0.08934 | 0.10164 | 0.10738 | 0.10929 | 0.792 | -1.448 | -0.219 |
| next_dist_similarity | Q3 | 3760 | 1703 | 0.09681 | 0.10612 | 0.11330 | 0.08564 | 0.10532 | 0.10638 | 0.11170 | 0.718 | -2.048 | -0.080 |
| next_dist_similarity | Q4 | 3564 | 962 | 0.39254 | 0.41386 | 0.42116 | 0.39226 | 0.41105 | 0.40937 | 0.42200 | 0.730 | -2.160 | -0.281 |
| next_dist_similarity | missing | 176 | 93 | 0.02273 | 0.01705 | 0.01705 | 0.00568 | 0.00568 | 0.01136 | 0.01136 | 0.000 | -1.136 | -1.136 |
| transition_directionality | zero | 20918 | 6929 | 0.03887 | 0.04169 | 0.04427 | 0.03447 | 0.04116 | 0.04183 | 0.04446 | 0.258 | -0.722 | -0.053 |
| transition_directionality | Q1 | 1492 | 465 | 0.29021 | 0.32172 | 0.34048 | 0.29223 | 0.31635 | 0.32775 | 0.34048 | 1.877 | -2.949 | -0.536 |
| transition_directionality | Q2 | 812 | 506 | 0.23522 | 0.26232 | 0.26970 | 0.21921 | 0.24877 | 0.25369 | 0.26970 | 0.739 | -4.310 | -1.355 |
| transition_directionality | Q3 | 669 | 343 | 0.47235 | 0.46786 | 0.46936 | 0.42750 | 0.47683 | 0.46039 | 0.48430 | 0.149 | -4.036 | 0.897 |
| transition_directionality | Q4 | 881 | 232 | 0.67196 | 0.67083 | 0.67083 | 0.66288 | 0.67650 | 0.65948 | 0.67877 | 0.000 | -0.795 | 0.568 |

差值单位为 Recall@10 百分点；每个组的总和覆盖全部 24,772 个事件；各模型按组求和等于总体命中数。

## 表 S2：所有特征、分组与单模体对的 discordant hit 计数（m-only/n-only）

| 特征 | 组 | 模体对 (m vs n) | n | m-only | n-only | both | neither | D 均值 (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| semantic_cosine | Q1 | p4_vs_k13 | 6187 | 132 | 79 | 172 | 5804 | 0.857 |
| semantic_cosine | Q2 | p4_vs_k13 | 6147 | 175 | 74 | 241 | 5657 | 1.643 |
| semantic_cosine | Q3 | p4_vs_k13 | 6189 | 194 | 100 | 366 | 5529 | 1.519 |
| semantic_cosine | Q4 | p4_vs_k13 | 6249 | 233 | 128 | 1045 | 4843 | 1.680 |
| semantic_cosine | Q1 | p4_vs_c4 | 6187 | 107 | 85 | 197 | 5798 | 0.356 |
| semantic_cosine | Q2 | p4_vs_c4 | 6147 | 150 | 101 | 266 | 5630 | 0.797 |
| semantic_cosine | Q3 | p4_vs_c4 | 6189 | 134 | 111 | 426 | 5518 | 0.372 |
| semantic_cosine | Q4 | p4_vs_c4 | 6249 | 162 | 148 | 1116 | 4823 | 0.224 |
| semantic_cosine | Q1 | k13_vs_c4 | 6187 | 83 | 114 | 168 | 5822 | -0.501 |
| semantic_cosine | Q2 | k13_vs_c4 | 6147 | 75 | 127 | 240 | 5705 | -0.846 |
| semantic_cosine | Q3 | k13_vs_c4 | 6189 | 89 | 160 | 377 | 5563 | -1.147 |
| semantic_cosine | Q4 | k13_vs_c4 | 6249 | 112 | 203 | 1061 | 4873 | -1.456 |
| category_distance | zero | p4_vs_k13 | 1738 | 94 | 49 | 385 | 1210 | 2.589 |
| category_distance | Q1 | p4_vs_k13 | 5617 | 185 | 97 | 306 | 5029 | 1.567 |
| category_distance | Q2 | p4_vs_k13 | 5963 | 169 | 90 | 812 | 4892 | 1.325 |
| category_distance | Q3 | p4_vs_k13 | 6856 | 171 | 98 | 177 | 6410 | 1.065 |
| category_distance | Q4 | p4_vs_k13 | 2620 | 65 | 20 | 81 | 2454 | 1.718 |
| category_distance | missing | p4_vs_k13 | 1978 | 50 | 27 | 63 | 1838 | 1.163 |
| category_distance | zero | p4_vs_c4 | 1738 | 59 | 71 | 420 | 1188 | -0.690 |
| category_distance | Q1 | p4_vs_c4 | 5617 | 137 | 117 | 354 | 5009 | 0.356 |
| category_distance | Q2 | p4_vs_c4 | 5963 | 148 | 87 | 833 | 4895 | 1.023 |
| category_distance | Q3 | p4_vs_c4 | 6856 | 131 | 96 | 217 | 6412 | 0.511 |
| category_distance | Q4 | p4_vs_c4 | 2620 | 43 | 34 | 103 | 2440 | 0.344 |
| category_distance | missing | p4_vs_c4 | 1978 | 35 | 40 | 78 | 1825 | -0.253 |
| category_distance | zero | k13_vs_c4 | 1738 | 33 | 90 | 401 | 1214 | -3.280 |
| category_distance | Q1 | k13_vs_c4 | 5617 | 93 | 161 | 310 | 5053 | -1.211 |
| category_distance | Q2 | k13_vs_c4 | 5963 | 105 | 123 | 797 | 4938 | -0.302 |
| category_distance | Q3 | k13_vs_c4 | 6856 | 91 | 129 | 184 | 6452 | -0.554 |
| category_distance | Q4 | k13_vs_c4 | 2620 | 16 | 52 | 85 | 2467 | -1.374 |
| category_distance | missing | k13_vs_c4 | 1978 | 21 | 49 | 69 | 1839 | -1.416 |
| brand_same | 0 | p4_vs_k13 | 21144 | 564 | 308 | 905 | 19367 | 1.211 |
| brand_same | 1 | p4_vs_k13 | 2520 | 140 | 58 | 890 | 1432 | 3.254 |
| brand_same | missing | p4_vs_k13 | 1108 | 30 | 15 | 29 | 1034 | 1.354 |
| brand_same | 0 | p4_vs_c4 | 21144 | 441 | 351 | 1028 | 19324 | 0.426 |
| brand_same | 1 | p4_vs_c4 | 2520 | 85 | 72 | 945 | 1418 | 0.516 |
| brand_same | missing | p4_vs_c4 | 1108 | 27 | 22 | 32 | 1027 | 0.451 |
| brand_same | 0 | k13_vs_c4 | 21144 | 294 | 460 | 919 | 19471 | -0.785 |
| brand_same | 1 | k13_vs_c4 | 2520 | 52 | 121 | 896 | 1451 | -2.738 |
| brand_same | missing | k13_vs_c4 | 1108 | 13 | 23 | 31 | 1041 | -0.903 |
| price_log_ratio | zero | p4_vs_k13 | 638 | 48 | 16 | 55 | 519 | 5.016 |
| price_log_ratio | Q1 | p4_vs_k13 | 4207 | 141 | 85 | 681 | 3300 | 1.331 |
| price_log_ratio | Q2 | p4_vs_k13 | 4451 | 138 | 69 | 416 | 3828 | 1.550 |
| price_log_ratio | Q3 | p4_vs_k13 | 4418 | 156 | 82 | 235 | 3945 | 1.675 |
| price_log_ratio | Q4 | p4_vs_k13 | 4398 | 120 | 66 | 296 | 3916 | 1.228 |
| price_log_ratio | missing | p4_vs_k13 | 6660 | 131 | 63 | 141 | 6325 | 1.021 |
| price_log_ratio | zero | p4_vs_c4 | 638 | 23 | 22 | 80 | 513 | 0.157 |
| price_log_ratio | Q1 | p4_vs_c4 | 4207 | 116 | 91 | 706 | 3294 | 0.594 |
| price_log_ratio | Q2 | p4_vs_c4 | 4451 | 91 | 87 | 463 | 3810 | 0.090 |
| price_log_ratio | Q3 | p4_vs_c4 | 4418 | 133 | 93 | 258 | 3934 | 0.905 |
| price_log_ratio | Q4 | p4_vs_c4 | 4398 | 86 | 61 | 330 | 3921 | 0.568 |
| price_log_ratio | missing | p4_vs_c4 | 6660 | 104 | 91 | 168 | 6297 | 0.195 |
| price_log_ratio | zero | k13_vs_c4 | 638 | 9 | 40 | 62 | 527 | -4.859 |
| price_log_ratio | Q1 | k13_vs_c4 | 4207 | 85 | 116 | 681 | 3325 | -0.737 |
| price_log_ratio | Q2 | k13_vs_c4 | 4451 | 57 | 122 | 428 | 3844 | -1.460 |
| price_log_ratio | Q3 | k13_vs_c4 | 4418 | 80 | 114 | 237 | 3987 | -0.770 |
| price_log_ratio | Q4 | k13_vs_c4 | 4398 | 63 | 92 | 299 | 3944 | -0.659 |
| price_log_ratio | missing | k13_vs_c4 | 6660 | 65 | 120 | 139 | 6336 | -0.826 |
| copurchase_lift | zero | p4_vs_k13 | 17403 | 262 | 125 | 228 | 16788 | 0.787 |
| copurchase_lift | Q1 | p4_vs_k13 | 3598 | 246 | 174 | 607 | 2571 | 2.001 |
| copurchase_lift | Q2 | p4_vs_k13 | 2057 | 109 | 39 | 858 | 1051 | 3.403 |
| copurchase_lift | Q3 | p4_vs_k13 | 955 | 78 | 24 | 97 | 756 | 5.654 |
| copurchase_lift | Q4 | p4_vs_k13 | 759 | 39 | 19 | 34 | 667 | 2.635 |
| copurchase_lift | zero | p4_vs_c4 | 17403 | 211 | 166 | 279 | 16747 | 0.259 |
| copurchase_lift | Q1 | p4_vs_c4 | 3598 | 200 | 158 | 653 | 2587 | 1.167 |
| copurchase_lift | Q2 | p4_vs_c4 | 2057 | 78 | 51 | 889 | 1039 | 1.313 |
| copurchase_lift | Q3 | p4_vs_c4 | 955 | 39 | 37 | 136 | 743 | 0.209 |
| copurchase_lift | Q4 | p4_vs_c4 | 759 | 25 | 33 | 48 | 653 | -1.054 |
| copurchase_lift | zero | k13_vs_c4 | 17403 | 120 | 212 | 233 | 16838 | -0.529 |
| copurchase_lift | Q1 | k13_vs_c4 | 3598 | 164 | 194 | 617 | 2623 | -0.834 |
| copurchase_lift | Q2 | k13_vs_c4 | 2057 | 44 | 87 | 853 | 1073 | -2.090 |
| copurchase_lift | Q3 | k13_vs_c4 | 955 | 15 | 67 | 106 | 767 | -5.445 |
| copurchase_lift | Q4 | k13_vs_c4 | 759 | 16 | 44 | 37 | 662 | -3.689 |
| neighbor_jaccard | zero | p4_vs_k13 | 1442 | 4 | 2 | 1 | 1435 | 0.139 |
| neighbor_jaccard | Q1 | p4_vs_k13 | 10704 | 171 | 101 | 226 | 10206 | 0.654 |
| neighbor_jaccard | Q2 | p4_vs_k13 | 4815 | 113 | 54 | 150 | 4498 | 1.225 |
| neighbor_jaccard | Q3 | p4_vs_k13 | 3840 | 163 | 84 | 168 | 3425 | 2.057 |
| neighbor_jaccard | Q4 | p4_vs_k13 | 3971 | 283 | 140 | 1279 | 2269 | 3.601 |
| neighbor_jaccard | zero | p4_vs_c4 | 1442 | 2 | 3 | 3 | 1434 | -0.069 |
| neighbor_jaccard | Q1 | p4_vs_c4 | 10704 | 137 | 124 | 260 | 10183 | 0.121 |
| neighbor_jaccard | Q2 | p4_vs_c4 | 4815 | 84 | 57 | 179 | 4495 | 0.561 |
| neighbor_jaccard | Q3 | p4_vs_c4 | 3840 | 120 | 88 | 211 | 3421 | 0.833 |
| neighbor_jaccard | Q4 | p4_vs_c4 | 3971 | 210 | 173 | 1352 | 2236 | 0.932 |
| neighbor_jaccard | zero | k13_vs_c4 | 1442 | 1 | 4 | 2 | 1435 | -0.208 |
| neighbor_jaccard | Q1 | k13_vs_c4 | 10704 | 95 | 152 | 232 | 10225 | -0.533 |
| neighbor_jaccard | Q2 | k13_vs_c4 | 4815 | 53 | 85 | 151 | 4526 | -0.665 |
| neighbor_jaccard | Q3 | k13_vs_c4 | 3840 | 69 | 116 | 183 | 3472 | -1.224 |
| neighbor_jaccard | Q4 | k13_vs_c4 | 3971 | 141 | 247 | 1278 | 2305 | -2.669 |
| next_dist_similarity | zero | p4_vs_k13 | 8985 | 85 | 39 | 71 | 8790 | 0.512 |
| next_dist_similarity | Q1 | p4_vs_k13 | 4627 | 37 | 21 | 26 | 4543 | 0.346 |
| next_dist_similarity | Q2 | p4_vs_k13 | 3660 | 180 | 98 | 229 | 3153 | 2.240 |
| next_dist_similarity | Q3 | p4_vs_k13 | 3760 | 203 | 99 | 223 | 3235 | 2.766 |
| next_dist_similarity | Q4 | p4_vs_k13 | 3564 | 227 | 124 | 1274 | 1939 | 2.890 |
| next_dist_similarity | missing | p4_vs_k13 | 176 | 2 | 0 | 1 | 173 | 1.136 |
| next_dist_similarity | zero | p4_vs_c4 | 8985 | 75 | 68 | 81 | 8761 | 0.078 |
| next_dist_similarity | Q1 | p4_vs_c4 | 4627 | 27 | 31 | 36 | 4533 | -0.086 |
| next_dist_similarity | Q2 | p4_vs_c4 | 3660 | 132 | 95 | 277 | 3156 | 1.011 |
| next_dist_similarity | Q3 | p4_vs_c4 | 3760 | 146 | 116 | 280 | 3218 | 0.798 |
| next_dist_similarity | Q4 | p4_vs_c4 | 3564 | 171 | 135 | 1330 | 1928 | 1.010 |
| next_dist_similarity | missing | p4_vs_c4 | 176 | 2 | 0 | 1 | 173 | 1.136 |
| next_dist_similarity | zero | k13_vs_c4 | 8985 | 35 | 74 | 75 | 8801 | -0.434 |
| next_dist_similarity | Q1 | k13_vs_c4 | 4627 | 21 | 41 | 26 | 4539 | -0.432 |
| next_dist_similarity | Q2 | k13_vs_c4 | 3660 | 90 | 135 | 237 | 3198 | -1.230 |
| next_dist_similarity | Q3 | k13_vs_c4 | 3760 | 84 | 158 | 238 | 3280 | -1.968 |
| next_dist_similarity | Q4 | k13_vs_c4 | 3564 | 129 | 196 | 1269 | 1970 | -1.880 |
| next_dist_similarity | missing | k13_vs_c4 | 176 | 0 | 0 | 1 | 175 | 0.000 |
| transition_directionality | zero | p4_vs_k13 | 20918 | 433 | 228 | 493 | 19764 | 0.980 |
| transition_directionality | Q1 | p4_vs_k13 | 1492 | 162 | 90 | 346 | 894 | 4.826 |
| transition_directionality | Q2 | p4_vs_k13 | 812 | 60 | 19 | 159 | 574 | 5.049 |
| transition_directionality | Q3 | p4_vs_k13 | 669 | 44 | 16 | 270 | 339 | 4.185 |
| transition_directionality | Q4 | p4_vs_k13 | 881 | 35 | 28 | 556 | 262 | 0.795 |
| transition_directionality | zero | p4_vs_c4 | 20918 | 337 | 272 | 589 | 19720 | 0.311 |
| transition_directionality | Q1 | p4_vs_c4 | 1492 | 122 | 86 | 386 | 898 | 2.413 |
| transition_directionality | Q2 | p4_vs_c4 | 812 | 46 | 29 | 173 | 564 | 2.094 |
| transition_directionality | Q3 | p4_vs_c4 | 669 | 24 | 29 | 290 | 326 | -0.747 |
| transition_directionality | Q4 | p4_vs_c4 | 881 | 24 | 29 | 567 | 261 | -0.568 |
| transition_directionality | zero | k13_vs_c4 | 20918 | 205 | 345 | 516 | 19852 | -0.669 |
| transition_directionality | Q1 | k13_vs_c4 | 1492 | 91 | 127 | 345 | 929 | -2.413 |
| transition_directionality | Q2 | k13_vs_c4 | 812 | 27 | 51 | 151 | 583 | -2.956 |
| transition_directionality | Q3 | k13_vs_c4 | 669 | 19 | 52 | 267 | 331 | -4.933 |
| transition_directionality | Q4 | k13_vs_c4 | 881 | 17 | 29 | 567 | 268 | -1.362 |

`D_mn(e)=H_m(e)-H_n(e)`；对每组 `m_only+n_only+both+neither=n`，且 `m_only-n_only` 等于 D 的分子；完整计数可从 `results.json` 复算。

## 表 S3：主交互检验的支持组均值 D、组均 95% CI 与整体 Wald 统计

| 特征 | 模体对 | 组 | 组 n | 组均值 D (pp) | 组均 95% CI (pp) | Wald (target-cluster robust) | p 值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| semantic_cosine | p4_vs_k13 | Q1 | 6187 | 0.857 | [0.315, 1.409] | 6.07 (df=3, clusters=7075, n=24772) | raw=0.1081; Holm=1.0000 |
| semantic_cosine | p4_vs_k13 | Q2 | 6147 | 1.643 | [0.976, 2.286] | 6.07 (df=3, clusters=7075, n=24772) | raw=0.1081; Holm=1.0000 |
| semantic_cosine | p4_vs_k13 | Q3 | 6189 | 1.519 | [0.871, 2.199] | 6.07 (df=3, clusters=7075, n=24772) | raw=0.1081; Holm=1.0000 |
| semantic_cosine | p4_vs_k13 | Q4 | 6249 | 1.680 | [0.825, 2.633] | 6.07 (df=3, clusters=7075, n=24772) | raw=0.1081; Holm=1.0000 |
| semantic_cosine | p4_vs_c4 | Q1 | 6187 | 0.356 | [-0.196, 0.933] | 2.82 (df=3, clusters=7075, n=24772) | raw=0.4199; Holm=1.0000 |
| semantic_cosine | p4_vs_c4 | Q2 | 6147 | 0.797 | [0.221, 1.376] | 2.82 (df=3, clusters=7075, n=24772) | raw=0.4199; Holm=1.0000 |
| semantic_cosine | p4_vs_c4 | Q3 | 6189 | 0.372 | [-0.187, 0.927] | 2.82 (df=3, clusters=7075, n=24772) | raw=0.4199; Holm=1.0000 |
| semantic_cosine | p4_vs_c4 | Q4 | 6249 | 0.224 | [-0.489, 1.005] | 2.82 (df=3, clusters=7075, n=24772) | raw=0.4199; Holm=1.0000 |
| semantic_cosine | k13_vs_c4 | Q1 | 6187 | -0.501 | [-1.134, 0.047] | 4.62 (df=3, clusters=7075, n=24772) | raw=0.2015; Holm=1.0000 |
| semantic_cosine | k13_vs_c4 | Q2 | 6147 | -0.846 | [-1.344, -0.312] | 4.62 (df=3, clusters=7075, n=24772) | raw=0.2015; Holm=1.0000 |
| semantic_cosine | k13_vs_c4 | Q3 | 6189 | -1.147 | [-1.833, -0.519] | 4.62 (df=3, clusters=7075, n=24772) | raw=0.2015; Holm=1.0000 |
| semantic_cosine | k13_vs_c4 | Q4 | 6249 | -1.456 | [-2.380, -0.575] | 4.62 (df=3, clusters=7075, n=24772) | raw=0.2015; Holm=1.0000 |
| category_distance | p4_vs_k13 | zero | 1738 | 2.589 | [0.828, 4.611] | 3.64 (df=5, clusters=7075, n=24772) | raw=0.6024; Holm=1.0000 |
| category_distance | p4_vs_k13 | Q1 | 5617 | 1.567 | [0.749, 2.375] | 3.64 (df=5, clusters=7075, n=24772) | raw=0.6024; Holm=1.0000 |
| category_distance | p4_vs_k13 | Q2 | 5963 | 1.325 | [0.710, 2.053] | 3.64 (df=5, clusters=7075, n=24772) | raw=0.6024; Holm=1.0000 |
| category_distance | p4_vs_k13 | Q3 | 6856 | 1.065 | [0.387, 1.701] | 3.64 (df=5, clusters=7075, n=24772) | raw=0.6024; Holm=1.0000 |
| category_distance | p4_vs_k13 | Q4 | 2620 | 1.718 | [0.727, 2.822] | 3.64 (df=5, clusters=7075, n=24772) | raw=0.6024; Holm=1.0000 |
| category_distance | p4_vs_k13 | missing | 1978 | 1.163 | [0.261, 2.072] | 3.64 (df=5, clusters=7075, n=24772) | raw=0.6024; Holm=1.0000 |
| category_distance | p4_vs_c4 | zero | 1738 | -0.690 | [-2.407, 0.969] | 7.69 (df=5, clusters=7075, n=24772) | raw=0.1740; Holm=1.0000 |
| category_distance | p4_vs_c4 | Q1 | 5617 | 0.356 | [-0.230, 0.938] | 7.69 (df=5, clusters=7075, n=24772) | raw=0.1740; Holm=1.0000 |
| category_distance | p4_vs_c4 | Q2 | 5963 | 1.023 | [0.370, 1.787] | 7.69 (df=5, clusters=7075, n=24772) | raw=0.1740; Holm=1.0000 |
| category_distance | p4_vs_c4 | Q3 | 6856 | 0.511 | [-0.059, 1.046] | 7.69 (df=5, clusters=7075, n=24772) | raw=0.1740; Holm=1.0000 |
| category_distance | p4_vs_c4 | Q4 | 2620 | 0.344 | [-0.395, 1.149] | 7.69 (df=5, clusters=7075, n=24772) | raw=0.1740; Holm=1.0000 |
| category_distance | p4_vs_c4 | missing | 1978 | -0.253 | [-1.151, 0.679] | 7.69 (df=5, clusters=7075, n=24772) | raw=0.1740; Holm=1.0000 |
| category_distance | k13_vs_c4 | zero | 1738 | -3.280 | [-5.347, -1.461] | 15 (df=5, clusters=7075, n=24772) | raw=0.0105; Holm=0.1882 |
| category_distance | k13_vs_c4 | Q1 | 5617 | -1.211 | [-1.962, -0.562] | 15 (df=5, clusters=7075, n=24772) | raw=0.0105; Holm=0.1882 |
| category_distance | k13_vs_c4 | Q2 | 5963 | -0.302 | [-1.033, 0.393] | 15 (df=5, clusters=7075, n=24772) | raw=0.0105; Holm=0.1882 |
| category_distance | k13_vs_c4 | Q3 | 6856 | -0.554 | [-1.184, 0.014] | 15 (df=5, clusters=7075, n=24772) | raw=0.0105; Holm=0.1882 |
| category_distance | k13_vs_c4 | Q4 | 2620 | -1.374 | [-2.233, -0.603] | 15 (df=5, clusters=7075, n=24772) | raw=0.0105; Holm=0.1882 |
| category_distance | k13_vs_c4 | missing | 1978 | -1.416 | [-2.344, -0.493] | 15 (df=5, clusters=7075, n=24772) | raw=0.0105; Holm=0.1882 |
| brand_same | p4_vs_k13 | 0 | 21144 | 1.211 | [0.762, 1.653] | 5.62 (df=2, clusters=7075, n=24772) | raw=0.0601; Holm=0.7811 |
| brand_same | p4_vs_k13 | 1 | 2520 | 3.254 | [1.702, 5.101] | 5.62 (df=2, clusters=7075, n=24772) | raw=0.0601; Holm=0.7811 |
| brand_same | p4_vs_k13 | missing | 1108 | 1.354 | [0.400, 2.425] | 5.62 (df=2, clusters=7075, n=24772) | raw=0.0601; Holm=0.7811 |
| brand_same | p4_vs_c4 | 0 | 21144 | 0.426 | [0.034, 0.832] | 0.0209 (df=2, clusters=7075, n=24772) | raw=0.9896; Holm=1.0000 |
| brand_same | p4_vs_c4 | 1 | 2520 | 0.516 | [-0.843, 1.792] | 0.0209 (df=2, clusters=7075, n=24772) | raw=0.9896; Holm=1.0000 |
| brand_same | p4_vs_c4 | missing | 1108 | 0.451 | [-1.013, 2.031] | 0.0209 (df=2, clusters=7075, n=24772) | raw=0.9896; Holm=1.0000 |
| brand_same | k13_vs_c4 | 0 | 21144 | -0.785 | [-1.237, -0.384] | 6.3 (df=2, clusters=7075, n=24772) | raw=0.0428; Holm=0.6417 |
| brand_same | k13_vs_c4 | 1 | 2520 | -2.738 | [-4.640, -1.278] | 6.3 (df=2, clusters=7075, n=24772) | raw=0.0428; Holm=0.6417 |
| brand_same | k13_vs_c4 | missing | 1108 | -0.903 | [-2.064, 0.293] | 6.3 (df=2, clusters=7075, n=24772) | raw=0.0428; Holm=0.6417 |
| price_log_ratio | p4_vs_k13 | zero | 638 | 5.016 | [1.898, 7.879] | 8.05 (df=5, clusters=7075, n=24772) | raw=0.1538; Holm=1.0000 |
| price_log_ratio | p4_vs_k13 | Q1 | 4207 | 1.331 | [0.485, 2.221] | 8.05 (df=5, clusters=7075, n=24772) | raw=0.1538; Holm=1.0000 |
| price_log_ratio | p4_vs_k13 | Q2 | 4451 | 1.550 | [0.746, 2.364] | 8.05 (df=5, clusters=7075, n=24772) | raw=0.1538; Holm=1.0000 |
| price_log_ratio | p4_vs_k13 | Q3 | 4418 | 1.675 | [0.766, 2.595] | 8.05 (df=5, clusters=7075, n=24772) | raw=0.1538; Holm=1.0000 |
| price_log_ratio | p4_vs_k13 | Q4 | 4398 | 1.228 | [0.334, 2.091] | 8.05 (df=5, clusters=7075, n=24772) | raw=0.1538; Holm=1.0000 |
| price_log_ratio | p4_vs_k13 | missing | 6660 | 1.021 | [0.557, 1.554] | 8.05 (df=5, clusters=7075, n=24772) | raw=0.1538; Holm=1.0000 |
| price_log_ratio | p4_vs_c4 | zero | 638 | 0.157 | [-2.212, 2.377] | 3.78 (df=5, clusters=7075, n=24772) | raw=0.5820; Holm=1.0000 |
| price_log_ratio | p4_vs_c4 | Q1 | 4207 | 0.594 | [-0.241, 1.272] | 3.78 (df=5, clusters=7075, n=24772) | raw=0.5820; Holm=1.0000 |
| price_log_ratio | p4_vs_c4 | Q2 | 4451 | 0.090 | [-0.563, 0.772] | 3.78 (df=5, clusters=7075, n=24772) | raw=0.5820; Holm=1.0000 |
| price_log_ratio | p4_vs_c4 | Q3 | 4418 | 0.905 | [-0.023, 1.845] | 3.78 (df=5, clusters=7075, n=24772) | raw=0.5820; Holm=1.0000 |
| price_log_ratio | p4_vs_c4 | Q4 | 4398 | 0.568 | [-0.071, 1.174] | 3.78 (df=5, clusters=7075, n=24772) | raw=0.5820; Holm=1.0000 |
| price_log_ratio | p4_vs_c4 | missing | 6660 | 0.195 | [-0.298, 0.742] | 3.78 (df=5, clusters=7075, n=24772) | raw=0.5820; Holm=1.0000 |
| price_log_ratio | k13_vs_c4 | zero | 638 | -4.859 | [-7.849, -2.138] | 12 (df=5, clusters=7075, n=24772) | raw=0.0351; Holm=0.5620 |
| price_log_ratio | k13_vs_c4 | Q1 | 4207 | -0.737 | [-1.645, 0.138] | 12 (df=5, clusters=7075, n=24772) | raw=0.0351; Holm=0.5620 |
| price_log_ratio | k13_vs_c4 | Q2 | 4451 | -1.460 | [-2.241, -0.769] | 12 (df=5, clusters=7075, n=24772) | raw=0.0351; Holm=0.5620 |
| price_log_ratio | k13_vs_c4 | Q3 | 4418 | -0.770 | [-1.606, 0.022] | 12 (df=5, clusters=7075, n=24772) | raw=0.0351; Holm=0.5620 |
| price_log_ratio | k13_vs_c4 | Q4 | 4398 | -0.659 | [-1.384, 0.046] | 12 (df=5, clusters=7075, n=24772) | raw=0.0351; Holm=0.5620 |
| price_log_ratio | k13_vs_c4 | missing | 6660 | -0.826 | [-1.300, -0.371] | 12 (df=5, clusters=7075, n=24772) | raw=0.0351; Holm=0.5620 |
| copurchase_lift | p4_vs_k13 | zero | 17403 | 0.787 | [0.513, 1.062] | 21.3 (df=4, clusters=7075, n=24772) | raw=0.00027; Holm=0.0057 |
| copurchase_lift | p4_vs_k13 | Q1 | 3598 | 2.001 | [0.189, 3.680] | 21.3 (df=4, clusters=7075, n=24772) | raw=0.00027; Holm=0.0057 |
| copurchase_lift | p4_vs_k13 | Q2 | 2057 | 3.403 | [1.937, 5.127] | 21.3 (df=4, clusters=7075, n=24772) | raw=0.00027; Holm=0.0057 |
| copurchase_lift | p4_vs_k13 | Q3 | 955 | 5.654 | [2.925, 8.412] | 21.3 (df=4, clusters=7075, n=24772) | raw=0.00027; Holm=0.0057 |
| copurchase_lift | p4_vs_k13 | Q4 | 759 | 2.635 | [-0.142, 5.615] | 21.3 (df=4, clusters=7075, n=24772) | raw=0.00027; Holm=0.0057 |
| copurchase_lift | p4_vs_c4 | zero | 17403 | 0.259 | [0.012, 0.521] | 4.94 (df=4, clusters=7075, n=24772) | raw=0.2935; Holm=1.0000 |
| copurchase_lift | p4_vs_c4 | Q1 | 3598 | 1.167 | [-0.337, 2.702] | 4.94 (df=4, clusters=7075, n=24772) | raw=0.2935; Holm=1.0000 |
| copurchase_lift | p4_vs_c4 | Q2 | 2057 | 1.313 | [0.108, 2.568] | 4.94 (df=4, clusters=7075, n=24772) | raw=0.2935; Holm=1.0000 |
| copurchase_lift | p4_vs_c4 | Q3 | 955 | 0.209 | [-1.992, 2.326] | 4.94 (df=4, clusters=7075, n=24772) | raw=0.2935; Holm=1.0000 |
| copurchase_lift | p4_vs_c4 | Q4 | 759 | -1.054 | [-3.722, 1.472] | 4.94 (df=4, clusters=7075, n=24772) | raw=0.2935; Holm=1.0000 |
| copurchase_lift | k13_vs_c4 | zero | 17403 | -0.529 | [-0.812, -0.286] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.25e-05; Holm=0.00098 |
| copurchase_lift | k13_vs_c4 | Q1 | 3598 | -0.834 | [-2.537, 0.718] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.25e-05; Holm=0.00098 |
| copurchase_lift | k13_vs_c4 | Q2 | 2057 | -2.090 | [-3.580, -0.770] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.25e-05; Holm=0.00098 |
| copurchase_lift | k13_vs_c4 | Q3 | 955 | -5.445 | [-7.686, -3.318] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.25e-05; Holm=0.00098 |
| copurchase_lift | k13_vs_c4 | Q4 | 759 | -3.689 | [-6.828, -0.659] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.25e-05; Holm=0.00098 |
| neighbor_jaccard | p4_vs_k13 | zero | 1442 | 0.139 | [-0.137, 0.402] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.10e-05; Holm=0.00098 |
| neighbor_jaccard | p4_vs_k13 | Q1 | 10704 | 0.654 | [0.288, 1.010] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.10e-05; Holm=0.00098 |
| neighbor_jaccard | p4_vs_k13 | Q2 | 4815 | 1.225 | [0.607, 1.892] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.10e-05; Holm=0.00098 |
| neighbor_jaccard | p4_vs_k13 | Q3 | 3840 | 2.057 | [1.125, 3.005] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.10e-05; Holm=0.00098 |
| neighbor_jaccard | p4_vs_k13 | Q4 | 3971 | 3.601 | [2.218, 5.280] | 25.4 (df=4, clusters=7075, n=24772) | raw=4.10e-05; Holm=0.00098 |
| neighbor_jaccard | p4_vs_c4 | zero | 1442 | -0.069 | [-0.459, 0.269] | 6.52 (df=4, clusters=7075, n=24772) | raw=0.1634; Holm=1.0000 |
| neighbor_jaccard | p4_vs_c4 | Q1 | 10704 | 0.121 | [-0.216, 0.484] | 6.52 (df=4, clusters=7075, n=24772) | raw=0.1634; Holm=1.0000 |
| neighbor_jaccard | p4_vs_c4 | Q2 | 4815 | 0.561 | [0.105, 1.020] | 6.52 (df=4, clusters=7075, n=24772) | raw=0.1634; Holm=1.0000 |
| neighbor_jaccard | p4_vs_c4 | Q3 | 3840 | 0.833 | [-0.028, 1.736] | 6.52 (df=4, clusters=7075, n=24772) | raw=0.1634; Holm=1.0000 |
| neighbor_jaccard | p4_vs_c4 | Q4 | 3971 | 0.932 | [-0.493, 2.264] | 6.52 (df=4, clusters=7075, n=24772) | raw=0.1634; Holm=1.0000 |
| neighbor_jaccard | k13_vs_c4 | zero | 1442 | -0.208 | [-0.544, 0.000] | 11.9 (df=4, clusters=7075, n=24772) | raw=0.0181; Holm=0.3084 |
| neighbor_jaccard | k13_vs_c4 | Q1 | 10704 | -0.533 | [-0.879, -0.162] | 11.9 (df=4, clusters=7075, n=24772) | raw=0.0181; Holm=0.3084 |
| neighbor_jaccard | k13_vs_c4 | Q2 | 4815 | -0.665 | [-1.197, -0.147] | 11.9 (df=4, clusters=7075, n=24772) | raw=0.0181; Holm=0.3084 |
| neighbor_jaccard | k13_vs_c4 | Q3 | 3840 | -1.224 | [-2.086, -0.461] | 11.9 (df=4, clusters=7075, n=24772) | raw=0.0181; Holm=0.3084 |
| neighbor_jaccard | k13_vs_c4 | Q4 | 3971 | -2.669 | [-4.275, -1.279] | 11.9 (df=4, clusters=7075, n=24772) | raw=0.0181; Holm=0.3084 |
| next_dist_similarity | p4_vs_k13 | zero | 8985 | 0.512 | [0.213, 0.790] | 20.7 (df=5, clusters=7075, n=24772) | raw=0.00094; Holm=0.0178 |
| next_dist_similarity | p4_vs_k13 | Q1 | 4627 | 0.346 | [-0.021, 0.706] | 20.7 (df=5, clusters=7075, n=24772) | raw=0.00094; Holm=0.0178 |
| next_dist_similarity | p4_vs_k13 | Q2 | 3660 | 2.240 | [1.157, 3.407] | 20.7 (df=5, clusters=7075, n=24772) | raw=0.00094; Holm=0.0178 |
| next_dist_similarity | p4_vs_k13 | Q3 | 3760 | 2.766 | [1.402, 4.047] | 20.7 (df=5, clusters=7075, n=24772) | raw=0.00094; Holm=0.0178 |
| next_dist_similarity | p4_vs_k13 | Q4 | 3564 | 2.890 | [1.559, 4.541] | 20.7 (df=5, clusters=7075, n=24772) | raw=0.00094; Holm=0.0178 |
| next_dist_similarity | p4_vs_k13 | missing | 176 | 1.136 | [0.000, 3.049] | 20.7 (df=5, clusters=7075, n=24772) | raw=0.00094; Holm=0.0178 |
| next_dist_similarity | p4_vs_c4 | zero | 8985 | 0.078 | [-0.243, 0.385] | 7.53 (df=5, clusters=7075, n=24772) | raw=0.1841; Holm=1.0000 |
| next_dist_similarity | p4_vs_c4 | Q1 | 4627 | -0.086 | [-0.431, 0.261] | 7.53 (df=5, clusters=7075, n=24772) | raw=0.1841; Holm=1.0000 |
| next_dist_similarity | p4_vs_c4 | Q2 | 3660 | 1.011 | [0.166, 1.893] | 7.53 (df=5, clusters=7075, n=24772) | raw=0.1841; Holm=1.0000 |
| next_dist_similarity | p4_vs_c4 | Q3 | 3760 | 0.798 | [-0.319, 1.933] | 7.53 (df=5, clusters=7075, n=24772) | raw=0.1841; Holm=1.0000 |
| next_dist_similarity | p4_vs_c4 | Q4 | 3564 | 1.010 | [-0.340, 2.317] | 7.53 (df=5, clusters=7075, n=24772) | raw=0.1841; Holm=1.0000 |
| next_dist_similarity | p4_vs_c4 | missing | 176 | 1.136 | [0.000, 3.049] | 7.53 (df=5, clusters=7075, n=24772) | raw=0.1841; Holm=1.0000 |
| next_dist_similarity | k13_vs_c4 | zero | 8985 | -0.434 | [-0.708, -0.152] | 25.3 (df=5, clusters=7075, n=24772) | raw=0.00012; Holm=0.0027 |
| next_dist_similarity | k13_vs_c4 | Q1 | 4627 | -0.432 | [-0.824, -0.086] | 25.3 (df=5, clusters=7075, n=24772) | raw=0.00012; Holm=0.0027 |
| next_dist_similarity | k13_vs_c4 | Q2 | 3660 | -1.230 | [-2.251, -0.232] | 25.3 (df=5, clusters=7075, n=24772) | raw=0.00012; Holm=0.0027 |
| next_dist_similarity | k13_vs_c4 | Q3 | 3760 | -1.968 | [-3.123, -0.911] | 25.3 (df=5, clusters=7075, n=24772) | raw=0.00012; Holm=0.0027 |
| next_dist_similarity | k13_vs_c4 | Q4 | 3564 | -1.880 | [-3.462, -0.499] | 25.3 (df=5, clusters=7075, n=24772) | raw=0.00012; Holm=0.0027 |
| next_dist_similarity | k13_vs_c4 | missing | 176 | 0.000 | [0.000, 0.000] | 25.3 (df=5, clusters=7075, n=24772) | raw=0.00012; Holm=0.0027 |
| transition_directionality | p4_vs_k13 | zero | 20918 | 0.980 | [0.639, 1.322] | 19.8 (df=4, clusters=7075, n=24772) | raw=0.00055; Holm=0.0110 |
| transition_directionality | p4_vs_k13 | Q1 | 1492 | 4.826 | [1.947, 7.719] | 19.8 (df=4, clusters=7075, n=24772) | raw=0.00055; Holm=0.0110 |
| transition_directionality | p4_vs_k13 | Q2 | 812 | 5.049 | [2.885, 7.311] | 19.8 (df=4, clusters=7075, n=24772) | raw=0.00055; Holm=0.0110 |
| transition_directionality | p4_vs_k13 | Q3 | 669 | 4.185 | [1.574, 7.542] | 19.8 (df=4, clusters=7075, n=24772) | raw=0.00055; Holm=0.0110 |
| transition_directionality | p4_vs_k13 | Q4 | 881 | 0.795 | [-1.996, 3.666] | 19.8 (df=4, clusters=7075, n=24772) | raw=0.00055; Holm=0.0110 |
| transition_directionality | p4_vs_c4 | zero | 20918 | 0.311 | [0.029, 0.612] | 6.27 (df=4, clusters=7075, n=24772) | raw=0.1797; Holm=1.0000 |
| transition_directionality | p4_vs_c4 | Q1 | 1492 | 2.413 | [0.134, 4.810] | 6.27 (df=4, clusters=7075, n=24772) | raw=0.1797; Holm=1.0000 |
| transition_directionality | p4_vs_c4 | Q2 | 812 | 2.094 | [0.000, 4.196] | 6.27 (df=4, clusters=7075, n=24772) | raw=0.1797; Holm=1.0000 |
| transition_directionality | p4_vs_c4 | Q3 | 669 | -0.747 | [-3.884, 1.933] | 6.27 (df=4, clusters=7075, n=24772) | raw=0.1797; Holm=1.0000 |
| transition_directionality | p4_vs_c4 | Q4 | 881 | -0.568 | [-2.873, 1.457] | 6.27 (df=4, clusters=7075, n=24772) | raw=0.1797; Holm=1.0000 |
| transition_directionality | k13_vs_c4 | zero | 20918 | -0.669 | [-0.981, -0.358] | 9.49 (df=4, clusters=7075, n=24772) | raw=0.0499; Holm=0.6990 |
| transition_directionality | k13_vs_c4 | Q1 | 1492 | -2.413 | [-5.130, 0.122] | 9.49 (df=4, clusters=7075, n=24772) | raw=0.0499; Holm=0.6990 |
| transition_directionality | k13_vs_c4 | Q2 | 812 | -2.956 | [-5.181, -0.684] | 9.49 (df=4, clusters=7075, n=24772) | raw=0.0499; Holm=0.6990 |
| transition_directionality | k13_vs_c4 | Q3 | 669 | -4.933 | [-9.221, -1.658] | 9.49 (df=4, clusters=7075, n=24772) | raw=0.0499; Holm=0.6990 |
| transition_directionality | k13_vs_c4 | Q4 | 881 | -1.362 | [-4.312, 0.800] | 9.49 (df=4, clusters=7075, n=24772) | raw=0.0499; Holm=0.6990 |

组均 CI 为固定种子 20261220 的 1000 次 `target_item` 聚类 bootstrap percentile 95% CI；整体 raw p 来自目标聚类稳健协方差 Wald 检验（自由度=组数−1）；Holm 校正覆盖 8×3=24 项。敏感性（包含低支持组）结果保存在 `results.json['main_interaction_tests'][*]['sensitivity_all_nonempty_groups']`。

## 表 S4：固定目标商品分析的覆盖率、可识别目标数与全部 24 个拟合摘要

| 特征 | 模体对 | 有效事件 | 可识别目标 | 事件覆盖率 | 有限特征覆盖率 | β (pp) | 95% CI (pp) | raw p | Holm p | 拟合摘要 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| semantic_cosine | p4_vs_k13 | 21949 | 4279 | 88.60% | 100.00% | 0.599 | [0.077, 1.120] | 0.0244 | 0.3660 | rank=4, dropped_controls=[], within_r2=0.0004394 |
| semantic_cosine | p4_vs_c4 | 21949 | 4279 | 88.60% | 100.00% | 0.220 | [-0.238, 0.678] | 0.3467 | 1.0000 | rank=4, dropped_controls=[], within_r2=9.981e-05 |
| semantic_cosine | k13_vs_c4 | 21949 | 4279 | 88.60% | 100.00% | -0.379 | [-0.886, 0.128] | 0.1426 | 1.0000 | rank=4, dropped_controls=[], within_r2=0.0002508 |
| category_distance | p4_vs_k13 | 19310 | 3555 | 77.95% | 92.02% | -0.306 | [-0.828, 0.216] | 0.2503 | 1.0000 | rank=4, dropped_controls=[], within_r2=0.0001433 |
| category_distance | p4_vs_c4 | 19310 | 3555 | 77.95% | 92.02% | 0.364 | [-0.113, 0.842] | 0.1346 | 1.0000 | rank=4, dropped_controls=[], within_r2=0.0002598 |
| category_distance | k13_vs_c4 | 19310 | 3555 | 77.95% | 92.02% | 0.671 | [0.233, 1.109] | 0.0027 | 0.0566 | rank=4, dropped_controls=[], within_r2=0.0007879 |
| brand_same | p4_vs_k13 | 8238 | 905 | 33.26% | 95.53% | 3.176 | [1.417, 4.936] | 0.00040 | 0.0088 | rank=4, dropped_controls=[], within_r2=0.001773 |
| brand_same | p4_vs_c4 | 8238 | 905 | 33.26% | 95.53% | 0.853 | [-0.752, 2.458] | 0.2976 | 1.0000 | rank=4, dropped_controls=[], within_r2=0.0002159 |
| brand_same | k13_vs_c4 | 8238 | 905 | 33.26% | 95.53% | -2.324 | [-3.939, -0.708] | 0.0048 | 0.0964 | rank=4, dropped_controls=[], within_r2=0.00105 |
| price_log_ratio | p4_vs_k13 | 15901 | 3066 | 64.19% | 73.11% | -0.575 | [-1.138, -0.012] | 0.0454 | 0.5902 | rank=4, dropped_controls=[], within_r2=0.0004218 |
| price_log_ratio | p4_vs_c4 | 15901 | 3066 | 64.19% | 73.11% | 0.051 | [-0.485, 0.588] | 0.8508 | 1.0000 | rank=4, dropped_controls=[], within_r2=2.323e-05 |
| price_log_ratio | k13_vs_c4 | 15901 | 3066 | 64.19% | 73.11% | 0.626 | [0.093, 1.160] | 0.0213 | 0.3416 | rank=4, dropped_controls=[], within_r2=0.0005611 |
| copurchase_lift | p4_vs_k13 | 14895 | 1881 | 60.13% | 100.00% | 1.113 | [0.546, 1.680] | 0.00012 | 0.0027 | rank=4, dropped_controls=[], within_r2=0.001337 |
| copurchase_lift | p4_vs_c4 | 14895 | 1881 | 60.13% | 100.00% | 0.071 | [-0.465, 0.606] | 0.7962 | 1.0000 | rank=4, dropped_controls=[], within_r2=4.159e-05 |
| copurchase_lift | k13_vs_c4 | 14895 | 1881 | 60.13% | 100.00% | -1.043 | [-1.552, -0.533] | 6.03e-05 | 0.0014 | rank=4, dropped_controls=[], within_r2=0.001384 |
| neighbor_jaccard | p4_vs_k13 | 21761 | 4209 | 87.85% | 100.00% | 0.710 | [-0.001, 1.420] | 0.0504 | 0.6043 | rank=4, dropped_controls=[], within_r2=0.0003197 |
| neighbor_jaccard | p4_vs_c4 | 21761 | 4209 | 87.85% | 100.00% | -0.221 | [-0.916, 0.474] | 0.5328 | 1.0000 | rank=4, dropped_controls=[], within_r2=7.043e-05 |
| neighbor_jaccard | k13_vs_c4 | 21761 | 4209 | 87.85% | 100.00% | -0.931 | [-1.706, -0.156] | 0.0186 | 0.3174 | rank=4, dropped_controls=[], within_r2=0.000665 |
| next_dist_similarity | p4_vs_k13 | 16548 | 2333 | 66.80% | 99.29% | 1.048 | [0.190, 1.906] | 0.0167 | 0.3174 | rank=4, dropped_controls=[], within_r2=0.0005657 |
| next_dist_similarity | p4_vs_c4 | 16548 | 2333 | 66.80% | 99.29% | 0.174 | [-0.619, 0.966] | 0.6674 | 1.0000 | rank=4, dropped_controls=[], within_r2=8.101e-05 |
| next_dist_similarity | k13_vs_c4 | 16548 | 2333 | 66.80% | 99.29% | -0.874 | [-1.593, -0.155] | 0.0172 | 0.3174 | rank=4, dropped_controls=[], within_r2=0.000516 |
| transition_directionality | p4_vs_k13 | 11030 | 1027 | 44.53% | 100.00% | 0.624 | [-0.275, 1.523] | 0.1736 | 1.0000 | rank=4, dropped_controls=[], within_r2=0.0001456 |
| transition_directionality | p4_vs_c4 | 11030 | 1027 | 44.53% | 100.00% | -0.382 | [-1.236, 0.472] | 0.3809 | 1.0000 | rank=4, dropped_controls=[], within_r2=7.585e-05 |
| transition_directionality | k13_vs_c4 | 11030 | 1027 | 44.53% | 100.00% | -1.006 | [-1.896, -0.116] | 0.0268 | 0.3751 | rank=4, dropped_controls=[], within_r2=0.0004391 |

固定目标控制：['log1p_source_item_user_popularity', 'test_history_length', 'log1p_source_transition_support']；目标商品 B 的固定效应对所有目标级变量（目标流行度/支持度等）吸收；识别目标要求：同一 B 内至少 2 个有效事件且特征方差 >1e-12（binary 要求同时出现 0/1）；D、特征与所有控制变量在目标内去均值。效应单位：连续特征为每 1 训练标准差（Lift 先 log1p），`brand_same` 为 same-vs-different；标准误按目标商品聚类稳健并做有限样本校正；95% CI 为正态近似。

## 表 S5：所有按冻结规则抽样的真实商品对案例（完整案例字段见 cases.json）

触发：{'rule': 'main Holm p < 0.05 OR fixed-target Holm p < 0.05', 'main_significant_count': 6, 'fixed_target_significant_count': 3, 'trigger_met': True}；抽样规则：For each significant feature x motif pair, in the main-analyzable supported groups select the highest-mean-D group and take the first two m-only events by global_row; select the lowest-mean-D group and take the first two n-only events by global_row. Fewer are reported if unavailable. Cases are descriptive only and do not label purchase motivation.

| 特征/模体对 | 类型 | 组 | global_row | A 最后历史商品 | B 真实目标 | A 类别 | B 类别 | 价格 A→B | 八特征原值 | 历史长度 | user | 目标事件数 | 七模型命中 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brand_same p4_vs_k13 | positive_m_only | 1 | 199 | 1767: NEEWER Adjustable Microphone Suspension Boom… | 26: Neewer NW(B-3) 6 inch Studio Microphone Mic … | Musical Instruments > Microphones & Acc… | Musical Instruments > Microphones & Acc… | 13.50 → 8.50 | semantic_cosine=0.85472; category_distance=0.25; brand_same=1; price_log_ratio=0.46262; copurchase_lift=30.052; neighbor_jaccard=0.32206; next_dist_similarity=0.081317; transition_directionality=0.021264 | 6 | 199 | 18 | TIGER=0 Full=0 P4=1 K13=0 C4=1 Unif=1 Task=0 |
| brand_same p4_vs_k13 | positive_m_only | 1 | 381 | 147: GLS Audio 20 Foot Guitar Instrument Cable - … | 146: GLS Audio 20 Foot Guitar Instrument Cable - … | Musical Instruments > Live Sound & Stag… | Musical Instruments > Live Sound & Stag… | 13.97 → 14.99 | semantic_cosine=0.99959; category_distance=0; brand_same=1; price_log_ratio=0.070471; copurchase_lift=18.344; neighbor_jaccard=0.17448; next_dist_similarity=0.025551; transition_directionality=0.0073984 | 8 | 381 | 23 | TIGER=0 Full=0 P4=1 K13=0 C4=0 Unif=0 Task=0 |
| brand_same p4_vs_k13 | negative_n_only | 0 | 213 | 2005: Casio SP-20 Upgraded Piano-Style Sustain Ped… | 33: LyxPro Balanced XLR Cable 3 ft Premium Serie… | Musical Instruments > Instrument Access… | Musical Instruments > Live Sound & Stag… | 2.01 → 11.99 | semantic_cosine=0.6731; category_distance=0.75; brand_same=0; price_log_ratio=1.7859; copurchase_lift=0; neighbor_jaccard=0.013105; next_dist_similarity=0.021036; transition_directionality=0 | 5 | 213 | 52 | TIGER=0 Full=0 P4=0 K13=1 C4=0 Unif=0 Task=0 |
| brand_same p4_vs_k13 | negative_n_only | 0 | 302 | 115: D'Addario Prelude Violin String Set, 1/4 Sca… | 2665: Super Sensitive Dark Violin Rosin | Musical Instruments > Instrument Access… | Musical Instruments > Instrument Access… | 16.99 → 2.99 | semantic_cosine=0.75739; category_distance=0.4; brand_same=0; price_log_ratio=1.7374; copurchase_lift=74.976; neighbor_jaccard=0.25554; next_dist_similarity=0.037594; transition_directionality=0.064716 | 9 | 302 | 7 | TIGER=0 Full=1 P4=0 K13=1 C4=0 Unif=1 Task=1 |
| copurchase_lift p4_vs_k13 | positive_m_only | Q3 | 238 | 2192: Big Softee Real Soft Leather Guitar Strap - … | 449: Fender Strap Blocks (2 Pair) | Musical Instruments > Instrument Access… | Musical Instruments > Instrument Access… | 4.00 → 2.99 | semantic_cosine=0.71757; category_distance=0; brand_same=0; price_log_ratio=0.29102; copurchase_lift=81.487; neighbor_jaccard=0.0086546; next_dist_similarity=7.7716e-16; transition_directionality=0 | 20 | 238 | 21 | TIGER=0 Full=0 P4=1 K13=0 C4=0 Unif=0 Task=1 |
| copurchase_lift p4_vs_k13 | positive_m_only | Q3 | 584 | 303: Evans EMAD2 Clear Bass Drum Head, 20 Inch | 1516: Evans EQ Pad Bass Drum Damper | Musical Instruments > Drums & Percussio… | Musical Instruments > Instrument Access… | 36.95 → 17.95 | semantic_cosine=0.94236; category_distance=0.75; brand_same=1; price_log_ratio=0.72198; copurchase_lift=32.055; neighbor_jaccard=0.2027; next_dist_similarity=0.035665; transition_directionality=0 | 6 | 584 | 11 | TIGER=1 Full=1 P4=1 K13=0 C4=1 Unif=0 Task=1 |
| copurchase_lift p4_vs_k13 | negative_n_only | zero | 213 | 2005: Casio SP-20 Upgraded Piano-Style Sustain Ped… | 33: LyxPro Balanced XLR Cable 3 ft Premium Serie… | Musical Instruments > Instrument Access… | Musical Instruments > Live Sound & Stag… | 2.01 → 11.99 | semantic_cosine=0.6731; category_distance=0.75; brand_same=0; price_log_ratio=1.7859; copurchase_lift=0; neighbor_jaccard=0.013105; next_dist_similarity=0.021036; transition_directionality=0 | 5 | 213 | 52 | TIGER=0 Full=0 P4=0 K13=1 C4=0 Unif=0 Task=0 |
| copurchase_lift p4_vs_k13 | negative_n_only | zero | 577 | 3958: Kala Satin Mahogany Soprano Ukulele with Whi… | 3209: Portable Folding Ukulele Stand by Hola! Musi… | Musical Instruments > Ukuleles, Mandoli… | Musical Instruments > Instrument Access… | 14.99 → 12.95 | semantic_cosine=0.6666; category_distance=0.71429; brand_same=0; price_log_ratio=0.14629; copurchase_lift=0; neighbor_jaccard=0.031496; next_dist_similarity=0; transition_directionality=0 | 5 | 577 | 9 | TIGER=1 Full=1 P4=0 K13=1 C4=1 Unif=1 Task=1 |
| copurchase_lift k13_vs_c4 | positive_m_only | zero | 197 | 1640: YMC Tint Bridge Pin+String Winder Plus Nut S… | 711: D'Addario Assorted Pearl Celluloid Guitar Pi… | Musical Instruments > Instrument Access… | Musical Instruments > Instrument Access… | 4.90 → 3.70 | semantic_cosine=0.69708; category_distance=0.4; brand_same=0; price_log_ratio=0.2809; copurchase_lift=0; neighbor_jaccard=0.037603; next_dist_similarity=0.01808; transition_directionality=0 | 4 | 197 | 67 | TIGER=1 Full=1 P4=1 K13=1 C4=0 Unif=1 Task=1 |
| copurchase_lift k13_vs_c4 | positive_m_only | zero | 213 | 2005: Casio SP-20 Upgraded Piano-Style Sustain Ped… | 33: LyxPro Balanced XLR Cable 3 ft Premium Serie… | Musical Instruments > Instrument Access… | Musical Instruments > Live Sound & Stag… | 2.01 → 11.99 | semantic_cosine=0.6731; category_distance=0.75; brand_same=0; price_log_ratio=1.7859; copurchase_lift=0; neighbor_jaccard=0.013105; next_dist_similarity=0.021036; transition_directionality=0 | 5 | 213 | 52 | TIGER=0 Full=0 P4=0 K13=1 C4=0 Unif=0 Task=0 |
| copurchase_lift k13_vs_c4 | negative_n_only | Q3 | 559 | 1770: Froggys Fog - 1 Quart (32 Oz.) Organic Fog J… | 3895: Chauvet Lighting Chauvet DJ 700 Hurricane Fo… | Musical Instruments > Live Sound & Stag… | Musical Instruments > Live Sound & Stag… | 10.99 → 33.99 | semantic_cosine=0.78242; category_distance=0; brand_same=0; price_log_ratio=1.1291; copurchase_lift=87.755; neighbor_jaccard=0.15826; next_dist_similarity=0.033311; transition_directionality=0.010972 | 14 | 559 | 14 | TIGER=1 Full=0 P4=0 K13=0 C4=1 Unif=0 Task=1 |
| copurchase_lift k13_vs_c4 | negative_n_only | Q3 | 584 | 303: Evans EMAD2 Clear Bass Drum Head, 20 Inch | 1516: Evans EQ Pad Bass Drum Damper | Musical Instruments > Drums & Percussio… | Musical Instruments > Instrument Access… | 36.95 → 17.95 | semantic_cosine=0.94236; category_distance=0.75; brand_same=1; price_log_ratio=0.72198; copurchase_lift=32.055; neighbor_jaccard=0.2027; next_dist_similarity=0.035665; transition_directionality=0 | 6 | 584 | 11 | TIGER=1 Full=1 P4=1 K13=0 C4=1 Unif=0 Task=1 |
| neighbor_jaccard p4_vs_k13 | positive_m_only | Q4 | 199 | 1767: NEEWER Adjustable Microphone Suspension Boom… | 26: Neewer NW(B-3) 6 inch Studio Microphone Mic … | Musical Instruments > Microphones & Acc… | Musical Instruments > Microphones & Acc… | 13.50 → 8.50 | semantic_cosine=0.85472; category_distance=0.25; brand_same=1; price_log_ratio=0.46262; copurchase_lift=30.052; neighbor_jaccard=0.32206; next_dist_similarity=0.081317; transition_directionality=0.021264 | 6 | 199 | 18 | TIGER=0 Full=0 P4=1 K13=0 C4=1 Unif=1 Task=0 |
| neighbor_jaccard p4_vs_k13 | positive_m_only | Q4 | 244 | 40: VOX AP2MT amPlug 2 Metal Guitar/Bass Headpho… | 1402: Donner Dt-1 Chromatic Guitar Tuner Pedal Tru… | Musical Instruments > Amplifiers & Effe… | Musical Instruments > Amplifiers & Effe… | 7.99 → 1.96 | semantic_cosine=0.61441; category_distance=0.63636; brand_same=0; price_log_ratio=1.4052; copurchase_lift=2.0873; neighbor_jaccard=0.18326; next_dist_similarity=0.042048; transition_directionality=0.0093458 | 33 | 244 | 23 | TIGER=0 Full=0 P4=1 K13=0 C4=1 Unif=1 Task=1 |
| neighbor_jaccard p4_vs_k13 | negative_n_only | zero | 14702 | 8863: Electro-Voice N/D468 Supercardioid Dynamic I… | 7967: D&rsquo;Addario Woodwinds Mitchell Lurie Bb … | Musical Instruments > Microphones & Acc… | Musical Instruments > Instrument Access… | 缺失 → 18.14 | semantic_cosine=0.56156; category_distance=0.8; brand_same=0; price_log_ratio=NaN; copurchase_lift=0; neighbor_jaccard=0; next_dist_similarity=0; transition_directionality=0 | 4 | 14702 | 5 | TIGER=0 Full=0 P4=0 K13=1 C4=0 Unif=0 Task=0 |
| neighbor_jaccard p4_vs_k13 | negative_n_only | zero | 15594 | 8846: 12 Hole Ocarina From the Legend of Zelda By … | 6192: Freezin Fog Outdoor Low Lying Ground Fog Jui… | Musical Instruments > Wind & Woodwind I… | Musical Instruments > Live Sound & Stag… | 缺失 → 29.99 | semantic_cosine=0.74563; category_distance=0.75; brand_same=0; price_log_ratio=NaN; copurchase_lift=0; neighbor_jaccard=0; next_dist_similarity=1.1102e-16; transition_directionality=0 | 4 | 15594 | 2 | TIGER=0 Full=1 P4=0 K13=1 C4=1 Unif=0 Task=1 |
| next_dist_similarity p4_vs_k13 | positive_m_only | Q4 | 70 | 656: Dunlop 273 Blues Bottle Slide, Clear, Regula… | 257: Fender 351 Shape Classic Picks (12 Pack) for… | Musical Instruments > Instrument Access… | Musical Instruments > Instrument Access… | 0.91 → 3.89 | semantic_cosine=0.61354; category_distance=0.33333; brand_same=0; price_log_ratio=1.4527; copurchase_lift=3.1183; neighbor_jaccard=0.08435; next_dist_similarity=0.0468; transition_directionality=0 | 4 | 70 | 44 | TIGER=0 Full=0 P4=1 K13=0 C4=0 Unif=0 Task=0 |
| next_dist_similarity p4_vs_k13 | positive_m_only | Q4 | 199 | 1767: NEEWER Adjustable Microphone Suspension Boom… | 26: Neewer NW(B-3) 6 inch Studio Microphone Mic … | Musical Instruments > Microphones & Acc… | Musical Instruments > Microphones & Acc… | 13.50 → 8.50 | semantic_cosine=0.85472; category_distance=0.25; brand_same=1; price_log_ratio=0.46262; copurchase_lift=30.052; neighbor_jaccard=0.32206; next_dist_similarity=0.081317; transition_directionality=0.021264 | 6 | 199 | 18 | TIGER=0 Full=0 P4=1 K13=0 C4=1 Unif=1 Task=0 |
| next_dist_similarity p4_vs_k13 | negative_n_only | Q1 | 3837 | 6950: Kala Makala Waterman Glow in the Dark Aqua B… | 2393: Kala 4-String Ukulele, Light Mahogany Stain,… | Musical Instruments > Ukuleles, Mandoli… | Musical Instruments > Ukuleles, Mandoli… | 7.99 → 17.84 | semantic_cosine=0.79827; category_distance=0; brand_same=1; price_log_ratio=0.80325; copurchase_lift=0; neighbor_jaccard=0.0099338; next_dist_similarity=4.4409e-16; transition_directionality=0 | 8 | 3837 | 9 | TIGER=1 Full=0 P4=0 K13=1 C4=1 Unif=0 Task=1 |
| next_dist_similarity p4_vs_k13 | negative_n_only | Q1 | 4073 | 5611: Singular Sound BeatBuddy Dual Momentary Foot… | 1402: Donner Dt-1 Chromatic Guitar Tuner Pedal Tru… | Musical Instruments > Instrument Access… | Musical Instruments > Amplifiers & Effe… | 缺失 → 1.96 | semantic_cosine=0.61061; category_distance=0.77778; brand_same=0; price_log_ratio=NaN; copurchase_lift=0; neighbor_jaccard=0.0966; next_dist_similarity=5.5511e-16; transition_directionality=0 | 7 | 4073 | 23 | TIGER=0 Full=1 P4=0 K13=1 C4=1 Unif=1 Task=0 |
| next_dist_similarity k13_vs_c4 | negative_n_only | Q3 | 244 | 40: VOX AP2MT amPlug 2 Metal Guitar/Bass Headpho… | 1402: Donner Dt-1 Chromatic Guitar Tuner Pedal Tru… | Musical Instruments > Amplifiers & Effe… | Musical Instruments > Amplifiers & Effe… | 7.99 → 1.96 | semantic_cosine=0.61441; category_distance=0.63636; brand_same=0; price_log_ratio=1.4052; copurchase_lift=2.0873; neighbor_jaccard=0.18326; next_dist_similarity=0.042048; transition_directionality=0.0093458 | 33 | 244 | 23 | TIGER=0 Full=0 P4=1 K13=0 C4=1 Unif=1 Task=1 |
| next_dist_similarity k13_vs_c4 | negative_n_only | Q3 | 253 | 2276: Piano Stickers for 49/61/ 76/88 Key Keyboard… | 460: M-Audio SP-2 \| Universal Sustain Pedal with… | Musical Instruments > Instrument Access… | Musical Instruments > Instrument Access… | 7.95 → 19.00 | semantic_cosine=0.8321; category_distance=0.14286; brand_same=0; price_log_ratio=0.87127; copurchase_lift=6.8583; neighbor_jaccard=0.026275; next_dist_similarity=0.022802; transition_directionality=0 | 5 | 253 | 70 | TIGER=0 Full=0 P4=0 K13=0 C4=1 Unif=0 Task=1 |
| transition_directionality p4_vs_k13 | positive_m_only | Q2 | 199 | 1767: NEEWER Adjustable Microphone Suspension Boom… | 26: Neewer NW(B-3) 6 inch Studio Microphone Mic … | Musical Instruments > Microphones & Acc… | Musical Instruments > Microphones & Acc… | 13.50 → 8.50 | semantic_cosine=0.85472; category_distance=0.25; brand_same=1; price_log_ratio=0.46262; copurchase_lift=30.052; neighbor_jaccard=0.32206; next_dist_similarity=0.081317; transition_directionality=0.021264 | 6 | 199 | 18 | TIGER=0 Full=0 P4=1 K13=0 C4=1 Unif=1 Task=0 |
| transition_directionality p4_vs_k13 | positive_m_only | Q2 | 1124 | 3013: Gibraltar SC-19B Short Flanged Cymbal Sleeve… | 3460: PDP By DW 700 Series Boom Cymbal Stand | 缺失 | Musical Instruments > Instrument Access… | 0.91 → 缺失 | semantic_cosine=0.59247; category_distance=NaN; brand_same=0; price_log_ratio=NaN; copurchase_lift=29.972; neighbor_jaccard=0.13056; next_dist_similarity=0.015; transition_directionality=0.022222 | 6 | 1124 | 13 | TIGER=1 Full=1 P4=1 K13=0 C4=1 Unif=0 Task=0 |
| transition_directionality p4_vs_k13 | negative_n_only | Q4 | 127 | 1039: Planet Waves Classic Series Instrument Cable… | 1041: Planet Waves Classic Series Instrument Cable… | Musical Instruments > Live Sound &amp; … | Musical Instruments > Live Sound &amp; … | 9.99 → 12.60 | semantic_cosine=0.77201; category_distance=0; brand_same=1; price_log_ratio=0.23211; copurchase_lift=123.66; neighbor_jaccard=0.94643; next_dist_similarity=0.042002; transition_directionality=0.18397 | 8 | 127 | 10 | TIGER=0 Full=0 P4=0 K13=1 C4=1 Unif=0 Task=1 |
| transition_directionality p4_vs_k13 | negative_n_only | Q4 | 1975 | 7209: 缺失 | 320: Samson 2 x MK10 Lightweight Boom Mic Stand #… | 缺失 | Musical Instruments > Microphones & Acc… | 缺失 → 33.98 | semantic_cosine=0.50178; category_distance=NaN; brand_same=NaN; price_log_ratio=NaN; copurchase_lift=40.878; neighbor_jaccard=0.0069832; next_dist_similarity=1.1102e-15; transition_directionality=0.33333 | 6 | 1975 | 38 | TIGER=0 Full=0 P4=0 K13=1 C4=1 Unif=0 Task=0 |

案例是描述性真实事件，不能从单个案例推断购买动机；完整 `history` 列表、`history` 原始序列与所有字段保存在 `cases.json`。

## 表 S6：输入 SHA-256 与对齐/重复/未见/支持度审计

| 输入 | SHA-256 |
| --- | --- |
| train_parquet | 813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790 |
| test_parquet | d878decb22c1d289a197575f0c87c0ace11ba4dbcd90a5128a4c177e32c3d557 |
| embedding | 9203455102bb827891dd201add6c4fc6e479beadae4e9e055e6060befbf90a4b |
| attributes | 00fe09973ffe12e787566050a2fdad2dc8ef0fc6dc257e0d2ef09ae9ce6fd67d |
| raw_meta | 8e3f0dbe4c6c1aa5b32d350aa26072232beb6160ff3c5dadb44bca2c473a8b41 |
| official_results | d1f99e80c6e63a87b31120f00dd22d3da5275e4e79b86efd93e572519f4af32d |
| per_sample:tiger | df2e727de5bcb3af9da90c6d10919ed06f7cd962799b17d547c0bc1c3e9ed163 |
| per_sample:full_graph | 287595434d545643d4dedc6e5b1281d57f018d8c11994a1bfa5f54f1b415cccc |
| per_sample:p4 | 3fdec2aecf98480e3f5e5f2d2b77c6ca1318c7ee21bbbbb54f79dc61b383a835 |
| per_sample:k13 | eaf11f01fd05c0c8e37a8dad8fcd88e3de110cfef0c050314b8af89842d63950 |
| per_sample:c4 | 60632074a645eb00cc07fef524aca15df9b6217e10649c3087af1f8a94c9eb69 |
| per_sample:uniform_fusion | 360f6bbfda89fdb6fe1cde38c9e3b10292c20b758d1a0c01368f38b787489237 |
| per_sample:task_fusion | d0d2f5dc5b3845e6899d167d567e03553a09fc0d566b76aeec7f39990f28db52 |

| 模型 | NPZ 文件 | 命中选择总数 |
| --- | --- | --- |
| tiger | results/research/rq2_full_pipeline/per_sample/tiger_top10_hits.npz | 2345 |
| full_graph | results/research/rq2_full_pipeline/per_sample/full_graph_top10_hits.npz | 2469 |
| p4 | results/research/rq2_full_pipeline/per_sample/p4_top10_hits.npz | 2558 |
| k13 | results/research/rq2_full_pipeline/per_sample/k13_top10_hits.npz | 2205 |
| c4 | results/research/rq2_full_pipeline/per_sample/c4_top10_hits.npz | 2450 |
| uniform_fusion | results/research/rq2_full_pipeline/per_sample/uniform_fusion_top10_hits.npz | 2459 |
| task_fusion | results/research/rq2_full_pipeline/per_sample/task_fusion_top10_hits.npz | 2579 |

支持度分位数（测试事件）：

| 支持度 | n | min | q25 | median | q75 | max | zeros |
| --- | --- | --- | --- | --- | --- | --- | --- |
| source_transition_support | 24772 | 0.0 | 8.0 | 24.0 | 77.0 | 1210.0 | 61 |
| target_transition_support | 24772 | 0.0 | 7.0 | 20.0 | 62.0 | 1277.0 | 93 |
| source_item_user_support | 24772 | 0.0 | 9.0 | 28.0 | 90.0 | 1458.0 | 17 |
| target_item_user_support | 24772 | 0.0 | 8.0 | 24.0 | 76.0 | 1458.0 | 35 |

