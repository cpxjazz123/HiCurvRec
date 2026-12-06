# Issue #751 contract — K_geo v5 + stable SVD

- Start `graphcoord/TIGER_2018_graphwedge_rq`; candidate `TIGER_2018_graphwedge_geokernel_v5_rq`; `model/*.py` byte-identical.
- Diagnostics: layout identical (1024/rank, 4 ranks, global 4096). Top-12 singular gaps include `0.00909` relative; principal cosine min `0.8137`, median `0.9955` between v4 and #579 SVD subspaces. Symmetrised kernel edge diff max `4.8797`, mean `0.3068` because motif multiplicities amplify the small directed-weight difference.
- v5 target: same v4 rank-amplitude kernel and map; `graphcoord.truncated_svd` computes a `2×rank` margin, groups singular values with relative gap `< 0.01`, canonicalises each group by diagonalising `U_g^T diag(1+0.5 sin(2πi/n)) U_g`, applies the largest-abs-positive sign rule, then truncates to 32. Isolated singular vectors are untouched.
- Zero curvature still returns 1; no double-kernel product, no `+1` head, no motif branch.
- Target `0c2e6309…`; 9,913 valid.
- Stage2 four ranks/1000; Stage3 clean MCP 1024/rank global 4096, 150 epochs, beam 20; threshold >2,479, target 2,610.
