# ARTIFACT_CHECKLIST_V23 — Artifact Evaluation checklist

Generated from repo SHA `5d688441124d334641e635768f2aca7cf4d0dd98`: **287 files**, **3,028,086 bytes**. Every entry was hashed from the worktree at that SHA; `test_artifact_checklist.py` re-verifies existence, non-emptiness, size and SHA-256.

## Summary

| component | files | bytes |
|---|---:|---:|
| `motif_trees` — K_geo v23 five-motif final code trees (wedge v22, m4 v20, m3 v23, recip v23, ffl v23) | 109 | 846,665 |
| `issue855` — shared-operator verification (issue855) | 14 | 53,760 |
| `issue857` — final data package (issue857) | 14 | 61,450 |
| `issue858` — LaTeX four tables (issue858) | 13 | 32,656 |
| `issue859` — paper section draft and final audit index (issue859) | 11 | 38,837 |
| `issue860` — reproduction guide (issue860) | 9 | 16,116 |
| `issue861` — three-stage calibration audit (issue861) | 14 | 46,027 |
| `issue863` — 29-item complete refutations (issue863) | 11 | 44,651 |
| `issue865` — overhead and zero-inference-parameter tables (issue865) | 14 | 29,542 |
| `issue868` — 60-reference provenance (issue868) | 11 | 79,533 |
| `issue869` — 27-row external comparison (issue869) | 12 | 61,024 |
| `issue870` — complete appendix document source (issue870) | 12 | 379,612 |
| `issue872` — plot data and executive summary (issue872) | 12 | 37,847 |
| `issue873` — four figures PDF+PNG, captions (issue873) | 19 | 462,765 |
| `issue875` — six-page paper with figures (issue875) | 12 | 837,601 |

## Per-component manifest

### motif_trees — K_geo v23 five-motif final code trees (wedge v22, m4 v20, m3 v23, recip v23, ffl v23)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/curvdiff_mixed.py` | 18255 | `257b0959e3673efa4c131f4695d8bf22cbfb101a5cae4b64313f39976dc9936b` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/geokernel_v22_wedge.py` | 16210 | `3b6b8908b70dada1946a54405477d7ecb6e81063cfedf980cf6cde7633083d87` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/graphcoord.py` | 15047 | `9e307518767a00c324fe4bb1b658054024d1c53a92e91dbd2ccb02971de09da5` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/graphcoord_reference.py` | 2477 | `d54ac147f30fd44a335bc8a3abae3be8da112d81563ce44eee62956d6b4c3608` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/graphwedge.py` | 8960 | `c88d1f236ecf85c07b28f5d4cd3425d11cdd6f5c59e0f41e291557b75bdbf9db` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/model/__init__.py` | 236 | `a6360fa82aa5c24152e81c6d3dc3d6d4499a3311f6d7ae6d2f871b2d88a84aa4` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/model/layers.py` | 12172 | `54b474eed8f2898fed82683b64012298746a7863cb5620642002849cd2564b4c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/model/model.py` | 2137 | `34a61543058c7e404105b51e945a1a452ce6b0fb816d735b0bc251d3d1f82937` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/model/utils.py` | 13535 | `a471b26da34ab30372f2cb2cc7baf05a6747be8830db4f178eac3b228364623c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/scripts/ddp_smoke.py` | 1939 | `364fc16822519820352467637cc732bf32af847b1840ce896fa4865974a61951` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/scripts/grad_check.py` | 7884 | `727ba602076ec9d15b27af898e3a8fc8c2f87e18789c918ff8ed494c4b482664` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/target_identity.json` | 2187 | `2e0b7be71625704da5affadccc2833b2fb1bfc6c2bdae773620c39117228ad7c` | data |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/tests/test_geokernel_v22_wedge.py` | 11379 | `5d7c8753773d782b6b689ac610fafcf044343064bcc72f8a551e58f475f9a552` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/tests/test_graphcoord_grad.py` | 4533 | `074a2cd351ad13359b7d000e844a7fd6906a71dc0a8d366f06ddcfb1fbd65c4f` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/tests/test_graphcoord_known.py` | 4985 | `c89b43f3fb8d30cdd225b68a7269e3fab67d7655b1fa999ecc66aaacecc01168` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/tests/test_graphcoord_mutation.py` | 3787 | `bdcba807ca7484acbd30bd86cbbe713b47ecdba98c98fd889f16363a8208e679` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/tests/test_graphwedge.py` | 5334 | `5c73e59b12450d192eabc6552c8290a990768be9bf03f452ec02e367afc1f26d` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/tests/test_reference.py` | 2405 | `ba89e62a095d9583c9d897536e2fbd7d8b5958c2e72b4264398c86e501d1e170` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/tests/test_stable_svd.py` | 934 | `88f9312a42d5cf759faaedc2e0c0c25eecf3dc920a50b4985e31d817482142a3` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/tests/test_trainer_wiring.py` | 1218 | `5eec0bdac157a4852254258bd45ad301ecb52caba9d9056f929e7d5178abc110` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/train_rqvae.py` | 31831 | `a610ca65408ec7b5fa603bd716bc810e83b9b0b49b495b58c1197ee730e20f86` | code |
| `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/zero_diag.py` | 2510 | `7bced25e8bb999f1b89dbf8f6ebaa4f082bcc7478ccd370ced36edd2ed3535c3` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/curvdiff_m4.py` | 17625 | `2f6c86d58c0015210ad32d4240345e4c59fe90275820b6a24bb63006b344838b` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/geokernel_v20_m4.py` | 15489 | `36c8eae71998043a01436d618f3b0ac85c92ede341d51507101b5b8f697bb37d` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/graphcoord.py` | 15037 | `6d8e8e0a6f486e3143274cfca504768083d00f09dd8dcd40a0a28f781ff0f23d` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/graphcoord_reference.py` | 2477 | `d54ac147f30fd44a335bc8a3abae3be8da112d81563ce44eee62956d6b4c3608` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/graphm4.py` | 5037 | `01c86c38915304646ba6f0c9f6cf0df6f2f1bd7f471becd10e66041630b6e2f7` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/graphm4_reference.py` | 1353 | `11282d4dbc7d2778cd9b5b397bf835b1c14d5bad19bccaf28ad074ceaaf30f6a` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/model/__init__.py` | 236 | `a6360fa82aa5c24152e81c6d3dc3d6d4499a3311f6d7ae6d2f871b2d88a84aa4` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/model/layers.py` | 12172 | `54b474eed8f2898fed82683b64012298746a7863cb5620642002849cd2564b4c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/model/model.py` | 2137 | `34a61543058c7e404105b51e945a1a452ce6b0fb816d735b0bc251d3d1f82937` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/model/utils.py` | 13535 | `a471b26da34ab30372f2cb2cc7baf05a6747be8830db4f178eac3b228364623c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/scripts/ddp_smoke.py` | 1933 | `9a52af6c47f311f8696ba32087e00fd885c89d7b70d2d4479fb8d9fbb55204c1` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/scripts/grad_check.py` | 7884 | `727ba602076ec9d15b27af898e3a8fc8c2f87e18789c918ff8ed494c4b482664` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/target_identity.json` | 2184 | `57030b41e1e31d12a961fd4390beba4835f6bcd7f833f4173b9e4c3eb1e7d84d` | data |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/tests/test_geokernel_v20_m4.py` | 10087 | `7e8d38b1bb83ed2a2303d66d3a5628201f41fd2897f23c881e45c68dec52dfd8` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/tests/test_graphcoord_grad.py` | 4533 | `074a2cd351ad13359b7d000e844a7fd6906a71dc0a8d366f06ddcfb1fbd65c4f` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/tests/test_graphcoord_known.py` | 4985 | `c89b43f3fb8d30cdd225b68a7269e3fab67d7655b1fa999ecc66aaacecc01168` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/tests/test_graphcoord_mutation.py` | 3787 | `bdcba807ca7484acbd30bd86cbbe713b47ecdba98c98fd889f16363a8208e679` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/tests/test_graphm4.py` | 5735 | `a346a501ba997a271cfe16a79bd6d6970bc9228f6c6aaa183c4a541ea123b598` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/tests/test_reference.py` | 2405 | `ba89e62a095d9583c9d897536e2fbd7d8b5958c2e72b4264398c86e501d1e170` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/tests/test_stable_svd.py` | 934 | `88f9312a42d5cf759faaedc2e0c0c25eecf3dc920a50b4985e31d817482142a3` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/tests/test_trainer_wiring.py` | 1218 | `5eec0bdac157a4852254258bd45ad301ecb52caba9d9056f929e7d5178abc110` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/train_rqvae.py` | 32037 | `09d63aba35f2589ab2bec9696dc7a1834b158962103e615e524fd11811f6aacf` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/zero_diag.py` | 2510 | `7bced25e8bb999f1b89dbf8f6ebaa4f082bcc7478ccd370ced36edd2ed3535c3` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/curvdiff_m3.py` | 25756 | `1b215a18118214abc4e0d1783cef2ab507340006b1d0278e9e1d1728cc15c420` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/geokernel_v23_m3.py` | 16759 | `53ea27f9e3fd174a80024fc2553f242bd5217e28537933cee83087d4e86c59e5` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/graphcoord.py` | 15043 | `4fc2cfa9f773fa51acc1da88790265c89ad5de7eea24de2cfa079c50cbd97d2d` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/graphcoord_reference.py` | 2477 | `d54ac147f30fd44a335bc8a3abae3be8da112d81563ce44eee62956d6b4c3608` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/graphm3.py` | 4431 | `b4db720174d18ed033f31e7e8a7e15f441e130115578dafb4aeea905c82fdae5` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/graphm3_reference.py` | 1675 | `0b79bfdec7928acc013f52e8c077d3218fb57e659f91ef69d9e459a01143fbd0` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/model/__init__.py` | 236 | `a6360fa82aa5c24152e81c6d3dc3d6d4499a3311f6d7ae6d2f871b2d88a84aa4` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/model/layers.py` | 12172 | `54b474eed8f2898fed82683b64012298746a7863cb5620642002849cd2564b4c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/model/model.py` | 2137 | `34a61543058c7e404105b51e945a1a452ce6b0fb816d735b0bc251d3d1f82937` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/model/utils.py` | 13535 | `a471b26da34ab30372f2cb2cc7baf05a6747be8830db4f178eac3b228364623c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/scripts/ddp_smoke.py` | 1926 | `6d536881c3a27db01216f1a71479027cb80072cc9650c78540373ea1158c2286` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/scripts/grad_check.py` | 7884 | `727ba602076ec9d15b27af898e3a8fc8c2f87e18789c918ff8ed494c4b482664` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/target_identity.json` | 2237 | `879ddf41007f9c175e4ffbe08b8ac8fae372c820efce372dcd27ffddcf516513` | data |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/tests/test_geokernel_v23_m3.py` | 9320 | `73feb0ae12c90e68457e63732d5fc44236f3ec7b247129a34c42c36e3cbf267f` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/tests/test_graphcoord_grad.py` | 4533 | `074a2cd351ad13359b7d000e844a7fd6906a71dc0a8d366f06ddcfb1fbd65c4f` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/tests/test_graphcoord_known.py` | 4985 | `c89b43f3fb8d30cdd225b68a7269e3fab67d7655b1fa999ecc66aaacecc01168` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/tests/test_graphcoord_mutation.py` | 3787 | `bdcba807ca7484acbd30bd86cbbe713b47ecdba98c98fd889f16363a8208e679` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/tests/test_graphm3.py` | 8000 | `1eaf614abed433a8f4a494ac819db65717645d231dcdc4cca5108fb6d9013e25` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/tests/test_reference.py` | 2405 | `ba89e62a095d9583c9d897536e2fbd7d8b5958c2e72b4264398c86e501d1e170` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/tests/test_trainer_wiring.py` | 1218 | `5eec0bdac157a4852254258bd45ad301ecb52caba9d9056f929e7d5178abc110` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/train_rqvae.py` | 31991 | `dc3b7b651fcc12724ee81bd11c9b36c8532797f22002b8fad6cd5e6fdf19c2e9` | code |
| `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/zero_diag.py` | 2510 | `7bced25e8bb999f1b89dbf8f6ebaa4f082bcc7478ccd370ced36edd2ed3535c3` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/curvdiff_mixed.py` | 18255 | `640e7facadbac0e0b9f7d27c9d1568feff31452e388b2836e89eafc3080082fb` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/geokernel_v23_recip.py` | 16792 | `e229e1e569cd2a630cb663030e3e0968712241146f0dd5588980c812f794977c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/graphcoord.py` | 15043 | `4fc2cfa9f773fa51acc1da88790265c89ad5de7eea24de2cfa079c50cbd97d2d` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/graphcoord_reference.py` | 2477 | `d54ac147f30fd44a335bc8a3abae3be8da112d81563ce44eee62956d6b4c3608` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/graphrecip.py` | 8259 | `b1b539d802ee9ac10e6e2615566e5a5abcc46b14e8160613aa360790a20621ad` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/model/__init__.py` | 236 | `a6360fa82aa5c24152e81c6d3dc3d6d4499a3311f6d7ae6d2f871b2d88a84aa4` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/model/layers.py` | 12172 | `54b474eed8f2898fed82683b64012298746a7863cb5620642002849cd2564b4c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/model/model.py` | 2137 | `34a61543058c7e404105b51e945a1a452ce6b0fb816d735b0bc251d3d1f82937` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/model/utils.py` | 13535 | `a471b26da34ab30372f2cb2cc7baf05a6747be8830db4f178eac3b228364623c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/scripts/ddp_smoke.py` | 1936 | `81baf29889c80ae1acd973384f1849c6f48bcd556455d9052b9fec1b4c82d4ee` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/scripts/grad_check.py` | 7884 | `727ba602076ec9d15b27af898e3a8fc8c2f87e18789c918ff8ed494c4b482664` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/target_identity.json` | 2279 | `d86a882b45f1cf7d5384474db36b8a75eca9e09020174f7d71a5f3787dc91ec7` | data |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/tests/test_geokernel_v23_recip.py` | 7732 | `8d59d901306e279d08e7a71f0d8f6248ae5e975fe00d25ba7c1cb8a172ba0db4` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/tests/test_graphcoord_grad.py` | 4533 | `074a2cd351ad13359b7d000e844a7fd6906a71dc0a8d366f06ddcfb1fbd65c4f` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/tests/test_graphcoord_known.py` | 4985 | `c89b43f3fb8d30cdd225b68a7269e3fab67d7655b1fa999ecc66aaacecc01168` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/tests/test_graphcoord_mutation.py` | 3787 | `bdcba807ca7484acbd30bd86cbbe713b47ecdba98c98fd889f16363a8208e679` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/tests/test_graphrecip.py` | 4575 | `ea5a79666a13a2178b0f577648c98730fd6c512692a45445ffe0a3102800d470` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/tests/test_reference.py` | 2405 | `ba89e62a095d9583c9d897536e2fbd7d8b5958c2e72b4264398c86e501d1e170` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/tests/test_trainer_wiring.py` | 1218 | `5eec0bdac157a4852254258bd45ad301ecb52caba9d9056f929e7d5178abc110` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/train_rqvae.py` | 32072 | `a568991dca507db468c27ba62154ac58db9e2f9e2d77f747341c2867e2801e4d` | code |
| `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/zero_diag.py` | 2510 | `7bced25e8bb999f1b89dbf8f6ebaa4f082bcc7478ccd370ced36edd2ed3535c3` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/curvdiff_ffl.py` | 17632 | `2532fb4b88181dd523b82109145226ee02a375e36ce16c767bbe94cf2ffc3f37` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/geokernel_v23_ffl.py` | 19064 | `524e3af30bbb3eb6c68574402acb21b106f02d7240cc76fcb7abeb4c23f7a7f6` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/graphcoord.py` | 15042 | `54f633e467afaaa1339d9898fb0fabb3e9f4c4d1f296122ded45bb9681c09d10` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/graphcoord_reference.py` | 2477 | `d54ac147f30fd44a335bc8a3abae3be8da112d81563ce44eee62956d6b4c3608` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/graphffl.py` | 8277 | `e9df67f363ee54837b29017e69096d1db2da465cb7a76cd2b68a4b859ac4c019` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/model/__init__.py` | 236 | `a6360fa82aa5c24152e81c6d3dc3d6d4499a3311f6d7ae6d2f871b2d88a84aa4` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/model/layers.py` | 12172 | `54b474eed8f2898fed82683b64012298746a7863cb5620642002849cd2564b4c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/model/model.py` | 2137 | `34a61543058c7e404105b51e945a1a452ce6b0fb816d735b0bc251d3d1f82937` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/model/utils.py` | 13535 | `a471b26da34ab30372f2cb2cc7baf05a6747be8830db4f178eac3b228364623c` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/scripts/ddp_smoke.py` | 1930 | `4302554bcc8fd932248db526cb399d4142a64db8eee848b44a05e2e33a73f88d` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/scripts/grad_check.py` | 7884 | `727ba602076ec9d15b27af898e3a8fc8c2f87e18789c918ff8ed494c4b482664` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/target_identity.json` | 2180 | `51d65c9074083a412f629ea19bf8f865303de94207fc1a5b03fe03372b8aadd1` | data |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/tests/test_geokernel_v23_ffl.py` | 14285 | `6264f0d0a48486ae0a6e0c3c4140b9a7fa2f9941646073405d156ef7ad59e8a7` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/tests/test_graphcoord_grad.py` | 4533 | `074a2cd351ad13359b7d000e844a7fd6906a71dc0a8d366f06ddcfb1fbd65c4f` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/tests/test_graphcoord_known.py` | 4985 | `c89b43f3fb8d30cdd225b68a7269e3fab67d7655b1fa999ecc66aaacecc01168` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/tests/test_graphcoord_mutation.py` | 3787 | `bdcba807ca7484acbd30bd86cbbe713b47ecdba98c98fd889f16363a8208e679` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/tests/test_graphffl.py` | 4812 | `116274b3c0c5e7e6cc0735286e16c8d4bf10b4b2dce2b866f4b0c6d1bc40d1cf` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/tests/test_reference.py` | 2405 | `ba89e62a095d9583c9d897536e2fbd7d8b5958c2e72b4264398c86e501d1e170` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/tests/test_stable_svd.py` | 934 | `88f9312a42d5cf759faaedc2e0c0c25eecf3dc920a50b4985e31d817482142a3` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/tests/test_trainer_wiring.py` | 1218 | `5eec0bdac157a4852254258bd45ad301ecb52caba9d9056f929e7d5178abc110` | code |
| `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/train_rqvae.py` | 32016 | `fb3fcf94429ab6566853118b5e71040f322852a059820f2d4f294488ba14ada8` | code |

### issue855 — shared-operator verification (issue855)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue855/COMMENT_final.md` | 1683 | `16b441eea3caacc9a223582856f98303087f8408bd01f5a6c05bd5c7f23dddc3` | doc |
| `results/research/issue855/CONTRACT.md` | 747 | `3ba30386f4abc73f3811cfe985a4a2cba7c2ac2340f805388fde15031be1cc47` | doc |
| `results/research/issue855/LEDGER_CROSSCHECK.json` | 5712 | `cda65d3b9641e5f577155cf74951ac3820b84ec7a468ddc04e9bd53696fadfa4` | data |
| `results/research/issue855/PROGRESS.json` | 221 | `2dfc7553cfaf37061144cdd23e3e2de0a452768a69b828d8ca87eef917925e95` | data |
| `results/research/issue855/REPORT.md` | 1641 | `42f1c329cd2c103f3ad9bc1dea54fca4b71c7d47585c61060b2f7c32333671a3` | doc |
| `results/research/issue855/RUN_LOG.md` | 1194 | `bc15db954a66acc8bafc428bbfe9eb499c45638b32abfd72cf6c731c56549bd0` | doc |
| `results/research/issue855/VERDICT.md` | 1052 | `b239cdda87a9bcab8089690d5321f071612dbb294f087038907b3d43d4800338` | doc |
| `results/research/issue855/VERIFY_V23.json` | 10023 | `4e839748d8794e55a2b02a2d19a255bd493c45911a82a50df6639a435c4d5f2a` | data |
| `results/research/issue855/VERIFY_V23.md` | 2651 | `fe5a69f263f1cb04e80a2d29d59c3e47d34dd8eb47b01a366ac114b3e87da13e` | doc |
| `results/research/issue855/crosscheck.py` | 5630 | `dee4c0249ed3019363a6d629d3ee2ab3b9bb3a51843a81f01030d61c00071e77` | code |
| `results/research/issue855/issue_body.md` | 3923 | `3ad3d1cb249e06829c32707039a9dfdfd982f4d63291e5bd4a5010d8e93b8bc6` | doc |
| `results/research/issue855/test_verify_v23.py` | 1708 | `d3755a166d8d1a2002ca4a0ac7aff700ec0ee5392f0bd8c154b51920b0746f31` | code |
| `results/research/issue855/verify_reference.py` | 13393 | `de09dd9d9bcac621a27ce2379acba4121a6e4247351d555e426a947b6a72595f` | code |
| `results/research/issue855/write_verify_md.py` | 4182 | `4edd0b72d3ceff140864a2550917d4e995e54c91e1897375adbc0d80ae864a23` | code |

### issue857 — final data package (issue857)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue857/COMMENT_final.md` | 1477 | `7a54480fde600813f429e2b3bbf27b5e61f59413dfd87e28ca8bc5c7b513aaaf` | doc |
| `results/research/issue857/CONTRACT.md` | 1072 | `b6a9db6c3ac50accfec132e8e7906a6fa6a4bf6667dfbd2a8854f51da6673fb5` | doc |
| `results/research/issue857/FORMULA_AND_REFUTATIONS.md` | 5404 | `ca4b14baad0f7a552b282fc28c2aa93462e2b5fcd8b84085e57640b223a65cfa` | doc |
| `results/research/issue857/FORMULA_PARAMS.json` | 1898 | `87e5b7b375594c79e88c8862b35c309d602c60dadb91497bb571acf5856b4fb8` | data |
| `results/research/issue857/MAIN_TABLES.json` | 15911 | `43aab13d3d1fcef08b17c5ffabf24fc8cafc0fec5df802e7afb1e440d6bc7c60` | data |
| `results/research/issue857/MAIN_TABLES.md` | 3488 | `988c5980203192fff40dcb24f1e73a2bc9c72315284dc2c9fba2ea041b4fd162` | doc |
| `results/research/issue857/PROGRESS.json` | 299 | `818c0e63d1f8c3e4d581e7ccb7e3e568bdcf9658ded4a7c45a2ec354644ee4ce` | data |
| `results/research/issue857/REPORT.md` | 1619 | `ba52c8b70baf3d70116313edf9e60e2c27e2890d2aabbaaa2a6fdeb63df04052` | doc |
| `results/research/issue857/REPRODUCIBILITY_MANIFEST.json` | 6269 | `43a65a845d2560ee2eec75af308492e2f30cb2754c941d1834f89baf572f8d07` | data |
| `results/research/issue857/RUN_LOG.md` | 750 | `0d48c33772529325aff61bfd23e7286e0238541b4da69e4a5b8e14d523a8d94c` | doc |
| `results/research/issue857/VERDICT.md` | 941 | `66694a4a4808965913b020fcad60356d1a240fd04da810f2cabb1b40e7b3c046` | doc |
| `results/research/issue857/build_package.py` | 17868 | `64ecc3663abacb170e953eb3d713b9f1b9242f014e0c7107c72953c1a87768c5` | code |
| `results/research/issue857/issue_body.md` | 3214 | `b0dae66d30a3a1febf26f5025c7bd2dc00b0e6b420655e6576b0cd6bc855f155` | doc |
| `results/research/issue857/test_package.py` | 1240 | `a2a09bd086bb11b5e94468cf2fe43c148b891405ecd13f47f576498605298c46` | code |

### issue858 — LaTeX four tables (issue858)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue858/COMMENT_final.md` | 1271 | `781431b3ac314c25de24f50dd6bfbcd6c5a7d0f9913488bb4560feee842e8abe` | doc |
| `results/research/issue858/CONTRACT.md` | 1143 | `fa962578aafa16b086b2efc3c1ae64d42d18f2d492e5b1441b5a829f747c5792` | doc |
| `results/research/issue858/LATEX_FORMULA_BLOCK.tex` | 2421 | `687ad67299cb3587306b404e111964a190d080af25c91a616c6870afbb9a36f7` | latex |
| `results/research/issue858/LATEX_MAIN_TABLE.tex` | 1356 | `257dac2c1a6ac659e17288506eb825094f68d1b996be03b5f27b81b7d3143086` | latex |
| `results/research/issue858/LATEX_REFUTATION_MATRIX.tex` | 3187 | `d30e88a46fa0629278f0904a802abe0ebfeb3393400a64d5377fe065855ab98d` | latex |
| `results/research/issue858/LATEX_STAGE2_DIAGNOSTICS.tex` | 1210 | `4dc920a1ceb376e8542e2def83c8f9c59de551a59005bf36f7cf66add4c1259e` | latex |
| `results/research/issue858/PROGRESS.json` | 278 | `323bf6223e6d7ce8f1af03bba505efb840a3f4165cad29e5136a3f4666669e30` | data |
| `results/research/issue858/REPORT.md` | 1448 | `afb6c56d9d900d5531e47aebbe2e9a59016cfea85c4e1b78a92b2b9c228ed315` | doc |
| `results/research/issue858/RUN_LOG.md` | 654 | `91c3b5739c5271007aae74e6284cc021884e15b295bbfc3c8bf77d96e47264de` | doc |
| `results/research/issue858/VERDICT.md` | 1082 | `eb1cb79db500b902b842b3a031ab69e134642f1178fab723fd302f9a19446f26` | doc |
| `results/research/issue858/issue_body.md` | 2284 | `d8d72d934ecd2b058872d9f81ed7fb6d9e16b58884cb906ee90c5f7b76ae94b8` | doc |
| `results/research/issue858/render_latex.py` | 9676 | `f501fff19621b4793ea132eae8c48f2acefb86e1d6203ed8eefdb99994fa8136` | code |
| `results/research/issue858/test_latex.py` | 6646 | `2bb2cac3552facbb260b8f4d382c5a53c2794fb346b72fac9a55f6e1c431ab50` | code |

### issue859 — paper section draft and final audit index (issue859)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue859/COMMENT_final.md` | 1284 | `f64b0dddc80376bd22401bb0bec85bf3a68983c2445b1647a37920dbdad10bd2` | doc |
| `results/research/issue859/CONTRACT.md` | 971 | `96d2d6b846bd924569ee3a5dbdbad4ed274894679b837dd1c17d3fe96e8c2d1f` | doc |
| `results/research/issue859/FINAL_AUDIT_INDEX.json` | 14512 | `9f60504fafa9c387e9418f3642ba39a1e38224d68c2b892fba63ebb51722defb` | data |
| `results/research/issue859/PAPER_SECTION_DRAFT.md` | 4640 | `422b920c15246f380fc54472f3482cc06c252a829f51ea17d61f809fed6f96d5` | doc |
| `results/research/issue859/PROGRESS.json` | 272 | `f533132eac742a7f3f2100e7f324525d49d4f2c400dff7b10661c1096d669010` | data |
| `results/research/issue859/REPORT.md` | 1057 | `0797983480bf88b24b4d726fcd876e1aa03651beb3edd47c5cb1c0257bb84a6f` | doc |
| `results/research/issue859/RUN_LOG.md` | 566 | `9e18fceccccea1e06f3ad987ce2f6927e0d3aa990a7fa264ae983fd39fe9b7a9` | doc |
| `results/research/issue859/VERDICT.md` | 873 | `a3678aae47c07b11e6459d7cd022c619c7bf261607e2f742a7291d62f61417c3` | doc |
| `results/research/issue859/build_final_package.py` | 9939 | `31e239b31000d42f933c98aa3a57408b8e048c8745f2e78673e1a75f5f04284c` | code |
| `results/research/issue859/issue_body.md` | 2249 | `ac99f9a5ac675e7d296bffdf471dc7d6a2077ced02a0f700b0e102e95484d0fe` | doc |
| `results/research/issue859/test_final_package.py` | 2474 | `86d1f17c4a30398ab75670f74bccb7462d36fa4a4aa37e32eb3b5ee2061edbdb` | code |

### issue860 — reproduction guide (issue860)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue860/COMMENT_final.md` | 1146 | `c4b1957b1ce9b486978c8c044b64506180dd5b5e4c7b30f230426833b2ea0840` | doc |
| `results/research/issue860/CONTRACT.md` | 799 | `2e17f7461e5c8b55539126e167afc61fdf3f300053faed2d9349a9a3f98accc9` | doc |
| `results/research/issue860/PROGRESS.json` | 168 | `38c1a0efbf5821dae1aad8da9057b8087edaa8691c2e113de611378b7d1dd7a2` | data |
| `results/research/issue860/REPORT.md` | 1048 | `2e131026ac147d6af9b83430709116be68dd48c6f9928991974a8206c3e518ea` | doc |
| `results/research/issue860/REPRODUCE_GUIDE_V23.md` | 7232 | `2f654da65f62490a86d2da6d001881ae2008da337d538d378d89aa0064210525` | doc |
| `results/research/issue860/RUN_LOG.md` | 574 | `8f2f57d244738653501af79269f7f40265152b28e7d8812e6f4de6b7fa5f5ae1` | doc |
| `results/research/issue860/VERDICT.md` | 844 | `83c92f23828161b2f5e46de79b07419221590cbfd5f1c2c28ecf182b18b9974c` | doc |
| `results/research/issue860/issue_body.md` | 2104 | `4fed5995b42152bb21c0fb2ccadc317b62065bbe7dca57c6018743a761f8b470` | doc |
| `results/research/issue860/test_reproduce_guide.py` | 2201 | `01f514e8a0e20b00b8c7b66537440be55fa0de7abefb03ed5b2f84a186a6590b` | code |

### issue861 — three-stage calibration audit (issue861)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue861/CALIBRATION_AUDIT.json` | 10431 | `ab12960f76c6445b9d3eba2ab24dd8be4af50b77fd1922e6078ae881008d7d66` | data |
| `results/research/issue861/COMMENT_final.md` | 1842 | `62e651482e1468883857d0fdbbe53e7fe542a38978639914c47102d927376b82` | doc |
| `results/research/issue861/CONTRACT.md` | 833 | `2f24182a56ccadef91b02fbeac246cc0e0567643333283e65cd83425961b6b3d` | doc |
| `results/research/issue861/DIAGNOSIS.md` | 4507 | `ba98c65343decf1a01a329743953350e32b310f010d5694c9c3ad41941f8fb5e` | doc |
| `results/research/issue861/HYPOTHESES.json` | 789 | `e8e652d7f91c124a5b2d75cfb069b9c111bd8a29be70d41dba3522bb6c97d3d4` | data |
| `results/research/issue861/INPUT_SENSITIVITY.json` | 3209 | `1eb7af689fd03a64b3bab14e5b0d9fcdf88fa31824591e8c7d8edc53b5be342f` | data |
| `results/research/issue861/PROGRESS.json` | 279 | `5b22a6ccf8701a9b1a29e2ec962eefed488d26bbd5fee93c827db38806f0d2da` | data |
| `results/research/issue861/REPORT.md` | 869 | `cc5035f392db368a9bac62efc74bdb0575ed1354d86d4433d1478aeade5c278e` | doc |
| `results/research/issue861/RUN_LOG.md` | 573 | `16a3211c03479333ff99ee2452a8e7c24611738fdd1ee23c52346af61c1c4e63` | doc |
| `results/research/issue861/VERDICT.md` | 1098 | `7ef7ac9642d757fcc1e095014d1a9bb52b5e817f02ff8950953fa69e3bed2875` | doc |
| `results/research/issue861/audit_calibration.py` | 5035 | `59c743c046b7ec76ba080572f4ab357e2eb1e2a9292b254e1b410f88de4b4f5d` | code |
| `results/research/issue861/issue_body.md` | 2678 | `9530538e25d5dd85ce8fd267d1570a91d1009abe66819b2f7185d2911b16a7ac` | doc |
| `results/research/issue861/probe_input_sensitivity.py` | 3265 | `f8339dc7379f51dc062e5f60a492b17a0c6d4dbb9dfd6bf7030deca45141493b` | code |
| `results/research/issue861/write_report.py` | 10619 | `4be5e25b86e4af4ffc8edac4641be411de93ded7df302c3aeee0eb07ad4c20bb` | code |

### issue863 — 29-item complete refutations (issue863)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue863/COMMENT_final.md` | 969 | `7119a719b61ed170141e72dd24fd599053b060b8dca272a1d45eb08840db6d20` | doc |
| `results/research/issue863/COMPLETE_AUDIT_SUMMARY.json` | 25204 | `6b6ad121ef2800be53ba98dac5871e4ac594048a9ec54ca56cca51e2480dca51` | data |
| `results/research/issue863/CONTRACT.md` | 865 | `c27ffc24f081bbb28797b66d5dea6c2e99aa4ecdfc94ddb5f22ead907c3314e8` | doc |
| `results/research/issue863/LATEX_COMPLETE_REFUTATIONS.tex` | 4759 | `54bf0eb0b93b190e484ac2e87c954cc82f5ecf638e19c6081c0fc16442ef04c1` | latex |
| `results/research/issue863/PROGRESS.json` | 174 | `ca1ec6108a3298449c530b70f1451844ca438a5e03b2661e11a0bbcff6e59d9d` | data |
| `results/research/issue863/REPORT.md` | 913 | `b21900213967ce4635c270b16fcbfb1c19807517304f339813bf6d8e5809d4e3` | doc |
| `results/research/issue863/RUN_LOG.md` | 688 | `3aabed168f87a5eba8952e3ef946b703ae3edeac048af013677ec2d8f022378a` | doc |
| `results/research/issue863/VERDICT.md` | 997 | `5e7beead98d2f813f3eba8d041591c471cccc5b74fe5350f0e31e5d9194b4d6d` | doc |
| `results/research/issue863/build_refutations.py` | 4834 | `4b2d58d2b10e12edfef023965a3be795d6683a3067b0d0ca77ae7e6697080d8a` | code |
| `results/research/issue863/issue_body.md` | 1988 | `a94edbbebba10b13f91863e6269aa0f53bf5f61c05a048b9cdbe3be080624daf` | doc |
| `results/research/issue863/test_complete_refutations.py` | 3260 | `5eb6f33716ea5558a4d0d964c176f64c26db0b9fed3902d43827f0390a8e5d49` | code |

### issue865 — overhead and zero-inference-parameter tables (issue865)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue865/COMMENT_final.md` | 1524 | `e53f5906327077435e262ef73a2554ae49a6a30857465dfe68a088cf7aae151c` | doc |
| `results/research/issue865/CONTRACT.md` | 960 | `a68cd624f3fdef91665198ffbc729d7f582fded2deb4c631d1fcf3711564f0b0` | doc |
| `results/research/issue865/LATEX_OVERHEAD_TABLE.tex` | 1322 | `970c46eba1220931257866b7672fb46466f7283715c983af79b50f3610daf284` | latex |
| `results/research/issue865/OVERHEAD_TABLE.json` | 3792 | `42dbdfada574552e09f00d7d5041457353d2eaf7edbe9becb8cd6212006c195c` | data |
| `results/research/issue865/OVERHEAD_TABLE.md` | 1444 | `c2e5d05f352d17da42773d00fce82141595e7557fc5a689de9d2882c33de872f` | doc |
| `results/research/issue865/PROGRESS.json` | 265 | `c09217d359a8af5540ad919865163102283d5c2a122a37f62e66995f94d2bbb0` | data |
| `results/research/issue865/REPORT.md` | 1107 | `49df6ce62f79873096bcf126b3d0d67a75753d483a13bae83c389cbca04b8417` | doc |
| `results/research/issue865/RUN_LOG.md` | 1156 | `d1b4c2d081747308a44bb9b1229063c03130f0987f3c183805bff1e2c36de4db` | doc |
| `results/research/issue865/VERDICT.md` | 1442 | `7c64fb6848cdd9b42262536efa7569df911acb5cf49479af3a9e62ffa5f785cf` | doc |
| `results/research/issue865/benchmark_overhead.py` | 3871 | `477533d8dca18b7e3f8cb59c0194564e561093f67d0555f8c4a8ff06ff232c7f` | code |
| `results/research/issue865/build_tables.py` | 7742 | `506d74285d43c25459b747fc8e854fdae43b2d884c54eb26b76a40445cfecd61` | code |
| `results/research/issue865/issue_body.md` | 2101 | `fcd8c4a57dafe980ab6a84fc2184f9326f4a16ca1f7cef6c998008c94e54464b` | doc |
| `results/research/issue865/model_params.py` | 763 | `2174e16e6b38680929b4a97ea7706c8e553cb310ed34e772fe71fee86a4935e4` | code |
| `results/research/issue865/test_overhead.py` | 2053 | `dfbb588483f09f3be7d41c1c56db07fb582597c4c38899dc908dd4d3933fa2c1` | code |

### issue868 — 60-reference provenance (issue868)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue868/COMMENT_final.md` | 1015 | `084aeffc31a58604074ac0603277d37806d6706918472238faa5c15d47bc2bba` | doc |
| `results/research/issue868/CONTRACT.md` | 830 | `ca23e884439c75b3d35d778e4531615435ba413deedc4f5c9a5cce88ff457736` | doc |
| `results/research/issue868/PROGRESS.json` | 169 | `9ece2444a802b8382c2d13808a16e76b9705b57059de2ba4485b70096a6c3f9e` | data |
| `results/research/issue868/REFERENCE_PROVENANCE_V23.json` | 46034 | `06a65735cd20e235816eb618555d7e5039bb85d64ce9ab0ffed6de0da309e439` | data |
| `results/research/issue868/REFERENCE_PROVENANCE_V23.md` | 17851 | `04ac75cb7cae6431d1046ff86393c8af602b40a1cb0ff86db68871d6fea50773` | doc |
| `results/research/issue868/REPORT.md` | 907 | `d89e7055d466e934098002a88ef5425ff71b81ff09b0f34837cacd86f83ae9c1` | doc |
| `results/research/issue868/RUN_LOG.md` | 626 | `6fa2507b50c86aafa2757da50805e9f60909f407ec69f5d88e77e2b00861fc86` | doc |
| `results/research/issue868/VERDICT.md` | 805 | `c71d55105114381632f49ed31c1702adda62282fb544aab6c7d9a4d47f8cb401` | doc |
| `results/research/issue868/build_provenance.py` | 6511 | `62cae1e0fe50e121d12fe7e21455f9498a09ef3b1308cb34702382554fb93e75` | code |
| `results/research/issue868/issue_body.md` | 2217 | `ea1cd4fb7896b873eca17ff001d6cf9657e26b49ceed7920c240a577d03bf6a8` | doc |
| `results/research/issue868/test_reference_provenance.py` | 2568 | `0e547aa65c241d147d26a93c61933f2b074f26bd0b6477a8b38da7817d7221b0` | code |

### issue869 — 27-row external comparison (issue869)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue869/BASELINE_COMPARISON_V23.json` | 27627 | `4f717ac414b3685e1259fc9e90bfe05aa9a5a7721ce11fb3ceb428244582c204` | data |
| `results/research/issue869/BASELINE_COMPARISON_V23.md` | 5763 | `aa68153cab5cd397b3a6e61b6631ef8db56368169a9dba14ba2e5dff0ec65253` | doc |
| `results/research/issue869/COMMENT_final.md` | 1585 | `13767e5d8d0a296942d6e184c896870e753586f8b61e12bf80e5859b0c947b56` | doc |
| `results/research/issue869/CONTRACT.md` | 909 | `b57d49a02aafedbc95668650c6eb65081cebd82b6604ccf37e140bcc0d7b3fd9` | doc |
| `results/research/issue869/LATEX_BASELINE_COMPARISON_TABLE.tex` | 4337 | `100031fd0d04aa6f4c3a7a7b534973d311e3a2d55ffdfa18e398b577294744e5` | latex |
| `results/research/issue869/PROGRESS.json` | 385 | `beef4dd2d63dfe16e7b552b1200dbfab61e6c722adc3567bb8854551dcfba8ec` | data |
| `results/research/issue869/REPORT.md` | 1444 | `38099e7a907dd42a5364d69c867ef6dc5509c505971a73603a75b1b18a7fef9c` | doc |
| `results/research/issue869/RUN_LOG.md` | 1143 | `b7e02ecfbba50973c981bbb3bdaa31393c21e3b4c54afabcc2accf77307147a4` | doc |
| `results/research/issue869/VERDICT.md` | 1215 | `b15e27366dcb0e388433cb4f741e31bc81b5cfad02bd393dc69b6c0361362285` | doc |
| `results/research/issue869/build_comparison.py` | 10233 | `2e9006d089fc3c29d446f80201ffe31a93516448600724123bb209efe607c0f9` | code |
| `results/research/issue869/issue_body.md` | 2253 | `5fe7e9919fa7913c05c4dca9485b6e54c09368106a76a9787264d7cff6435a3c` | doc |
| `results/research/issue869/test_baseline_comparison.py` | 4130 | `41b55a0664dd8d3e3ce43078689ba21dac67a1630903fabbd029cd791d042f17` | code |

### issue870 — complete appendix document source (issue870)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue870/.pytest_cache/README.md` | 302 | `73fd6fccdd802c419a6b2d983d6c3173b7da97558ac4b589edec2dfe443db9ad` | doc |
| `results/research/issue870/COMMENT_final.md` | 1448 | `fff7f28a6d4c0abfaa23d4865163c6369744cdc940fc97367a603ac5584e45c6` | doc |
| `results/research/issue870/CONTRACT.md` | 2035 | `7837650f1c716286ff72718c2dfc42e0724b2ddf832d45b807bab87a812acbe8` | doc |
| `results/research/issue870/PAPER_EXPERIMENTS_COMPLETE.tex` | 21053 | `2ebb80bb4b4439b8047d2a888be76c30a86fb5ec375c1b32bc7d4bfd2dcfefb1` | latex |
| `results/research/issue870/PROGRESS.json` | 260 | `7329fadf09644d3e63cc0546490911b8def14602130244d15b1865d66ecb6098` | data |
| `results/research/issue870/REPORT.md` | 1520 | `4983cd3d84fff81803974c98580aae98093e1c16e254bb4201f7cc54e2e609ca` | doc |
| `results/research/issue870/RUN_LOG.md` | 2025 | `8a2665f70a28acdeef766047f520a901ee42704d8105a102bfbbad90adf16334` | doc |
| `results/research/issue870/VERDICT.md` | 700 | `0953729e7a6232c11b356e51b51ce59e1a249c43db3b53c0b5bf0ccede757a33` | doc |
| `results/research/issue870/build/PAPER_EXPERIMENTS_COMPLETE.pdf` | 342955 | `8fc7ac0f0768063bfdc34cb5a64dd9b3087878148cb08b341c21f5cae30ac9c6` | pdf |
| `results/research/issue870/build_complete_paper.py` | 2235 | `d6e0fee5803b94d03dec4a3316938b18c86c518fdc3800d29b5960faaa6a1ef1` | code |
| `results/research/issue870/issue_body.md` | 2037 | `ce628f7e98750eedc6c6a7b69bd700378145adca090d9e390859e5cfca654c3c` | doc |
| `results/research/issue870/test_complete_paper.py` | 3042 | `f9d010e8fe12047a6287ffbe4125d8df6a48098b5ea2884b6c34312257be4512` | code |

### issue872 — plot data and executive summary (issue872)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue872/.pytest_cache/README.md` | 302 | `73fd6fccdd802c419a6b2d983d6c3173b7da97558ac4b589edec2dfe443db9ad` | doc |
| `results/research/issue872/COMMENT_final.md` | 1221 | `01d49c72d36ae99937cc504e35c969766af7a27dbedb5a430044956e9424a3df` | doc |
| `results/research/issue872/CONTRACT.md` | 1823 | `e8205e6e90324b3aa78c3559f8dcf132313590bc66caee1548332d43bf6c5ea6` | doc |
| `results/research/issue872/EXECUTIVE_SUMMARY_V23.md` | 3206 | `ead86b821b143d63008e785f55111f2b258e9d338c537bf241defc9571b37bdf` | doc |
| `results/research/issue872/PLOT_DATA_V23.json` | 14914 | `cf0d2b8bcf7f323bd07776533af2c91e835a17d7e27d40a716749cc555d0a1e4` | data |
| `results/research/issue872/PROGRESS.json` | 337 | `7d726b9a4805bdf73234f32557c9d539e218c0f589286ae4a8d053b7bd646256` | data |
| `results/research/issue872/REPORT.md` | 1481 | `a58073c55f369e8d6266b0b118208093ee8e9cb345159d1fe53baf05827053f4` | doc |
| `results/research/issue872/RUN_LOG.md` | 1579 | `4b1546efa9c4abb91ecddc38007426654210be4037ccad90225e6564356a76ab` | doc |
| `results/research/issue872/VERDICT.md` | 571 | `ebebb08802b17a9e86243ac370b726d9974b4600731e45bc157801ef77b70348` | doc |
| `results/research/issue872/build_plot_data.py` | 5317 | `39927bad9e6fb7692d660da3f69df57964f286973cf0d93d7404de0df8a74e9d` | code |
| `results/research/issue872/issue_body.md` | 2094 | `8b3e07746d853e5ac8cf32de1c4e1f2d8b471d4dce5bef2f960d0067607d35a1` | doc |
| `results/research/issue872/test_plot_data.py` | 5002 | `50a9804348c948c217d4fdb8d2d19e512ba8ef60d99afa9ff4420f7b06349003` | code |

### issue873 — four figures PDF+PNG, captions (issue873)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue873/COMMENT_final.md` | 1606 | `ba0b90eeccba6caf295ed184089d3b31b40a3c13eb37dedf4d018178d59fb740` | doc |
| `results/research/issue873/CONTRACT.md` | 1545 | `cb29a046f772227f9c5fb9a4f776af701385da63e29f97aefee0894ba00095a0` | doc |
| `results/research/issue873/FIGURES_CAPTIONS.tex` | 1832 | `bc07ce810df0dfe1efcbbdaf2d84a4d345de2444cd691f58eb05a116bb32698a` | latex |
| `results/research/issue873/FIGURE_DATA.json` | 4911 | `a51a78da9f95d215696d65705e8384242e2b4e1d49e8ded0e40e69a5aa946fd3` | data |
| `results/research/issue873/PROGRESS.json` | 258 | `e06d16da0fc8e85bca990e8c0721082271a2e0d08863ce40a352b0f35a8b7a5a` | data |
| `results/research/issue873/REPORT.md` | 1679 | `147aeecced20254f40db637e26f9a1da300e374ecaae48e72a115afe0f4d28e1` | doc |
| `results/research/issue873/RUN_LOG.md` | 1236 | `9b13fcd4275d1f09cc11ff0ba654f43e8a120c9851e918150c0200d7fbd82855` | doc |
| `results/research/issue873/VERDICT.md` | 570 | `250561df43d6d84c433bf7c224ccc330c69dacf57cd8c034f55c13e659477b72` | doc |
| `results/research/issue873/build_figures.py` | 10221 | `9eeb155dd7f213f3832994a4ca0f0279c2264e1e20bbc83d9190a9177c669144` | code |
| `results/research/issue873/fig1_motif_gains.pdf` | 17814 | `9e7b30b38d89bab4b5e9bbd2d15bc1264807d7ea5b29ea77d6605e2212e163a2` | pdf |
| `results/research/issue873/fig1_motif_gains.png` | 58400 | `819e53a9b7ca8b7af51877f4cadf452d04d650d6bb900a17a8060215f3d153de` | figure |
| `results/research/issue873/fig2_level_breakdown.pdf` | 13867 | `e2280440b536f0ddcfac3a6bc80d8112495ac78a1cba3ce66bedff56895fc122` | pdf |
| `results/research/issue873/fig2_level_breakdown.png` | 73663 | `568e9c4ba5ef8fe2d107ed7f156b4a26094e08169b68f5342a4acf5838cfff8a` | figure |
| `results/research/issue873/fig3_overhead_vs_gain.pdf` | 13813 | `2e10dd919a2455226fe54b892db08cd3ce0aa0f74e0dad84c5452ee1c9b8887a` | pdf |
| `results/research/issue873/fig3_overhead_vs_gain.png` | 88371 | `801b482c7ae76ff2f29b3fdea301aeb5c9c1562575b830bfcebc20ee80830c72` | figure |
| `results/research/issue873/fig4_external_ranking.pdf` | 16090 | `cf1c48e26ab8a318a8fb2f2201e19a86cb10d81709f45d71e4aeafdc4b684845` | pdf |
| `results/research/issue873/fig4_external_ranking.png` | 150171 | `3525e85752af79005bce1bf465cb9ad6f902bee7fe68dfe8ef7b8677bc971073` | figure |
| `results/research/issue873/issue_body.md` | 2321 | `6724dee8afcddd7587750fbabba7a316ee8728488644744dd0f26057edcb6dd9` | doc |
| `results/research/issue873/test_figures.py` | 4397 | `cc920e1ca0ccb0e65bf33fc9a4764feb29b882c18e8c763198a73a26e0e2429e` | code |

### issue875 — six-page paper with figures (issue875)

| path | bytes | sha256 | role |
|---|---:|---|---|
| `results/research/issue875/COMMENT_final.md` | 1132 | `d821637314f88482468e720f1f0e13bee48da3a0022cdaafebc5a89b9293e228` | doc |
| `results/research/issue875/CONTRACT.md` | 1388 | `bc4cebb28627ee875835bc68d5bbf4aa5425506f8dedee44a1a3f12f43fce3cb` | doc |
| `results/research/issue875/PAPER_EXPERIMENTS_WITH_FIGURES.tex` | 23229 | `6196e0bb5640b79e4dd55fda7924fe803897401d935f345a98e3d6e97a9c508d` | latex |
| `results/research/issue875/PROGRESS.json` | 258 | `5e4aecfb9750dbe92928db46a8972cdb30512312bc912f4b8abbc285f23867fa` | data |
| `results/research/issue875/REPORT.md` | 1226 | `cb9ea75154905a62c7a10e77a76b713527127ac6eefe99fa3c1780671605bebf` | doc |
| `results/research/issue875/RUN_LOG.md` | 1342 | `0095c892dd5a2ebdf07e53dd4209b01131aa9235d27181359b809b1000dd76ee` | doc |
| `results/research/issue875/VERDICT.md` | 511 | `5f09b0e4078a50015165693e8e8564149e1adc35d5fbb53e5601b085c73b1c3a` | doc |
| `results/research/issue875/build/PAPER_EXPERIMENTS_WITH_FIGURES.pdf` | 399909 | `63f8c22a37dd4ca98f7fd6d4a5c7c66bd5d9149459873459d98859b9ac960923` | pdf |
| `results/research/issue875/build_paper_with_figures.py` | 2818 | `d806aa1de5a9d9b98df419de1c7a5adc1c30c570844517634099aff3f1c83042` | code |
| `results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf` | 399909 | `4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3` | pdf |
| `results/research/issue875/issue_body.md` | 2017 | `ed4b0d7c99d0c759af7cec5642a2ab155c797b3e289d0abf06c87159862b660f` | doc |
| `results/research/issue875/test_paper_with_figures.py` | 3862 | `2c3134aa5daa4a8adbf2730c4b80f3aa33bc62b5c945f24aee0d5d8a495cf4b9` | code |
