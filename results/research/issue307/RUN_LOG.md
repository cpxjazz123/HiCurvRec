# Issue #307 — RUN_LOG

## Freeze (2026-11-29)

* issue: #307 `Stage3: evaluate the frozen 2018 SID from #306 low-plus-high curvature sampling`
* body: `results/research/issue307/ISSUE_BODY.md`, sha `b7775109cd5fae97`
* INFRA_MODE = `FROZEN`; Stage3 only; Stage2 not retrained; SID unmodified.
* Frozen identities: LH SID `results/stage2_RQ-VAE/_runs/stage2_64407d56c4ee4e8c9c79146e3bc62115/TIGER_2018_brLH_rq/result/item_sids.json`,
  sha256 `ab9494113c0283aac85396442f4ef402b5c59f71e9faa4b9f0410954a5a86c40` (matches the issue);
  checkpoint `rqvae_best.pth` in the same result dir.

## Pre-registered rules (frozen)

* Stage3 via the formal `stage3_start` entry, the frozen 2018 Stage3 protocol (#277 evaluation).
* The main metric: test R@10; report the native-baseline delta as overall performance only, not
  curvature attribution. If no #304 S1 same-protocol Stage3 exists, note missing.
* Record the Stage2 background metrics: P = 0.158041, N = 0.007450, C = 0.043237 (the joint
  acceptance failed on N).

## Results

* test R@10 = 0.078274 (R@5 0.064831, NDCG@10 0.059358, n=24,772); the threshold §25 (0.065) passed.
* Native 2018 baseline (same protocol): 0.084491 → LH delta −0.006218 (below baseline); the other
  2018 arms 0.077184–0.081665. S1 same-protocol Stage3: missing (not trained).
* Archived to `r2:genrec/117/` (39 files); ledger entry 117.
