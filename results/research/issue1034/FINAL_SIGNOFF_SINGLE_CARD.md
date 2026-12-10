# FINAL SIGNOFF — single-card v23 full-kernel K_geo line

Issue #1034. Read-only signoff; **no training**, no Stage2/SID/Stage3/Stage4, no
replay, no candidate-tree change. `model/*.py` untouched.

## Verdict

**PASS.** The v23 full-kernel K_geo target transform is **motif-dependent, not a
universal mechanism**. This line is closed: no further strength/shape/subspace
variants of this kernel will be produced.

## Final table (hits@10, 24,772 test rows, single card)

| motif | Phase 1 | S_single | Phase 3 same-target | Phase 4 | Phase 5 | verdict |
|---|---:|---:|---:|---:|---:|---|
| m3 | 1,778 | 1,808 | **1,822** | — | — | POSITIVE |
| ffl | 1,769 | 1,799 | **1,796** | — | — | PARTIAL |
| wedge | 1,981 | 2,011 | **1,937** | — | — | NEGATIVE |
| m4 | 2,021 | 2,051 | **1,861** | — | — | NEGATIVE |
| recip | 2,136 | 2,166 | **1,802** | 1,786 | 1,742 | NEGATIVE |

Delta vs S_single: m3 **+14**, ffl **−3**, wedge **−74**, m4 **−190**, recip **−364**.
Phase 4 (top-8 spectral split) and Phase 5 (degenerate-subspace protection) ran
only on recip and were both worse than Phase 3.

## Read-only checks (all pass)

| check | result |
|---|---|
| AE verifier re-run | exit 0, **7/7** archived `test_final.json` pass |
| `test_final.json` SHA-256 + hits + COUNT_ONLY + `world_size=1` | 0 failures |
| `FINAL_TABLE_SINGLE_CARD.tex` vs `FINAL_SINGLE_CARD_SUMMARY.json` | consistent |
| `PAPER_CLAIMS_SINGLE_CARD.md` overclaim scan | 0 violations (phrases appear only negated) |

## Deliverable SHA-256

| artifact | sha256 | path |
|---|---|---|
| `FINAL_SINGLE_CARD_SUMMARY.json` | `8a083d3fc5ee2b64c7a634757bf61ccbb0e61d8c3b3c02b797b228ffd65628a7` | `results/research/issue1032/FINAL_SINGLE_CARD_SUMMARY.json` |
| `FINAL_REPORT.md` | `82468c5288c7c5b60993fe13d34182926041451afa8c4f8ccd425315af49dcbf` | `results/research/issue1032/FINAL_REPORT.md` |
| `PAPER_CLAIMS_SINGLE_CARD.md` | `85bf2b93cec49c725e30eaf535e295375ba060558df72a6382e7e045a2dfe2fc` | `results/research/issue1033/PAPER_CLAIMS_SINGLE_CARD.md` |
| `FINAL_TABLE_SINGLE_CARD.tex` | `1e9ec48f64d30c964d955bcb377f0f2682fe26e3e87387e72a723f02cba8dd3d` | `results/research/issue1033/FINAL_TABLE_SINGLE_CARD.tex` |
| `AE_VERIFY_SINGLE_CARD.md` | `2c33190cac4ebc548d4836e46e4bf404b1ab7f153a35c3ac3a32b9044fee826b` | `results/research/issue1033/AE_VERIFY_SINGLE_CARD.md` |
| `AE_VERIFICATION.json` | `64131ae12b92e691ff789b16a42e01ec89b9a68dfa069d1832fee54634f0dcc4` | `results/research/issue1033/AE_VERIFICATION.json` |
| `verify_evidence.py` | `ab11ed1a44f1923d60c0a87682b65d4c8698ced1e6cb9a3472b1f657b868d9b6` | `results/research/issue1033/verify_evidence.py` |

## Closure statement

- **This line is closed.** No new v23 full-kernel variants (strength, shape or
  subspace), and no ffl-specific candidate.
- No Stage4, no R2, no replay, no multi-seed, no repeat run.
- Any future work must open a **new first-segment mechanism-implementation issue
  (no training)** with a hypothesis different from the current full kernel; this
  signoff authorises no new mechanism.
- Old four-card results remain historical only and are excluded from every verdict.

## Failure summary (for the record)

- **wedge / m4**: full-kernel reweighting degrades the dominant retrieval structure.
- **recip**: near-degenerate k64 spectrum (30 directions, 92.29% energy, 2 separated)
  leaves no room; Phase 4 1,786 and Phase 5 1,742 are both below Phase 3 1,802.
- **ffl**: +27 over Phase 1 but 3 short of S_single; not promoted.
- **m3**: the only motif where the kernel is effective (+14 over S_single).
