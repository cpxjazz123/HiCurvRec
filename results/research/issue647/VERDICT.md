# Issue #647 verdict

## Acceptance

| 条目 | 要求 | 实际 | 证据 | 判定 |
|---|---|---|---|---|
| 实现 | 从 graphcoord 基线复制，登记 SHA，机制 diff | 已完成；新树 `TIGER_2018_graphwedge_overlapdamp_v2_rq` | `PROVENANCE.json` | PASS |
| 单测 | 零曲率/双尺度还原/阻尼/自环/真实核审计/梯度/DDP | 49 passed, 1 skipped；DDP world=4 | `logs/grad_check_v2.json` | PASS |
| 核心回归 | `phi=0` 严格还原 #579；`phi>0` 严格阻尼 | 误差 <1e-12；`1<=K<base` | `tests/test_overlapdamp.py` | PASS |
| 真实核审计 | `kernel_sph_min/max/mean <= #579`，`kernel_weight_mean <= #579` | min 1.033341 <= 1.034806；mean 1.149566；weight mean 0.670548 <= 0.671892 | identity | PASS |
| Stage2 | 四卡 DDP，1000 epochs，seed 42，SID SHA，P/N/C | run `stage2_6abd195a301040198034b188f81fb585`，collision 0.0352751，l1_hard_er 20.1473 | `stage2_metrics/2321ad51...json` | PASS |
| SID 准入 | allow + collision <0.4 | allow true，0.0351744 | stage3_start receipt | PASS |
| Stage3 | 150 epochs，beam 20，同 run trace，无 replay | 2,578 / 24,772，R@10=0.1040691 | `test_final.json`, `decode_trace.npz` | PASS |
| Stage4 | PASS / archive_ready / issues=[] | PASS，archive_ready true | `audit_20261205T045831Z.json` | PASS |
| R2 | 六件套 | `r2:genrec/347/` | ledger | PASS |
| 闸门 A | >=2,481（#501 +30） | 2,578；#501 2,451（+127） | paired analysis | PASS |

## Paired deltas
- vs #501: +127 hits (+0.5127 pp), gained 590 / lost 463.
- vs #646 v1: +118 (+0.4763 pp).
- vs #579: -32 (-0.1292 pp), gained 444 / lost 476.
- vs #612: +67; vs R2 163: +28; vs R2 123: +12; vs base_rq: +485.

## First-loss decomposition
L1 11,872 / L2 8,174 / L3 1,412 / full-SID 736; conditional L2|L1 0.366357, L3|L2 0.701227, full|L3 0.777912.

## Conclusion
The #646 implementation defect is fixed: the damped kernel is now a strict lower bound of #579 and reduces to it at `phi=0`. Gate A passes (2,578 >= 2,481); however the v2 kernel remains 32 hits below #579, so the two-scale topology-only kernel is still the stronger graphwedge variant. Next round migrates the zero-hand-edit v2 to `graphm3` to test gate B (>=2,468).

## Close checks
1. Production code implemented: yes.
2. Tests executed: yes (49 passed, 1 skipped; grad_check PASS; DDP PASS).
3. Training completed: yes (Stage2 + Stage3, logs/checkpoint/test).
4. Infra boundary: FROZEN respected; only candidate tree and evidence changed.
5. Executable tasks remaining: none for #647.
