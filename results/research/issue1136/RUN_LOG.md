# Issue #1136 run log

| time (2026-12-13) | event | result |
|---|---|---|
| ~03:2x | read issue and prior #536/#1111/#1112 | scope fixed |
| ~03:3x | locked `PREREGISTRATION.md` | protocol hash recorded |
| ~03:4x | first uncapped LP run | stopped; m4 > 10 min |
| ~03:5x | v2 source cap 30 | m3/wedge recorded; m4 still slow |
| ~04:0x | v3 degree cap 64 | m4 still slow |
| ~04:1x | v4 pair cap 200 | m4 still slow |
| ~04:3x | v5 caps 20/48/50 | all five completed |
| ~04:4x | final `orc_screen.py` with POT `ot.emd2` | **86.5 s** wall |

Commands:

```bash
python3.10 results/research/issue1136/orc_screen.py
```

Artifacts: `ORC_PRIOR.json`, `ORC_PRIOR.md`, `orc_screen_v5.log`, `orc_screen_v5.time`.
No training command was run. No Stage2/SID/Stage3/Stage4/R2 invocation.
