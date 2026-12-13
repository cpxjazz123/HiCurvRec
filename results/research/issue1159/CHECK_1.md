# Issue #1159 check log

| check | evidence | result |
|---|---|---|
| hypothesis files in HEAD | `git ls-tree -r HEAD` | `V61_HYPOTHESIS.md`, `.json` present |
| hypothesis pin | `sha256sum` | `f6b1b778...` / `c4dc8b92...` |
| #1158 state | `STATUS.json`, `VERDICT.md` | closed / complete |
| G1 v61 design | `g1_check.py` on `V61_G1_FIXTURE.json` | col1=0, col2=0, pass=true |
| G1 v60g control | `G1_V60G.json` | col1=0, col2=7127, pass=false |
| G2/G3/G4 | hypothesis | present; no result claimed |
| training | none | no Stage2/SID/Stage3/Stage4/R2 |
