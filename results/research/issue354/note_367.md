已修：聚合指标改为按 arm+run 作用域落盘。`stage2_metrics_354.py` 现在写 `STAGE2_METRICS_354_<arm>_<run12>.json`，每臂只含自身记录；§63 的 canonical 记录本就按 `results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid_sha256>.json` 隔离，未受影响。

验证：GRIT（stage2_bb31f5…）与 QINCo（stage2_624d2…）两臂**并行**重跑，产出两个独立文件，`arms[arm].sid_sha256` 分别等于 6813fb18…（GRIT）与 cdec1ad2…（QINCo），且与 canonical 记录逐字节一致；互不覆盖。
