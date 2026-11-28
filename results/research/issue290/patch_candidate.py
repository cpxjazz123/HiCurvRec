import sys
from pathlib import Path
arm, ratio, out = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
p = out / 'train_rqvae.py'
s = p.read_text()
s = s.replace('ARM_NAME = "TIGER_r48k2_rq"', f'ARM_NAME = "{arm}"')
s = s.replace('ARM_VARIANT = "R48K2"', f'ARM_VARIANT = "R48C{int(ratio*100):02d}"')
s = s.replace('BATCH_SIZE_PER_RANK = 4096       # 每卡 batch, 总 batch = 1024 * 4 = 4096',
              'BATCH_SIZE_PER_RANK = 16384      # Issue #290: the original r48k2 global batch (4 x 4096) with one visible GPU')
s = s.replace('PAIR_BATCH_SIZE_PER_RANK = 2048   # 每卡 pair 数; source+target 单独一次前向',
              'PAIR_BATCH_SIZE_PER_RANK = 8192   # Issue #290: the original r48k2 global pair batch (4 x 2048)')
s = s.replace("""from model import RQVAE""",
"""from model import RQVAE
from curvature_pairs import curvature_guided_pairs

# Issue #290: the pre-registered positive-replacement ratio (the curvature-guided candidates).
POSITIVE_CURVATURE_RATIO = %s""" % repr(ratio))
s = s.replace("""    pair_dataset = TransitionPairs(train_frame)""",
"""    pair_dataset, pair_manifest = curvature_guided_pairs(train_frame, POSITIVE_CURVATURE_RATIO)
    pair_manifest['arm'] = ARM_NAME""")
s = s.replace("""        _record(rank, "train_start", epochs=EPOCHS,""",
"""        _record(rank, "pair_sampling", **pair_manifest)
        _record(rank, "train_start", epochs=EPOCHS,""")
p.write_text(s)
print('patched', arm, ratio)
