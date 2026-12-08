import sys,json
from pathlib import Path
import numpy as np
TREE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TREE))
import riccikernel as K
def test_block_weights():
    d=json.loads((TREE/'target_identity.json').read_text()); c=np.array(d['curvatures'])
    assert np.allclose(d['block_weights'],1+np.abs(c))
    assert np.allclose(1+np.abs(np.zeros(4)),np.ones(4))
