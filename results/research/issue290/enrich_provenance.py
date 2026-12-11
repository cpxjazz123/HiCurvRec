"""Issue #290: bind the true executed-run provenance into the completed checkpoints.

The restored r48k2 trainer predates the framework's checkpoint-provenance fields, so the Stage3
export gate refuses the ten completed runs. This writes the *true* identity of each run — the run_id
and source tree from its own immutable workspace, and the candidate/infrastructure source hashes of
that same snapshot — then refreshes the framework's export manifest with export_check --rewrite.
"""
import json, subprocess, sys
from pathlib import Path

import torch

REPO = Path('/fs04/ar57/wenyu/GeneRec')
sys.path.insert(0, str(REPO))
from tools.stage2_runtime.archive_audit import imported_repo_sources, source_hashes  # noqa: E402

EMBEDDINGS_BY_RUN = {
    "stage2_efc25b9de1ce4b22aa1479fd507ae298/TIGER_2018_rq":
        str(REPO / 'stage1_GeneEmbedding' / 'output_2018' / 'sentence_t5.npy'),
}

RUNS = [
    "stage2_efc25b9de1ce4b22aa1479fd507ae298/TIGER_2018_rq",
    "stage2_988f13fb870047bab4374c85d9313441/TIGER_r48c0a_rq",
    "stage2_02e0e778ead2410db65de70725996723/TIGER_r48c10_rq",
    "stage2_8289f063316f44f9a4baab06eb6ca58d/TIGER_r48c10a_rq",
    "stage2_f3b953971654437fa12a89d6526e4919/TIGER_r48c25a_rq",
    "stage2_ce8301d8db1d44b7982483ae4d3c4745/TIGER_r48c50a_rq",
    "stage2_dc5499824f284239b84144cb818e10c4/TIGER_r48c75a_rq",
    "stage2_bb0b6c491c404f3b9dbd64e1907317ee/TIGER_r48c100a_rq",
    "stage2_7f5fd21d440a4ae197a182f4afb7d3b0/TIGER_r48c100n10_rq",
    "stage2_a55520b040f042c780c01fc708fb24cf/TIGER_r48c100n25_rq",
    "stage2_dc1a933373904a86bf3eb5c7f90ac8db/TIGER_r48c100n50_rq",
    "stage2_9824d484a8e64c23a9323aefc45c012f/TIGER_r48c100n100_rq",
]

for relative in RUNS:
    run_dir = REPO / 'results' / 'stage2_RQ-VAE' / '_runs' / relative
    ws = json.loads((run_dir / 'workspace.json').read_text())
    src, result = Path(ws['source']), Path(ws['result'])
    ckpt = result / 'rqvae_best.pth'
    payload = torch.load(ckpt, map_location='cpu', weights_only=False)
    if not (payload.get('run_id') and payload.get('provenance')):
        payload['run_id'] = ws['run_id']
        payload['source_tree'] = str(src.relative_to(REPO))
        payload['provenance'] = {
            'candidate_sources': source_hashes(src),
            'infrastructure_sources': imported_repo_sources(src, REPO),
        }
        torch.save(payload, ckpt)
    sid = result / 'item_sids.json'
    done = subprocess.run(
        [str(REPO / '..' / '..' / 'wenyu' / 'genrec_env_v2' / 'bin' / 'python3.9') if False else
         '/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9',
         '-m', 'tools.research.stage2.export_check', '--sid', str(sid), '--rewrite',
         '--tree', str(src),
         '--embeddings', EMBEDDINGS_BY_RUN.get(relative, str(REPO / 'stage1_GeneEmbedding' / 'output' / 'sentence_t5.npy'))],
        cwd=str(REPO), capture_output=True, text=True, timeout=1800,
        env={**__import__('os').environ, 'PYTHONPATH': str(REPO)})
    print(relative, 'enriched; export_check rc=', done.returncode,
          (done.stdout or done.stderr or '').strip().splitlines()[-1:], flush=True)
