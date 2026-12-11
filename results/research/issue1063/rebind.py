"""Rebind the completed v26 checkpoint to a source snapshot containing the export hook.

No training and no weight change: the state dict is copied and only provenance
metadata is added.  This is the existing rebind path used when a launched run's
source predates a tree-side export adapter.
"""
from __future__ import annotations
import json, shutil, subprocess, sys
from pathlib import Path
import torch

REPO = Path('.').resolve()
sys.path.insert(0, str(REPO))
from tools.mcp_shared.core import save_state
from tools.stage2_runtime import run_workspace
from tools.stage2_runtime.archive_audit import (
    create_binding, imported_repo_sources, sha256, source_hashes, validate_binding,
)

arm = 'TIGER_2018_graphrecip_v26_l1assign_rq'
tree = REPO / 'stage2_RQ-VAE' / arm
old = REPO / 'results/stage2_RQ-VAE/_runs/stage2_7a169845aa734ff5b53e7fd3714c32dc' / arm / 'result'
sid_sha = sha256(old / 'item_sids.json')
run_id = 'stage2_rebind_' + sid_sha[:12]
while (REPO / 'results/stage2_RQ-VAE/_runs' / run_id).exists():
    run_id += '_2'
run = run_workspace.freeze_run(REPO, tree, run_id, arm)
source, result = Path(run['source']), Path(run['result'])
for name in ('item_sids.json', 'sids_for_hgrec.npy', 'graphcoord_head.pth',
             'graphcoord_head.json', 'graphcoord_summary.json', 'export_manifest.json'):
    if (old / name).is_file():
        shutil.copy2(old / name, result / name)
payload = torch.load(old / 'rqvae_best.pth', map_location='cpu', weights_only=False)
payload['run_id'] = run_id
payload['source_tree'] = str(source)
payload['provenance'] = {
    'candidate_sources': source_hashes(source),
    'infrastructure_sources': imported_repo_sources(source, REPO),
}
checkpoint = result / 'rqvae_best.pth'
torch.save(payload, checkpoint)
sid = result / 'item_sids.json'
manifest = result / 'export_manifest.json'
cmd = [sys.executable, '-m', 'tools.stage2_identity.export_check',
       '--sid', str(sid), '--tree', str(source), '--manifest', str(manifest),
       '--rewrite', '--print-json']
done = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                      env={**__import__('os').environ, 'PYTHONPATH': str(REPO)})
if done.returncode:
    raise SystemExit('export check failed: ' + (done.stderr or done.stdout)[-2000:])
manifest_payload = json.loads(manifest.read_text())
binding = result / 'archive_binding.json'
create_binding(source, checkpoint, sid, manifest, output=binding, repo=REPO)
receipt, _ = validate_binding(binding, sid, checkpoint, source)
assert receipt['run_id'] == run_id
run2 = run_workspace.load_run(REPO, run_id, arm)
save_state('stage2__' + arm, {
    'status': 'completed', 'run_id': run_id, 'arm': arm,
    'source_tree': run2['source'], 'entrypoint': run2['entry'],
    'result_dir': run2['result'], 'logs': run2['logs'],
    'repaired': 'rebound after the export adapter was added to the tree; weights unchanged',
})
print(json.dumps({
    'run_id': run_id, 'source': str(source), 'result': str(result),
    'sid': str(sid), 'sid_sha256': sha256(sid),
    'checkpoint_sha256': sha256(checkpoint),
    'export_manifest': str(manifest), 'manifest': manifest_payload,
    'binding': str(binding), 'binding_sha256': sha256(binding),
}, indent=2))
