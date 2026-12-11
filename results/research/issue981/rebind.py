"""Rebind the completed direct post-hoc fit into an immutable _runs workspace.

Same steps as tools.stage2_runtime.rebind_top_level_run, minus its Stage3-final step
(no Stage3 generation exists yet). No retraining, no re-export.
"""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import torch

REPO = Path('.').resolve()
sys.path.insert(0, str(REPO))
from tools.stage2_runtime import run_workspace
from tools.stage2_runtime.archive_audit import (create_binding, imported_repo_sources,
                                          sha256, source_hashes, validate_binding)

arm = 'TIGER_2018_flexcode_rq'
tree = REPO / 'stage2_RQ-VAE' / 'reproduce' / arm
old_result = REPO / 'results' / 'stage2_RQ-VAE' / arm
old_sid = old_result / 'item_sids.json'
old_checkpoint = old_result / 'rqvae_best.pth'
old_export = old_result / 'export_manifest.json'
for path in (old_sid, old_checkpoint, old_export):
    if not path.is_file():
        raise SystemExit('missing necessary input: ' + str(path))
sid_sha = sha256(old_sid)
run_id = 'stage2_rebind_' + sid_sha[:12]
base = run_workspace._paths(REPO, run_id, arm)
if Path(base['workspace']).exists():
    run_id += '_2'
run = run_workspace.freeze_run(REPO, tree, run_id, arm)
source, result = Path(run['source']), Path(run['result'])
for name in ('sids_for_hgrec.npy','stage2_metrics'):
    if (old_result / name).is_file():
        shutil.copytree(old_result / name, result / name) if (old_result / name).is_dir() else shutil.copy2(old_result / name, result / name)
shutil.copy2(old_sid, result / 'item_sids.json')
payload = torch.load(old_checkpoint, map_location='cpu', weights_only=False)
payload['run_id'] = run_id
payload['source_tree'] = str(source)
payload['provenance'] = {
    'candidate_sources': source_hashes(source),
    'infrastructure_sources': imported_repo_sources(source, REPO),
}
new_checkpoint = result / 'rqvae_best.pth'
torch.save(payload, new_checkpoint)
manifest = json.loads(old_export.read_text())
manifest.update({
    'tree': str(source), 'checkpoint': str(new_checkpoint),
    'checkpoint_sha256': sha256(new_checkpoint),
    'sid': str(result / 'item_sids.json'),
    'sid_sha256': sha256(result / 'item_sids.json'),
})
new_export = result / 'export_manifest.json'
new_export.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
binding = result / 'archive_binding.json'
create_binding(source, new_checkpoint, result / 'item_sids.json', new_export,
               output=binding, repo=REPO)
validate_binding(binding, result / 'item_sids.json', new_checkpoint, source)
print(json.dumps({'arm': arm, 'run_id': run_id, 'source': str(source),
                  'result': str(result), 'checkpoint_sha256': sha256(new_checkpoint),
                  'sid_sha256': sha256(result / 'item_sids.json'),
                  'binding': str(binding)}, indent=2))
