from pathlib import Path

p = Path('stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq/tests/test_v63_collision.py')
s = p.read_text()
s = s.replace('from pathlib import Path\n\nimport numpy as np', 'from pathlib import Path\nfrom types import SimpleNamespace\n\nimport numpy as np')
add = r'''

def test_synthetic_5191_collision_groups_survive_cell_lock():
    """Real-scale 5,191/9,922 collision sample: L4 is assigned only per 3-code group."""
    n = 9922
    unique = 5191
    raw3 = np.empty((n, 3), dtype=np.int64)
    for item_id in range(n):
        value = item_id % unique
        raw3[item_id, 0] = (value >> 16) & 0xFF
        raw3[item_id, 1] = (value >> 8) & 0xFF
        raw3[item_id, 2] = value & 0xFF
    assert len(np.unique(raw3, axis=0)) == unique
    raw4 = T._extend_collisions(raw3, [256, 256, 256])
    assert len(np.unique(raw4, axis=0)) == n
    assert np.array_equal(raw4[:, :3], raw3)
    groups = {}
    for row, extended in zip(raw3.tolist(), raw4.tolist()):
        groups.setdefault(tuple(row), set()).add(int(extended[3]))
    assert all(len(values) == 2 for values in groups.values())

    arrays, _ = VT.build_target()
    target = SimpleNamespace(T0=arrays["T0"], T_kappa=arrays["T_kappa"],
                             phase_tokens=raw3[:, :2],
                             valid=np.ones(n, dtype=bool))
    locked = E.cell_locked_sid(raw4, target=target)
    assert np.array_equal(locked[:, :2], raw3[:, :2])
    assert len(np.unique(locked, axis=0)) == n
    assert E.g1_check(raw3, locked)["pass"]
    locked2 = E.cell_locked_sid(T._extend_collisions(raw3, [256, 256, 256]),
                                target=target)
    assert np.array_equal(locked, locked2)
'''
p.write_text(s.rstrip() + '\n' + add)

p = Path('stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq/tests/test_v63_target.py')
s = p.read_text()
needle = 'def test_target_movement_and_permutation():'
add = '''def test_target_digest_matches_identity():
    target = T.V63Target()
    identity = T.load_identity()
    assert target.digest == identity["target_digest"]
    assert target.tk_sha == identity["T_kappa_sha256"]
    assert target.digest != target.tk_sha


'''
s = s.replace(needle, add + needle, 1)
p.write_text(s)

p = Path('tools/stage2_runtime/service.py')
s = p.read_text()
s = s.replace('''        first_train = _first_record(metrics_path, "train_start") or {}
        receipt = {''', '''        protocol = _completion_protocol(metrics_path)
        receipt = {''')
s = s.replace('''            "world_size": int(first_train.get("world_size") or 0),
            "batch_size_per_rank": first_train.get("batch_size_per_rank"),
            "gradient_accumulation_steps": first_train.get("gradient_accumulation_steps"),
            "global_batch_size": first_train.get("global_batch_size"),
            "git_commit": _git_head(),''', '''            "world_size": protocol["world_size"],
            "batch_size_per_rank": protocol["batch_size_per_rank"],
            "gradient_accumulation_steps": protocol["gradient_accumulation_steps"],
            "global_batch_size": protocol["global_batch_size"],
            "git_commit": _git_head(),''')
needle = 'def _first_record(path: Path, event: str) -> dict | None:'
helper = '''def _completion_protocol(metrics_path: Path) -> dict:
    """Protocol fields come from the trainer's own train_start record, never the GPU probe."""
    first = _first_record(Path(metrics_path), "train_start") or {}
    return {
        "world_size": int(first.get("world_size") or 0),
        "batch_size_per_rank": first.get("batch_size_per_rank"),
        "gradient_accumulation_steps": first.get("gradient_accumulation_steps"),
        "global_batch_size": first.get("global_batch_size"),
    }


'''
s = s.replace(needle, helper + needle, 1)
p.write_text(s)
print('patched')
