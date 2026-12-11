"""Local per-user reduction helpers shared by the historical Issue256 scripts."""
from __future__ import annotations

import math


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def remeasure_test(shards):
    """Four disjoint persisted shards; global user weighting, rank zero is first."""
    _require(len(shards) == 4 and sorted(s['rank'] for s in shards) == [0, 1, 2, 3],
             'missing or duplicate test rank')
    ranks = []
    for shard in shards:
        users = shard['per_user']
        _require(type(shard['n_eval']) is int and shard['n_eval'] == len(users) and users,
                 'per-user population differs from shard denominator')
        _require([row['local_row_index'] for row in users] == list(range(len(users))),
                 'missing or duplicate local evaluation row')
        for row in users:
            rank = row['target_rank']
            _require(rank is None or type(rank) is int and 0 <= rank < 20,
                     'invalid zero-based target rank')
            ranks.append(rank)
    result = {'n_eval': len(ranks)}
    for k in (5, 10):
        hits = [rank for rank in ranks if rank is not None and rank < k]
        result['test_recall@%d' % k] = len(hits) / len(ranks)
        result['test_ndcg@%d' % k] = math.fsum(1 / math.log2(rank + 2) for rank in hits) / len(ranks)
    return result


def reconcile_per_user(shards, *, expected_users):
    _require(type(expected_users) is int and expected_users > 0, 'invalid full test user population')
    actual = remeasure_test(shards)
    _require(actual['n_eval'] == expected_users, 'full per-user evaluation population differs')
    for shard in shards:
        expected = len(range(shard['rank'], expected_users, 4))
        _require(shard['n_eval'] == expected, 'rank-local original strided user population differs')
    return actual
