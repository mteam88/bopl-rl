"""KC14_SUPPORT.md, descriptive only. Use on a verified closed panel."""
from collections import defaultdict
from itertools import permutations
import json
import os
from pathlib import Path
import sys

import numpy as np

import check_kc14 as audit

TRAINING = '5815e1eaa4e7a8b165c6c139f54a46f4dfe2258d21192ec406d5b629ce3bd343'
PIN = '96ff673589d1ad9e94d5f599cf1e7196c7809e5bb6874dd2c1a9a90ec7303a94'
ORDERS = tuple(permutations((16, 28, 14)))
COUNTERS = ((3, 2, 10), (4, 2, 30))
LABELS = ('added_only', 'lost_only', 'both', 'neither')
EXPECTED = {'dc': (1014, 190, 114, 914), 'k2': (970, 182, 106, 974),
            'all': (1984, 372, 220, 1888)}


def changes(tables):
    def ids(arm, order):
        rows = [r[3:] for r in tables[arm] if tuple(r[:3]) == order and tuple(r[3:]) not in COUNTERS]
        assert len(rows) == 12
        return {i for row in rows for i in row}

    result = {}
    for order in ORDERS:
        a, b = ids('mixed', order), ids('coverage', order)
        result[order] = b-a, a-b
    assert [sum(len(v[j]) for v in result.values()) for j in (0, 1)] == [45, 10]
    return result


def label(enemy, change):
    added, lost = change
    if added.intersection(enemy):
        return 'both' if lost.intersection(enemy) else 'added_only'
    return 'lost_only' if lost.intersection(enemy) else 'neither'


def ratio(totals, counts):
    """Map-level sums in percentage points, including maps with no such start."""
    assert totals.shape == counts.shape == (124,) and counts.sum() > 0
    mean = totals.sum()/counts.sum()
    error = (totals - counts*mean).std(ddof=1) * np.sqrt(124)/counts.sum()
    return [float(mean), float(1.96*error)]


def paired_worlds(stream, change):
    worlds, paired = {}, defaultdict(dict)
    for family, actor, rival, rows in stream:
        if family != 'roll' or actor not in ('mixed', 'coverage'):
            continue
        for row in rows:
            seat, order = row['side'], tuple(row['a_kit'])
            enemy = tuple(row['kits'][:3] if seat else row['kits'][3:])
            if enemy == COUNTERS[0]:
                continue
            seed = row['seed']
            world = row['map'], rival, enemy
            assert worlds.setdefault(seed, world) == world
            pair = paired[seed, order, seat]
            assert actor not in pair
            pair[actor] = {'a': 100, 'draw': 50, 'b': 0}[row['outcome']]
    assert len(worlds) == 372 and len(paired) == 4464
    for seed, (m, rival, enemy) in sorted(worlds.items()):
        values = defaultdict(list)
        for order in ORDERS:
            key = label(enemy, change[order])
            for side in (0, 1):
                pair = paired[seed, order, side]
                assert set(pair) == {'mixed', 'coverage'}
                values[key].append(pair['coverage']-pair['mixed'])
        yield m, rival, values


def summarize(worlds, score):
    groups = {}
    for panel, expected in EXPECTED.items():
        counts = np.zeros((4, 124), dtype=int)
        totals = np.zeros_like(counts)
        eligible = np.zeros(124, dtype=int)
        swing = np.zeros(124)
        for m, rival, values in worlds:
            if panel not in ('all', rival):
                continue
            for j, key in enumerate(LABELS):
                counts[j, m] += len(values.get(key, ()))
                totals[j, m] += sum(values.get(key, ()))
            if 'added_only' in values and 'neither' in values:
                eligible[m] += 1
                swing[m] += np.mean(values['added_only']) - np.mean(values['neither'])
        assert tuple(counts.sum(1)) == expected
        mass = counts.sum(0)
        if panel == 'all':
            assert (mass == 36).all() and eligible.sum() == 355
            official = score['groups']['roll/random']['coverage']['minus_pp']['mixed']
        else:
            assert sorted(mass) == [12]*62 + [24]*62
            official = score['rival_random_pp'][panel]
        full = ratio(totals.sum(0), mass)
        np.testing.assert_allclose(full, official, atol=1e-10, rtol=0)
        cells = {key: dict(starts=int(n.sum()), maps=int(np.count_nonzero(n)),
                           effect_pp=ratio(x, n), contribution_pp=ratio(x, mass))
                 for key, x, n in zip(LABELS, totals, counts, strict=True)}
        assert abs(sum(v['contribution_pp'][0] for v in cells.values()) - full[0]) < 1e-10
        groups[panel] = dict(starts=int(mass.sum()), effect_pp=full, cells=cells,
                             eligible_worlds=int(eligible.sum()), eligible_maps=int(np.count_nonzero(eligible)),
                             within_world_added_minus_neither_pp=ratio(swing, eligible))
    return groups


def report(training, pin, receipt, score):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions enabled')
    assert (training, pin) == (TRAINING, PIN)
    root = audit.ROOT
    assert audit.c.sha(root/'score.json') == score
    audit.verify(training, pin, receipt)
    assert audit.c.sha(audit.KS/'plan.json') == audit.ALLOCATION
    tables = audit.c.load(audit.KS/'plan.json')['spec']['tables']
    plan, closure, result = [audit.c.load(root/(k+'.json')) for k in ('plan', 'receipt', 'score')]
    stream = audit.batches(root, plan, closure)
    groups = summarize(list(paired_worlds(stream, changes(tables))), result)
    assert audit.c.sha(root/'receipt.json') == receipt and audit.c.sha(root/'score.json') == score
    assert audit.c.sha(audit.KS/'complete.json') == training
    return dict(training=training, pin=pin, receipt=receipt, score=score,
                source=audit.c.sha(Path(__file__)), groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
