"""Independent KB12 assignment, single-button tape and paired score checks."""
from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
import os
from statistics import mean, stdev
import sys
from unittest.mock import patch

import check_kb11 as prior
from check_kb11 import c, old
from check_kb11_score import MAPS, ORDERS, RIVALS, observe, points, summarize

ROOT = c.ROOT/'kb12'
PARENT = '4e6de1cafa20ccc857c75f88e42e6e8a4e40b963cb19c2e2770bb0f9ea715df0'
KB11 = 'bd6b55cbdd2d3249b2a8ab502828b29ccf90ef0927f5580919170cdaa89e5c2c'
FILES = ('KB12.md', 'kb12.py', 'kb12_metrics.py', 'check_kb12.py',
         'test_kb12.py', 'test_kb12_metrics.py', 'test_check_kb12.py')


def fixtures():
    tasks = []
    for panel in range(3):
        with patch.object(prior, 'BASE', 640000000+10000*panel):
            for task in prior.fixtures():
                if task[3] in (2, 3):
                    tasks.append([f'p{panel}_'+task[0], *task[1:]])
    return iter(tasks)


def validate_plan(plan, pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest() == pin
    assert c.sha(prior.ROOT/'complete.json') == KB11
    receipt = c.load(prior.ROOT/'complete.json')
    assert receipt['pin'] == PARENT and receipt['report'] == c.sha(prior.ROOT/'report.json')
    source = c.load(prior.ROOT/'plan.json')
    prior.validate_plan(source, PARENT)
    files = dict(source['files'])
    for name in FILES:
        path = c.HERE/name
        files[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    expected = dict(source, study='KB12', parent=PARENT, kb11=KB11, files=files,
                    tasks=list(fixtures()), env=dict(source['env'], BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    assert c.canonical(plan) == c.canonical(expected)


def records(hashes):
    # Materialize before patching the inherited reader's fixture function.
    tasks = list(fixtures())
    lanes = ((int(name[1]), rival, order, level, side)
             for name, _, rival, order, kw, _ in tasks
             for level in old.maps(kw['seed_base']) for side in (0, 1))
    with patch.multiple(prior, ROOT=ROOT, fixtures=lambda: iter(tasks)):
        for assignment, row in zip(lanes, prior.records(hashes), strict=True):
            assert assignment[1:] == (row['rival'], row['order'], row['map'], row['side'])
            yield dict(row, panel=assignment[0])


def estimate(values):
    # Half points. Each map has three panels, two opponents and two seats per order.
    scale = 50 / 12
    return [scale * mean(values), 1.96 * scale * stdev(values) / sqrt(MAPS)]


def reconstruct(stream):
    if not __debug__:
        raise RuntimeError('assertions required')
    assigned = set()
    groups = defaultdict(list)
    splits = defaultdict(list)
    contrast = [0] * MAPS
    for row in stream:
        m, panel, rival, side, order, t = (row[k] for k in ('map', 'panel', 'rival', 'side', 'order', 'root'))
        assert all(type(x) is int for x in (m, panel, side, order, t))
        assert 0 <= m < MAPS and 0 <= panel < 3 and rival in RIVALS and side in (0, 1)
        assert order in (2, 3) and tuple(row['kit']) == ORDERS[order]
        key = m, panel, rival, side, order
        assert key not in assigned
        assigned.add(key)
        arms = observe(row)
        label = f'order{order}'
        for group in ('all', rival, f'seat{side}', label, label+'/'+rival):
            groups[group].append((m, t != -1, arms))
        if t != -1:
            requested = int(row['base']['tape'][t, 1]) & (2 << ORDERS[order].index(9))
            a, b = points(arms['base']), points(arms['release'])
            contrast[m] += (b[0]-a[0]) * (1 if order == 3 else -1)
            splits[label, 'yes' if requested else 'no'].append((m, b[0]-a[0], b[3]-a[3], b[4]-a[4]))
    assert len(assigned) == 2976 and len(groups) == 11
    result = {label: summarize(rows) for label, rows in groups.items()}
    for label in ('order2', 'order3'):
        by_request = result[label]['rock_request'] = {}
        for request in ('yes', 'no'):
            rows = splits[label, request]
            part = by_request[request] = dict(edits=len(rows))
            for i, field in enumerate(('delta_pp', 'dash_pp', 'rock_pp'), 1):
                values = [0] * MAPS
                for item in rows:
                    values[item[0]] += item[i]
                part[field] = estimate(values)
        assert sum(part['edits'] for part in by_request.values()) == result[label]['edits']
    return dict(games=2*len(assigned), groups=result, order3_minus_2_pp=estimate(contrast))


def verify(pin, seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions required')
    close = ROOT/'complete.json'
    assert c.sha(close) == seal
    receipt, plan = c.load(close), c.load(ROOT/'plan.json')
    assert set(receipt) == {'pin', 'batches', 'report'} and receipt['pin'] == pin
    validate_plan(plan, pin)
    assert c.sha(ROOT/'report.json') == receipt['report']
    result = reconstruct(records(receipt['batches']))
    old.compare(c.load(ROOT/'report.json'), result)
    assert c.sha(close) == seal and c.sha(ROOT/'report.json') == receipt['report']
    assert c.canonical(c.load(ROOT/'plan.json')) == c.canonical(plan)
    return dict(pin=pin, seal=seal, report=receipt['report'], games=result['games'],
                all=result['groups']['all'], order3=result['groups']['order3'],
                order3_minus_2_pp=result['order3_minus_2_pp'])


if __name__ == '__main__':
    print(json.dumps(verify(*sys.argv[1:]), indent=2, allow_nan=False))
