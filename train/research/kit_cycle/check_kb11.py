"""Independent KB11 tape audit. No simulator or production scorer imports."""
from hashlib import sha256
import json
import os
import sys
from unittest.mock import patch

import numpy as np

import check_kb10 as prior
from check_kb09 import trigger as contest
from check_kb10 import c, old

ROOT = c.ROOT/'kb11'
BASE = 639000000
PARENT = '619ff86cc7065e12834e388fe1403d6aab88e5a865004f32704cf96d56139584'
KB10 = '7a762d6ca6d7bb6698281436062339d33eb728648b41da4d272d8448264038d5'
FILES = ('KB11.md', 'kb11.py', 'kb11_metrics.py', 'check_kb11.py', 'check_kb11_score.py',
         'test_kb11.py', 'test_check_kb11.py', 'test_check_kb11_score.py')
ARMS = ('base', 'release')


def fixtures():
    with patch.object(prior, 'BASE', BASE):
        tasks = list(prior.fixtures())
    return iter(tasks)


def validate_plan(plan, pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest() == pin
    assert c.sha(prior.ROOT/'complete.json') == KB10
    receipt = c.load(prior.ROOT/'complete.json')
    assert receipt['pin'] == PARENT and receipt['report'] == c.sha(prior.ROOT/'report.json')
    source = c.load(prior.ROOT/'plan.json')
    prior.validate_plan(source, PARENT)
    files = dict(source['files'])
    for name in FILES:
        path = c.HERE/name
        files[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    expected = dict(source, study='KB11', parent=PARENT, kb10=KB10, files=files,
                    tasks=list(fixtures()), env=dict(source['env'], BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    assert c.canonical(plan) == c.canonical(expected)


def trigger(tape, kit):
    # KB09 selects the original contest. Examine exactly its successor, even
    # when a later contest might offer a different opportunity.
    t, _ = contest(tape, kit)
    if t < 0 or t+1 >= len(tape):
        return -1
    meteor, dash = kit.index(20), kit.index(2)
    if tuple(tape[t, 12:15]) != tuple(int(i == meteor) for i in range(3)):
        return -1
    row = tape[t+1]
    if tuple(row[6:9]) != tuple(kit) or row[2] != 0:
        return -1
    buttons = int(row[1])
    if not (buttons & (2 << meteor) and buttons & (2 << dash)):
        return -1
    released = buttons ^ (2 << meteor)
    return t+1 if int(row[22]) & (1 << released) else -1


def validate_pair(base, release, kit):
    a, b = base['tape'], release['tape']
    root = trigger(a, kit)
    if root == -1:
        assert (base['ticks'], base['outcome']) == (release['ticks'], release['outcome'])
        assert np.array_equal(a, b)
    else:
        assert len(b) > root and np.array_equal(a[:root], b[:root])
        # The pilot releases Meteor. Both players' telemetry can change here.
        expected = a[root].copy()
        expected[1] &= ~(2 << kit.index(20))
        assert np.array_equal(expected[:12], b[root, :12])
        assert np.array_equal(expected[22:], b[root, 22:])
    return root


def records(hashes):
    tasks = list(fixtures())
    assert {p.stem for p in ROOT.glob('*.npz')} == set(hashes) == {
        name+'_'+arm for name, *_ in tasks for arm in ARMS}
    for name, _, rival, order, kw, _ in tasks:
        raw = {}
        for arm in ARMS:
            stem = name+'_'+arm
            raw[arm] = prior.read(ROOT/(stem+'.npz'), hashes[stem])
        for j, m in enumerate(old.maps(kw['seed_base'])):
            kit = kw['a_kits'][j]
            for side in (0, 1):
                lane = 2*j+side
                games = {}
                for key, data in raw.items():
                    ticks = int(data['ticks'][lane])
                    games[key] = dict(tape=data['tape'][:(ticks+3)//4, lane], ticks=ticks,
                                      outcome=old.OUTCOMES[data['result'][lane]])
                root = validate_pair(games['base'], games['release'], kit)
                yield dict(rival=rival, map=m, side=side, order=order, kit=kit, root=root, **games)


def verify(pin, seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions required')
    from check_kb11_score import reconstruct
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
    return dict(pin=pin, seal=seal, report=receipt['report'], games=result['games'], all=result['groups']['all'])


if __name__ == '__main__':
    print(json.dumps(verify(*sys.argv[1:]), indent=2, allow_nan=False))
