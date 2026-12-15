"""CPU-only reconstruction of the KB16 assignment and first-request edit."""
from hashlib import sha256
import json
import os
import sys
from unittest.mock import patch

import check_kb15 as parent
from check_kb15 import c, full, old, trigger

ROOT = c.ROOT/'kb16'
BASE = 648000000
PARENT = '11ddba3681d90730fbb9c169603c36f5551efa2a4c9dfac5beacfaa1ac351afc'
KB15 = '7faaddfe26774febe2fabec48f144c9dba8c28fa46b36c6e0c4898a97957b8b9'
SCHEDULE = '1f8c3676858ec86d04145f41db6ea3747184ff76e79b5f5417849b8a4f5ae44e'
FILES = ('KB16.md', 'kb16.py', 'kb16_metrics.py', 'check_kb16.py', 'check_kb16_score.py',
         'test_kb16.py', 'test_check_kb16.py', 'test_check_kb16_score.py')
ARMS = ('base', 'early')


def fixtures():
    with patch.object(parent, 'BASE', BASE):
        tasks = list(parent.fixtures())
    return iter(tasks)


def validate_plan(plan, pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest() == pin
    assert c.sha(parent.ROOT/'complete.json') == KB15
    receipt = c.load(parent.ROOT/'complete.json')
    assert receipt['pin'] == PARENT and receipt['report'] == c.sha(parent.ROOT/'report.json')
    source = c.load(parent.ROOT/'plan.json')
    parent.validate_plan(source, PARENT)
    files = dict(source['files'])
    for name in FILES:
        path = c.HERE/name
        files[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    tasks = list(fixtures())
    assert sha256(c.canonical(tasks)).hexdigest() == SCHEDULE
    expected = dict(source, study='KB16', parent=PARENT, kb15=KB15, tasks=tasks, files=files,
                    env=dict(source['env'], BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    assert c.canonical(plan) == c.canonical(expected)


def validate_pair(base, early, kit):
    """Use KB15 eligibility unchanged. Omit only Roll, including on multi-button draws."""
    a, b = base['tape'], early['tape']
    root = trigger(a, kit)
    if root == -1:
        assert (base['ticks'], base['outcome']) == (early['ticks'], early['outcome'])
        assert a.tobytes() == b.tobytes()
        return root
    assert root < len(b) and a[:root].tobytes() == b[:root].tobytes()
    before = a[root].tolist()
    before[1] ^= 2 << kit.index(16)
    assert before[1] & 14 and (before[22] >> before[1]) & 1
    assert before[:12] == b[root, :12].tolist() and before[22:] == b[root, 22:].tolist()
    return root


def records(hashes):
    assert full.ARMS == ARMS
    with patch.multiple(full, ROOT=ROOT, fixtures=fixtures, validate_pair=validate_pair):
        yield from full.records(hashes)


def verify(pin, seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions required')
    close = ROOT/'complete.json'
    assert c.sha(close) == seal
    receipt, plan = c.load(close), c.load(ROOT/'plan.json')
    assert set(receipt) == {'pin', 'batches', 'report'} and receipt['pin'] == pin
    validate_plan(plan, pin)
    assert c.sha(ROOT/'report.json') == receipt['report']
    from check_kb16_score import reconstruct
    result = reconstruct(records(receipt['batches']))
    old.compare(c.load(ROOT/'report.json'), result)
    assert c.sha(close) == seal and c.sha(ROOT/'report.json') == receipt['report']
    assert c.canonical(c.load(ROOT/'plan.json')) == c.canonical(plan)
    return dict(pin=pin, seal=seal, report=receipt['report'], games=result['games'], all=result['groups']['all'])


if __name__ == '__main__':
    print(json.dumps(verify(*sys.argv[1:]), indent=2, allow_nan=False))
