"""CPU-only reconstruction of the KB15 assignment and first-request edit."""
from hashlib import sha256
import json
import os
import sys
from unittest.mock import patch

import check_kb14 as parent
from check_kb14 import c, full, old

ROOT = c.ROOT/'kb15'
BASE = 645000000
PARENT = '26438da48fdaf4e6c775774d2731f8c0ca6ad0950b008c3a7197f2e2d78f8a04'
KB14 = 'd41df0b63707b922402e023d59de35abb6d03dbf32b09c8c9b6566d92c4eb29e'
SCHEDULE = '80f2dccddef321590325bdf4228d34053245e83f3200bf9983697d8ac1f55097'
FILES = ('KB15.md', 'kb15.py', 'kb15_metrics.py', 'check_kb15.py', 'check_kb15_score.py',
         'test_kb15.py', 'test_check_kb15.py', 'test_check_kb15_score.py')
ARMS = ('base', 'early')


def fixtures():
    with patch.object(parent, 'BASE', BASE):
        tasks = list(parent.fixtures())
    return iter(tasks)


def validate_plan(plan, pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest() == pin
    assert c.sha(parent.ROOT/'complete.json') == KB14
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
    expected = dict(source, study='KB15', parent=PARENT, kb14=KB14, tasks=tasks, files=files,
                    env=dict(source['env'], BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    assert c.canonical(plan) == c.canonical(expected)


def trigger(tape, kit):
    """An ineligible first request precludes any later edit, even if it never fired."""
    slot = kit.index(16)
    roll = 2 << slot
    timers = tuple(int(i == slot) for i in range(3))
    for t, row in enumerate(tape[:60]):
        request = int(row[1]) & 14
        if request:
            if (t >= 31 and request & roll and request != roll and row[2] == 0
                    and row[22] == 65535 and tuple(row[6:9]) == tuple(kit)
                    and tuple(row[9:12]) == timers):
                return t
            return -1
        # Only previous activations count. The current request is decided above.
        if row[12:15].any():
            return -1
    return -1


def validate_pair(base, early, kit):
    root = trigger(base['tape'], kit)
    full.prior.validate_branch(dict(base, kit=kit), early, root, 16)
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
    from check_kb15_score import reconstruct
    result = reconstruct(records(receipt['batches']))
    old.compare(c.load(ROOT/'report.json'), result)
    assert c.sha(close) == seal and c.sha(ROOT/'report.json') == receipt['report']
    assert c.canonical(c.load(ROOT/'plan.json')) == c.canonical(plan)
    return dict(pin=pin, seal=seal, report=receipt['report'], games=result['games'], all=result['groups']['all'])


if __name__ == '__main__':
    print(json.dumps(verify(*sys.argv[1:]), indent=2, allow_nan=False))
