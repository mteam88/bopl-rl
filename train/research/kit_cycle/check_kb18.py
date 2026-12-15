"""CPU-only reconstruction of the KB18 assignment and first-ready Beam edit."""
from hashlib import sha256
import json
import os
import sys
from unittest.mock import patch

import check_kb16 as parent
from check_kb16 import c, full, old

ROOT = c.ROOT/'kb18'
BASE = 650000000
PARENT = 'f9a457bf4b66d1c2cbce97c7ae528bdeaea9365b459fe596b0a23f6a37617798'
KB16 = 'e7a22f5c57115f67869fc92cf5da45a8049e6039917d19985f5ddd7ff98aa388'
SCHEDULE = '378dfbcc7e7f646dab748707004abf5a40ff56b70fd53cb11b30068aaee2b7f6'
FILES = ('KB18.md', 'kb18.py', 'kb18_metrics.py', 'check_kb18.py', 'check_kb18_score.py',
         'test_kb18.py', 'test_check_kb18.py', 'test_check_kb18_score.py')
ARMS = ('base', 'early')


def fixtures():
    with patch.object(parent, 'BASE', BASE):
        tasks = list(parent.fixtures())
    return iter(tasks)


def validate_plan(plan, pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest() == pin
    assert c.sha(parent.ROOT/'complete.json') == KB16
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
    expected = dict(source, study='KB18', parent=PARENT, kb16=KB16, tasks=tasks, files=files,
                    env=dict(source['env'], BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    assert c.canonical(plan) == c.canonical(expected)


def trigger(tape, kit):
    """The first observed Beam readiness after a natural Roll is the only candidate."""
    r = parent.trigger(tape, kit)
    roll, beam, platform = (kit.index(i) for i in (16, 28, 14))
    if r < 0 or tape[r, 12+roll] <= 0:
        return -1
    for t in range(r+1, min(len(tape), 150)):
        prev, row = tape[t-1], tape[t]
        if prev[12+beam] or prev[12+platform] or tuple(row[6:9]) != tuple(kit):
            return -1
        # Use only pre-step fields and the sampled action at t. Even a failed
        # readiness test precludes editing a later, more convenient packet.
        if row[9+beam]:
            if (not row[9+roll] and not row[9+platform] and row[22] == 65535
                    and row[2] == 0 and row[1] in (0, 1)):
                return t
            return -1
    return -1


def validate_pair(base, early, kit):
    root = trigger(base['tape'], kit)
    full.prior.validate_branch(dict(base, kit=kit), early, root, 28)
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
    from check_kb18_score import reconstruct
    result = reconstruct(records(receipt['batches']))
    old.compare(c.load(ROOT/'report.json'), result)
    assert c.sha(close) == seal and c.sha(ROOT/'report.json') == receipt['report']
    assert c.canonical(c.load(ROOT/'plan.json')) == c.canonical(plan)
    return dict(pin=pin, seal=seal, report=receipt['report'], games=result['games'], all=result['groups']['all'])


if __name__ == '__main__':
    print(json.dumps(verify(*sys.argv[1:]), indent=2, allow_nan=False))
