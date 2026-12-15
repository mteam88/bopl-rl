"""Independent KB14 assignment, single Roll request and full-game checks on CPU."""
from hashlib import sha256
import json
import os
import sys
from unittest.mock import patch

import check_kb10 as full
import check_kb13 as opening
from check_kb13 import c, old

ROOT = c.ROOT/'kb14'
BASE = 644000000
PARENT = '5714795d44c2d99f90f98ab8ac5aa20a6e4648cc9979b62cc45d6e922810fdff'
KB13 = 'aefdd5c2a7ebde0460fb3221167035d219b554c0efb136ef86a725a1aeb306e1'
KB10 = '619ff86cc7065e12834e388fe1403d6aab88e5a865004f32704cf96d56139584'
SCHEDULE = 'cc2eaf299def6faea84d50e1256c34b41b937c69a10ef8eccf135e1491b56986'
FILES = ('KB14.md', 'kb14.py', 'kb14_metrics.py', 'check_kb14.py', 'check_kb14_score.py',
         'test_kb14.py', 'test_kb14_metrics.py', 'test_check_kb14.py', 'test_check_kb14_score.py')
ARMS = ('base', 'early')


def fixtures():
    with patch.object(opening, 'BASE', BASE):
        tasks = [row for row in opening.fixtures() if row[1] == 'mixed' and '_counter_' in row[0]]
    return iter(tasks)


def validate_plan(plan, pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest() == pin
    assert c.sha(opening.ROOT/'complete.json') == KB13
    receipt = c.load(opening.ROOT/'complete.json')
    assert receipt['pin'] == PARENT and receipt['report'] == c.sha(opening.ROOT/'report.json')
    source = c.load(opening.ROOT/'plan.json')
    opening.validate_plan(source, PARENT)
    opening.parity(source, receipt)
    original = c.load(full.ROOT/'plan.json')
    full.validate_plan(original, KB10)
    files = dict(source['files'])
    for name, digest in original['files'].items():
        assert files.setdefault(name, digest) == digest
    for name in FILES:
        path = c.HERE/name
        files[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    tasks = list(fixtures())
    assert sha256(c.canonical(tasks)).hexdigest() == SCHEDULE
    expected = dict(source, study='KB14', parent=PARENT, kb13=KB13, tasks=tasks, files=files,
                    env=dict(source['env'], BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    for field in ('paths', 'models'):
        expected[field] = {key: source[field][key] for key in ('mixed', 'dc', 'r2')}
    assert c.canonical(plan) == c.canonical(expected)


def trigger(tape, kit):
    """Examine decision 31 once, before its activation counters are available."""
    if len(tape) <= 31:
        return -1
    row = tape[31]
    if tuple(row[6:9]) != tuple(kit) or row[9+kit.index(16)] != 1:
        return -1
    if row[2] != 0 or row[22] != 65535:
        return -1
    if any(int(code) & 14 for code in tape[:32, 1]) or tape[:31, 12:15].any():
        return -1
    return 31


def validate_pair(base, early, kit):
    root = trigger(base['tape'], kit)
    # KB09's single-bit checker preserves jump, the rival packet and all
    # pre-step inputs. No-change lanes must match through the terminal result.
    full.prior.validate_branch(dict(base, kit=kit), early, root, 16)
    return root


def records(hashes):
    # Keep the sealed KB10 archive decoder and change its assignment and edit only.
    assert ARMS == full.ARMS
    with patch.multiple(full, ROOT=ROOT, fixtures=fixtures, validate_pair=validate_pair):
        yield from full.records(hashes)


def verify(pin, seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions required')
    from check_kb14_score import reconstruct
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
