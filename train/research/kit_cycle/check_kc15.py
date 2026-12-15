"""Independent CPU reconstruction and phase checks on closed KC15 games."""
from contextlib import contextmanager
from hashlib import sha256
import json
import sys
from unittest.mock import patch

import check_kc14 as v
import kc14_phases as phases

ROOT = v.c.ROOT/'kc15'
BASE = 643000000
SEAL = '5815e1eaa4e7a8b165c6c139f54a46f4dfe2258d21192ec406d5b629ce3bd343'
PREVIOUS = '96ff673589d1ad9e94d5f599cf1e7196c7809e5bb6874dd2c1a9a90ec7303a94'
SCHEDULE = '295ee881a4841a750c1f6902782a343da72baf5f334efc5c554350440389fd2e'
FILES = ('KC15.md', 'kc15.py', 'check_kc15.py', 'test_kc15.py', 'kc15_support.py',
         'kc14_support.py', 'KC14_SUPPORT.md', 'test_kc14_support.py')
original_validate = v.validate_plan


def digest(obj):
    return sha256(v.c.canonical(obj)).hexdigest()


def validate_plan(plan, pin, seal):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert seal == SEAL and v.BASE == BASE and v.ROOT == ROOT
    assert plan['study'] == 'KC15' and digest(plan) == pin
    # Adapt the literal label for the inherited checker using KC15 fixtures.
    view = dict(plan, study='KC14')
    original_validate(view, digest(view), seal)
    # Independently reconstruct the predecessor digest with the prior assignment.
    files = dict(plan['files'])
    for name in FILES:
        del files['train/research/kit_cycle/' + name]
    with patch.object(v, 'BASE', 641000000):
        tasks = [v.task(*fx) for fx in v.fixtures()]
    view.update(files=files, tasks=tasks,
                env=dict(plan['env'], BOPL_RL_LOG_DIR=str(v.c.ROOT/'kc14/logs')),
                pilots=[[name, 'founder', 641500000 + 1000*i]
                        for i, name in enumerate(v.ACTORS + v.RIVALS)])
    assert digest(view) == PREVIOUS


@contextmanager
def bind():
    with patch.multiple(v, ROOT=ROOT, BASE=BASE, SCHEDULE=SCHEDULE,
                        FILES=v.FILES+FILES, validate_plan=validate_plan):
        yield


def main(args):
    if len(args) not in (3, 4) or args[0] != SEAL:
        raise ValueError('expected T P R [S]')
    with bind():
        report = v.verify(*args) if len(args) == 3 else phases.report(*args)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[1:])
