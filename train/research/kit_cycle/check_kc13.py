"""Independent verification and phase report for a complete KC13 only."""
from contextlib import contextmanager
from hashlib import sha256
import json
import sys
from unittest.mock import patch

import check_kc12 as v
import kc12_phases as phases

ROOT = v.c.ROOT/'kc13'
BASE = 638000000
SEAL = '4f5e7ce5a578f0b1a3753709b5c4bc5757a05f4516999d47b4ace4705c4848e8'
PREVIOUS = '62d0de6432a06d08a01909ff98d70562aaa0ab4d97a20229c861ea0ed6162657'
original_validate = v.validate_plan


def digest(obj):
    return sha256(v.c.canonical(obj)).hexdigest()


def validate_plan(plan, pin, seal):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert seal == SEAL and v.BASE == BASE and v.ROOT == ROOT
    assert plan['study'] == 'KC13' and digest(plan) == pin
    # The legacy validator checks a literal label. Adapt only that field in
    # memory. Its independent fixtures and file checks use the new seed and root.
    view = dict(plan, study='KC12')
    original_validate(view, digest(view), seal)
    # Project back to the registered input digest using independent prior
    # fixtures, never by opening the interrupted reservation.
    files = dict(plan['files'])
    for name in ('KC13.md', 'kc13.py', 'check_kc13.py', 'test_kc13.py'):
        del files['train/research/kit_cycle/' + name]
    with patch.object(v, 'BASE', 636000000):
        tasks = [v.task(*fx) for fx in v.fixtures()]
    view.update(files=files, tasks=tasks,
                env=dict(plan['env'], BOPL_RL_LOG_DIR=str(v.c.ROOT/'kc12/logs')),
                pilots=[[name, 'founder', 636500000 + 1000*i]
                        for i, name in enumerate(v.ACTORS + v.RIVALS)])
    assert digest(view) == PREVIOUS


@contextmanager
def bind():
    with patch.multiple(v, ROOT=ROOT, BASE=BASE, validate_plan=validate_plan):
        yield


def main(args):
    if len(args) not in (3, 4) or args[0] != SEAL:
        raise ValueError('expected T P R [S]')
    with bind():
        report = v.verify(*args) if len(args) == 3 else phases.report(*args)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[1:])
