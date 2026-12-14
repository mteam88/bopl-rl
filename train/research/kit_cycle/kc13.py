"""KC13 uses fresh worlds and the closed KS07 actors. Never read KC12 results."""
from contextlib import contextmanager
import sys
from unittest.mock import patch

import check_kc13 as audit
import kc12 as q

OUT = q.A/'kc13'
BASE = 638000000
T = '4f5e7ce5a578f0b1a3753709b5c4bc5757a05f4516999d47b4ace4705c4848e8'
PREVIOUS = '62d0de6432a06d08a01909ff98d70562aaa0ab4d97a20229c861ea0ed6162657'
SCHEDULE = '075ed27958de6a8cb03f56cdc40abf24eb79cb49257c1c45e0d9366f4efcfe2e'
original = q.freeze


def freeze(seal, training):
    q.need(seal == T and q.OUT == OUT and q.BASE == BASE, 'KC13 only')
    plan = original(seal, training)
    plan['study'] = 'KC13'
    for name in ('KC13.md', 'kc13.py', 'check_kc13.py', 'test_kc13.py'):
        path = q.HERE/name
        plan['files'][str(path.relative_to(q.h.ROOT))] = q.h.sha(path)
    return plan


@contextmanager
def bind():
    # Reconstruct the pre-interruption design from fixed sources, weights and
    # controls. No game, plan or receipt from the interrupted directory is used.
    q.need(q.digest(original(T, q.TRAIN)) == PREVIOUS, 'prior inputs changed')
    with patch.multiple(q, OUT=OUT, BASE=BASE, SCHEDULE=SCHEDULE, freeze=freeze), audit.bind():
        q.need(q.main.__globals__['freeze'] is freeze and q.launch.__globals__['OUT'] == OUT,
               'runner binding')
        yield


def main(args):
    q.need(args and args[0] in ('design', 'check', 'launch', 'verify'), 'mode')
    if args[0] != 'design':
        q.need(args[1:2] == [T], 'training seal')
    if args[0] == 'launch':
        q.need(not OUT.exists() and not OUT.is_symlink(), 'reserved')
    with bind():
        q.main(args)


if __name__ == '__main__':
    main(sys.argv[1:])
