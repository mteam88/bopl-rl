"""Fresh KS08 screen. Never access the interrupted KC14 reservation."""
from contextlib import contextmanager
import sys
from unittest.mock import patch

import check_kc15 as audit
import kc14 as previous

q = previous.runner
OUT = q.A/'kc15'
BASE = 643000000
T = '5815e1eaa4e7a8b165c6c139f54a46f4dfe2258d21192ec406d5b629ce3bd343'
PREVIOUS = '96ff673589d1ad9e94d5f599cf1e7196c7809e5bb6874dd2c1a9a90ec7303a94'
SCHEDULE = '295ee881a4841a750c1f6902782a343da72baf5f334efc5c554350440389fd2e'
FILES = ('KC15.md', 'kc15.py', 'check_kc15.py', 'test_kc15.py', 'kc15_support.py',
         'kc14_support.py', 'KC14_SUPPORT.md', 'test_kc14_support.py')
original = previous.freeze


def freeze(seal, training):
    q.need(seal == T and q.OUT == previous.OUT == OUT and q.BASE == previous.BASE == BASE, 'KC15 only')
    return dict(original(seal, training), study='KC15')


@contextmanager
def bind():
    # Recreate the original pin solely from design, closed inputs and immutable
    # controls. Keep their KC14 sidecar labels and change only the new panel.
    with previous.bind():
        q.need(q.digest(original(T, previous.TRAIN)) == PREVIOUS, 'prior inputs changed')
    with patch.multiple(previous, OUT=OUT, BASE=BASE, SCHEDULE=SCHEDULE,
                        FILES=previous.FILES+FILES, freeze=freeze), previous.bind(), audit.bind():
        q.need(q.freeze is freeze and q.launch.__globals__['OUT'] == OUT, 'runner binding')
        yield


def main(args):
    q.need(args and args[0] in ('design', 'check', 'launch', 'verify'), 'mode')
    if args[0] != 'design':
        q.need(args[1:2] == [T], 'training seal')
    if args[0] == 'launch':
        q.need(not OUT.exists() and not OUT.is_symlink(), 'reserved')
    with bind():
        if args[0] == 'check':
            import check_kc12
            with patch.object(check_kc12, 'validate_plan', audit.validate_plan):
                q.main(args)
        else:
            q.main(args)


if __name__ == '__main__':
    main(sys.argv[1:])
