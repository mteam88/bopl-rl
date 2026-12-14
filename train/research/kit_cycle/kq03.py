"""KQ03 fresh reservation only. Do not open KQ02 artifacts."""
from unittest.mock import patch
import sys

import kq02 as q

T = 'e763bac2618933932c7c30cfbf70471d324e8a305040ab47381ca2afe6b93e50'
OUT = q.A/'kq03'
SCHEDULE = '829dda010473eb5f10b728c079a98c13957fd8db1975c1cefaa7867d14084d65'
ORIGINAL = q.freeze


def freeze(seal,training):
    q.need(seal==T and q.OUT==OUT and q.BASE==625000000,'KQ03 only')
    plan = ORIGINAL(seal,training)
    plan['study'] = 'KQ03'
    for name in ('KQ03.md','kq03.py','check_kq03.py','test_kq03.py'):
        path = q.HERE/name
        plan['files'][str(path.relative_to(q.h.ROOT))] = q.h.sha(path)
    return plan


def bind():
    return patch.multiple(q,OUT=OUT,BASE=625000000,SCHEDULE=SCHEDULE,freeze=freeze)


def main(args):
    with bind():
        q.need(q.main.__globals__['freeze'] is freeze and q.launch.__globals__['OUT']==OUT,'binding')
        q.main(args)


if __name__=='__main__':
    main(sys.argv[1:])
