"""KB03 replaces the zero-game KB02 reservation with fresh streams."""
from pathlib import Path
from unittest.mock import patch
import sys

import threat as t
from threat import b, h, need, r, digest

OUT = t.A/'kb03'
BASE = 619000000


def spec():
    with patch.multiple(t,OUT=OUT,BASE=BASE):
        plan = t.spec()
    plan['sources']['release.py'] = h.sha(Path(__file__))
    return plan


def main():
    plan = spec()
    pin = digest(plan)
    # spec is a keyword in patch.multiple, so bind that function separately.
    with patch.object(b,'spec',spec), patch.multiple(
            b,OUT=OUT,MODELS=t.MODELS,BASE=BASE,Trace=t.Release,verify=t.verify):
        need(plan==b.spec() and b.launch.__globals__['spec'] is spec,'binding')
        need(b.OUT==OUT and b.Trace is t.Release and b.verify is t.verify,'dispatch')
        for opts in plan['tasks']:
            rows = h.schedule(opts)
            need(len(rows)==248 and all(x['a_kit']==r.FILM[0] and
                 x['kits']==(r.COUNTER[0]+r.FILM[0] if x['side'] else r.FILM[0]+r.COUNTER[0])
                 for x in rows),'schedule')
        if sys.argv[1:]==['check']:
            print(pin)
        elif sys.argv[1:]==['launch',pin]:
            b.launch(plan)
        else:
            need(sys.argv[1:]==['verify',pin,h.sha(OUT/'complete.json')],'seal')
            report = t.verify(plan)
            need(report==h.read(OUT/'complete.json'),'report')
            print(t.json.dumps(report['summary']))


if __name__=='__main__':
    main()
