"""KC02 evaluation only. Preserve all KC01 inputs and the aborted reservation."""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

import panel as q

OLD = q.DEST
DEST = q.OUT/'fresh'
BASE = 613000000
OLD_PIN = '43b7e77ce2f7d67f8421f2bbed08d6e004f0889904e72ff72f540498e91e8ea4'
TRAIN = '1a5971d956e735559293465471c54b5182750acc269c9ede1b6edd621a6cc3c1'
original, guard = q.freeze, q.r.guard


def freeze(seal):
    q.need(seal==TRAIN and not (OLD/'receipt.json').exists() and not (OLD/'score.json').exists(),
           'unexpected allocation')
    q.need(q.digest(q.h.read(OLD/'plan.json'))==OLD_PIN,'aborted plan')
    plan = original(seal)
    plan['aborted'] = {f.name:q.h.sha(f) for f in sorted(OLD.glob('*.jsonl'))}
    q.need(len(plan['aborted'])==4,'quarantine')
    plan['sources']['fresh.py'] = q.h.sha(Path(__file__))
    return plan


def ready(out):
    deadline = time.monotonic()+120
    while True:
        q.need(not (OLD/'PAUSE').exists(),'paused')
        try:
            guard(out)
            return
        except ValueError as exc:
            if not str(exc).startswith(('other GPU compute job','low GPU memory')) or time.monotonic()>=deadline:
                raise
            print('GPU occupied, waiting at boundary')
            time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode',choices=('check','launch','verify'))
    ap.add_argument('--pin')
    ap.add_argument('--receipt')
    args = ap.parse_args()
    with patch.multiple(q,DEST=DEST,BASE=BASE,freeze=freeze), patch.object(q.r,'guard',ready):
        plan = freeze(TRAIN)
        if args.mode=='check':
            for k,path in q.PATHS.items():
                a = q.gate.load(q.gpu,path,device='cpu')
                q.need(a['ablate']==(16 if k=='k2' else 112) and a['actflags']==0,k)
            print(q.digest(plan))
            return
        q.need(args.pin==q.digest(plan),'pin')
        if args.mode=='launch':
            q.launch(plan)
        else:
            q.need(args.receipt==q.h.sha(DEST/'receipt.json'),'receipt')
            q.need(q.replay(plan)==q.h.read(DEST/'score.json'),'score')
            print(q.h.sha(DEST/'score.json'))


if __name__=='__main__':
    main()
