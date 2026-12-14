"""KM02. Fresh same-loadout games using the frozen KM01 service and actors."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import matthew16 as m

BASE = 630000000
OUT = m.A/'km02'
KM01 = 'e5cfded4c303d58a3eaf8d27780bcf52469e1e5dc680b532186f7617734a3334'
original_spec = m.spec
original_design = m.design


def design(kits):
    tasks = original_design(kits)
    for task in tasks:
        _,_,rival,kw,_ = task
        kw['b_kits'] = kw['a_kits']
        def model(bits):
            return dict(kind='model',ablate=bits,actflags=0)
        _,native = m.gpu.build_schedule(pa=model(112),pb=model(16 if rival=='k2' else 112),
            **{k:v for k,v in kw.items() if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        task[4] = m.r.sha256(bytes(native)).hexdigest()
    return tasks


def spec():
    m.need(m.h.sha(m.A/'km01/complete.json')==KM01,'discovery seal')
    plan = original_spec()
    plan.update(study='KM02',km01=KM01)
    for f in ('matthew16.py','KM02.md','test_mirror16.py','mirror16.py'):
        path = m.HERE/f
        plan['sources'][str(path.relative_to(m.h.ROOT))] = m.h.sha(path)
    return plan


def summarize(stream,kits):
    index = {tuple(k):i for i,k in enumerate(kits)}
    results = defaultdict(dict)
    for pilot,rival,rows in stream:
        for row in rows:
            kit = row['a_kit']
            key = rival,row['seed'],row['side']
            m.need(row['kits']==kit+kit and key not in results[pilot],'mirror fixture')
            results[pilot][key] = index[tuple(kit)],row['map'],row['outcome'],row['ticks']
    keys = [(b,BASE+1000*i+j,s) for i,b in enumerate(m.RIVALS) for j in range(256) for s in range(2)]
    m.need(set(results)==set(m.PILOTS) and all(set(x)==set(keys) for x in results.values()),'coverage')
    student = results['student']
    m.need(all(student[k][:2]==results['ordinary'][k][:2] for k in keys),'unpaired')
    m.need(Counter((b,student[b,j,s][0],s) for b,j,s in keys)==
           {(b,i,s):16 for b in m.RIVALS for i in range(16) for s in range(2)},'balance')

    def cell(group):
        levels = [student[k][1] for k in group]
        out = dict(n=len(group),maps=len(set(levels)))
        values = {}
        for pilot in m.PILOTS:
            rows = [results[pilot][k] for k in group]
            pts = np.array([dict(a=100,b=0,draw=50)[x[2]] for x in rows],float)
            ticks = np.array([x[3] for x in rows])
            late = np.where(ticks>=6960,50,pts)
            values[pilot] = np.stack([pts,late])
            out[pilot] = dict(wld=[int((pts==v).sum()) for v in (100,0,50)],score=float(pts.mean()),
                              late=int((ticks>=6960).sum()),timeouts=int((ticks==10800).sum()),
                              late_as_draw=float(late.mean()))
        out['delta_pp'],out['late_delta_pp'] = [m.paired(levels,d) for d in values['student']-values['ordinary']]
        return out

    overall = cell(keys)
    rivals = {b:cell([k for k in keys if k[0]==b]) for b in m.RIVALS}
    return dict(all=overall,rivals=rivals,
                deficit_repeated=bool(sum(overall['delta_pp'])<0 and all(v['delta_pp'][0]<0 for v in rivals.values())),
                focus=cell([k for k in keys if student[k][0] in (1,8,9)]),
                combos=[dict(kit=kit,**cell([k for k in keys if student[k][0]==i])) for i,kit in enumerate(kits)])


@contextmanager
def context():
    # KM01 invokes its own file in each worker. Route workers through this wrapper too.
    with patch.multiple(m,BASE=BASE,OUT=OUT,__file__=str(Path(__file__).resolve()),
                          design=design,summarize=summarize), patch.object(m,"spec",spec):
        yield


if __name__=='__main__':
    with context():
        m.main(sys.argv[1:])
