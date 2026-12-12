"""Post-freeze read-only audit. No selection changes or alternative hypothesis tests."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PIN = 'ec6fe231791da0c095d5a480edd64652b389c6b74cdb36f52f1fdd4ed5ca7834'
PANELS = {'legacy': (0,168), 'base': (168,280)}


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def flagged(r):
    n,w,done,timeout,_,_=r['source']
    return done and not timeout and w!=0 and 16<=n<=96


def cell(r):
    age=r['age']
    return r['mixed'],age//128,age>=1613,age>=1740


def measure(r):
    # Perimeter in Gray-code order, distinct from the estimator's traversal.
    cycle=[r['fresh'][i] for i in (0,1,3,2,0)]
    values=Counter()
    for i,(x,y) in enumerate(zip(cycle,cycle[1:])):
        assert x[2] or (x[0]==127 and x[1]==0)
        assert x[1]==0 or (x[2] and not x[3])
        values['decisive']+=.25*int(x[1]!=0)
        values['unresolved']+=.25*int(not x[2])
        values['draw']+=.25*int(x[2] and not x[3] and not x[1])
        values['timeout']+=.25*x[3]
        if x[1] and y[1]:
            values['joint_decisive']+=.25
            if x[1]!=y[1]:
                values['flip']+=.25
                values['vary_a' if i%2 else 'vary_b']+=.5
                values['pre_sd_flip']+=.25*int(max(x[4],y[4])<6960)
    values['any_flip']=int(values['flip']>0)
    return values


def verify(name):
    start,stop=PANELS[name]
    output=HERE/f'{name}.json'; report=json.loads(output.read_text())
    raw=HERE/f'{name}.jsonl'
    assert digest(raw)==report['roots_sha256'] and report['pin']==PIN
    rows=[json.loads(x) for x in raw.read_text().splitlines()]
    assert len(rows)==(stop-start)*16
    barriers=defaultdict(list)
    previous=None
    for i,row in enumerate(rows):
        lane,t=divmod(i,16); lane+=start
        assert (row['lane'],row['block'])==(lane,t)
        assert row['audit']==((lane+t)%16==0)
        warm=int(np.random.default_rng([93170011,lane]).integers(1024,3724))
        assert row['total']==warm+128*t
        assert (row['seed']-301000000)//10000==lane
        if t:
            if previous['source'][2]:
                assert row['seed']>previous['seed'] and row['age']<=128-previous['source'][0]
            else:
                assert row['age']==previous['age']+128
                assert all(row[key]==previous[key] for key in ('seed','mixed','level','kits'))
        previous=row
        barriers[lane//56,t].append(row)
    assert len(barriers)==(stop-start)//56*16
    results={k:Counter() for k in ('priority','matched','clock','uniform')}
    pool_effect=Counter(); moved=0
    for (pool,t),batch in barriers.items():
        assert len(batch)==56
        n=sum(map(flagged,batch)); slots=min(n,8)
        def priority(r): return slots/n if flagged(r) else (8-slots)/(56-n)
        def rank(r): return r['age'] if r['age']<=2684 else -1
        ranks=sorted(map(rank,batch),reverse=True)
        for r in batch:
            p=priority(r)
            control=[priority(b) for b in batch if cell(b)==cell(r)]
            q=sum(control)/len(control)
            order=rank(r)
            clock=max(0,min(1,(8-ranks.index(order))/ranks.count(order)))
            m=measure(r)
            pool_effect[pool]+=m['flip']*(p-q)/128
            moved+=abs(p-q)/(16*len(barriers))
            for k,w in [('priority',p),('matched',q),('clock',clock),('uniform',1/7)]:
                for j,v in m.items(): results[k][j]+=w*v/(8*len(barriers))
    for k,v in results.items():
        for field,value in report[k].items():
            if field=='flip_given_joint_decisive':
                if not v['joint_decisive']:
                    assert value is None
                    continue
                observed=v['flip']/v['joint_decisive']
            else: observed=v[field]
            assert math.isclose(value,observed,abs_tol=1e-12),(k,field,value,observed)
    assert math.isclose(report['matched_tv'],moved,abs_tol=1e-12)
    assert np.allclose([pool_effect[k] for k in sorted(pool_effect)],report['pool_flip_deltas'],rtol=0,atol=1e-12)
    # Re-execute pinned estimation to catch CI or support-count drift.
    from score import summarize
    for k,v in summarize(rows,start,stop).items(): assert v==report[k],k
    print(name,'verified',len(rows),'roots, report SHA256',digest(output))
    return report


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Requires assertions')
    pin=HERE/'pin.json'
    assert digest(pin)==PIN
    for f,h in json.loads(pin.read_bytes())['files'].items():
        assert digest(HERE.parents[2]/f)==h,f
    names=sys.argv[1:] or list(PANELS)
    panels={name:verify(name) for name in names}
    if set(panels)==set(PANELS):
        print('Advance:',panels['legacy']['primary_gate_without_robustness'] and panels['base']['delta_flip']>0)
