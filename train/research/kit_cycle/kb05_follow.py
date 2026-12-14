"""Secondary KB05 timing and order diagnostics after sealed verification."""
from collections import Counter
import json
import os
import sys

import numpy as np

import check_kb05 as audit

PIN = '3c9940736d1a7e6f4fc2ec0fac9a8694f0f37b7c70058bd6fdc705ebdc8f0c2f'
HORIZONS = (12,60,300)
ARMS = ('base','bow','drill','earlier','later')


def events(game,base,t):
    out = Counter(points=dict(a=50,b=-50,draw=0,ongoing=0)[game['outcome']])
    if t<0:
        return out
    kit,tape = game['kit'],game['tape'][t:t+75]
    b,d = kit.index(4),kit.index(26)
    out['triggered'] = 1
    out['same_activation'] = int(np.array_equal(tape[0,12:15],base['tape'][t,12:15]))
    bit = 2<<b
    if len(tape)==1:
        out['ended'] = 1
    elif tuple(tape[1,6:9])!=tuple(kit):
        out['changed_controller'] = 1
    else:
        legal = any((int(tape[1,22])>>code)&1 for code in range(16) if code&bit)
        out['legal' if legal else 'restricted'] = 1
        out['next_bow_request'] = int(bool(tape[1,1] & bit))
        assert legal or not out['next_bow_request']
    known = (tape[:,6:9]==kit).all(1)
    times = [np.flatnonzero(known & (tape[:,12+i]>0)) for i in (b,d)]
    for horizon in HORIZONS:
        u,v = [int(x[0]) if len(x) else 1000 for x in times]
        if max(u,v)<horizon//4:
            key = 'bow_first' if u<v else 'drill_first' if v<u else 'ambiguous'
            out[f'{key}_{horizon}'] = 1
            out[f'sequence_{horizon}'] = int(u!=v)
    return out


def summarize(rows):
    counts = {key:Counter() for key in ARMS}
    maps = np.zeros(124,int)
    fields = ('points',*(f'sequence_{h}' for h in HORIZONS))
    table = np.zeros((len(ARMS),124,len(fields)),int)
    for level,values in rows:
        maps[level] += 1
        for i,key in enumerate(ARMS):
            counts[key].update(values[key])
            table[i,level] += [values[key][f] for f in fields]
    assert (maps==maps[0]).all() and maps[0]>0
    for c in counts.values():
        assert sum(c[k] for k in ('ended','changed_controller','legal','restricted'))==c['triggered']
    deltas = {}
    for a,b in [('drill','bow'),('earlier','base'),('later','base')]:
        x = (table[ARMS.index(a)]-table[ARMS.index(b)]) / maps[:,None]
        x[:,1:] *= 100
        deltas[a+'-'+b] = dict(zip(fields,np.stack((x.mean(0),1.96*x.std(0,ddof=1)/124**.5),1).tolist(),strict=True))
    return dict(starts=len(rows),arms=counts,deltas_pp=deltas)


def analyze(stream):
    groups = dict(dc=[],r2=[])
    for x in stream:
        vals = {a:events(x[a],x['base'],x['root']) for a in ('base','bow','drill')}
        b,d = vals['bow'],vals['drill']
        vals['earlier'],vals['later'] = (b,d) if x['kit'].index(4)<x['kit'].index(26) else (d,b)
        groups[x['rival']].append((x['map'],vals))
    groups['all'] = groups['dc']+groups['r2']
    return {k:summarize(v) for k,v in groups.items()}


def run(seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU with assertions required')
    ref = audit.verify(PIN,seal)
    old,root = audit.old.ROOT,audit.ROOT
    original,branches = [audit.c.load(d/'complete.json')['batches'] for d in (old,root)]
    report = analyze(audit.records(original,branches))
    scores = audit.c.load(root/'report.json')['groups']
    for group,row in report.items():
        assert row['starts']==scores[group]['starts']
        for a in ('bow','drill','base'):
            assert row['arms'][a]['triggered']==scores[group]['triggered']
        np.testing.assert_allclose(row['deltas_pp']['drill-bow']['points'],
                                   scores[group]['deltas_pp']['drill-bow']['early_pp'],atol=1e-10)
    assert audit.c.sha(root/'complete.json')==seal and audit.c.sha(root/'report.json')==ref['report']
    return dict(pin=PIN,seal=seal,groups=report)


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),indent=2,allow_nan=False))
