"""Prespecified KB07 release-relative analysis. Run only after both closure checks."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

import check_kb07 as audit

HISTORY = ('earlier_drill','other_history')
ANGLE = ('through_45','above_45_through_90','above_90','neutral')
ORDER = ('drill_earlier','bow_earlier')
SIGN = dict(a=1,b=-1,draw=0)


def direction(a,b):
    assert 0<=a<=255 and 1<=b<=255 and a!=b
    if not a:
        return 'neutral'
    gap = abs(int(a)-int(b))
    degrees = 360*min(gap,255-gap)/255
    return ANGLE[0 if degrees<=45 else 1 if degrees<=90 else 2]


def classify(game):
    """Classify using only pre-intervention data from the original trajectory."""
    x,kit = game['base'],game['kit']
    tape = x['tape']
    b = kit.index(4)
    candidates = np.flatnonzero(tape[:149,12+b]>0)
    if not len(candidates):
        return 'no_bow_slot',()
    t = int(candidates[0])
    r = t+1
    if tape[t,12:15].sum()!=1:
        return 'multiple',()
    if r>=len(tape):
        return 'ended',()
    if (x['active'][t:r+1]<0).any() or not (tape[t:r+1,6:9]==kit).all():
        return 'ambiguous',()
    bit = 2<<b
    if not tape[t,1]&bit or tape[t,2] or tape[r,1]&bit:
        return 'not_tap_release',()
    aim,target = tape[r,0],x['target'][r]
    if not target:
        return 'unknown_direction',()
    if target==aim:
        return 'already_aligned',()
    assert r==game['root']
    earlier = tape[:t]
    known = (x['active'][:t]>=0)&(earlier[:,6:9]==kit).all(1)
    drill = known & (earlier[:,12+kit.index(26)]==1) & (earlier[:,12:15].sum(1)==1)
    return 'edit',(HISTORY[0 if drill.any() else 1],direction(aim,target))


def outcomes(game):
    r = game['root']
    score = SIGN[game['outcome']]
    local = game['tape'][r:r+6]
    ended = game['ticks']<=4*(r+6)
    events = Counter(arrows=int(local[:,15].sum()),hits=int(local[:,16].sum()),
                     arrows_next=int(local[1:2,15].sum()),wins=int(ended and score==1),
                     losses=int(ended and score==-1),draws=int(ended and score==0),
                     ongoing=int(not ended))
    return events, np.array([score,score*int(ended)],np.int64)


def estimate(x,n):
    assert x.shape==(124,2)
    scaled = x*(50*124/n)
    return {key:[float(col.mean()),float(1.96*col.std(ddof=1)/124**.5)]
            for key,col in zip(('terminal_pp','local_pp'),scaled.T,strict=True)}


def summarize(rows):
    names = ('all',*HISTORY,*ANGLE,*ORDER)
    counts = {key:Counter(edits=0,better=0,worse=0,equal=0) for key in names}
    events = {key:{arm:Counter() for arm in audit.ARMS} for key in names}
    scores = {key:np.zeros((124,2),np.int64) for key in names}
    reasons = Counter()
    starts = np.zeros((124,2),np.int64)
    for row in rows:
        m,kit,r = row['map'],row['kit'],row['root']
        order = int(kit.index(4)<kit.index(26))
        starts[m,order] += 1
        reason,groups = classify(row)
        reasons[reason] += 1
        assert bool(groups)==(r>=0)
        if r<0:
            assert row['add']['outcome']==row['base']['outcome']
            continue
        data = {arm:outcomes(dict(row[arm],root=r)) for arm in audit.ARMS}
        diff = data['add'][1]-data['base'][1]
        for key in ('all',*groups,ORDER[order]):
            counts[key]['edits'] += 1
            counts[key]['better' if diff[0]>0 else 'worse' if diff[0]<0 else 'equal'] += 1
            for arm in audit.ARMS:
                events[key][arm].update(data[arm][0])
            scores[key][m] += diff
    assert (starts==len(rows)//248).all() and len(rows) in (1488,2976)
    for keys in (HISTORY,ANGLE,ORDER):
        assert np.array_equal(sum(scores[k] for k in keys),scores['all'])
        assert sum(counts[k]['edits'] for k in keys)==reasons['edit']
    output = {}
    for key in names:
        n = len(rows)//2 if key in ORDER else len(rows)
        output[key] = dict(denominator=n,**counts[key],**events[key],**estimate(scores[key],n))
    contrast = estimate(scores[ORDER[0]]-scores[ORDER[1]],len(rows)//2)
    return dict(starts=len(rows),reasons=reasons,groups=output,drill_earlier_minus_bow_earlier=contrast)


def report(pin,seal):
    audit.verify(pin,seal)
    path = audit.ROOT/'complete.json'
    receipt = audit.c.load(path)
    scores = audit.c.load(audit.ROOT/'report.json')['groups']
    # Keep only the first 155 decisions. The latest possible edit is index 149.
    data = []
    seen = set()
    for row in audit.records(receipt['batches']):
        key = row['map'],row['rival'],row['order'],row['side']
        assert key not in seen
        seen.add(key)
        for arm in audit.ARMS:
            for name in ('active','target','tape'):
                row[arm][name] = row[arm][name][:155].copy()
        data.append(row)
    assert len(data)==2976
    groups = {}
    for name in ('all',*audit.old.RIVALS):
        result = summarize([x for x in data if name=='all' or x['rival']==name])
        primary = result['groups']['all']
        assert all(primary[k]==scores[name][k] for k in ('edits','better','worse','equal'))
        np.testing.assert_allclose(primary['terminal_pp'],scores[name]['delta_pp'],rtol=0,atol=1e-12)
        groups[name] = result
    assert audit.c.sha(path)==seal and audit.c.sha(audit.ROOT/'report.json')==receipt['report']
    return dict(pin=pin,seal=seal,source=audit.c.sha(Path(__file__)),groups=groups)


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))
