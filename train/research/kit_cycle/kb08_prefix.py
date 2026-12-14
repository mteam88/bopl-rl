"""Pair opening histories by world and find their first recorded difference."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

import check_kb08 as audit

SIGN = dict(a=1,b=-1,ongoing=0,draw=0)


def pressed(row,kit):
    return tuple(sorted(a for i,a in enumerate(kit) if row[1] & (2<<i)))


def aligned(row,kit,start):
    return tuple(row[start+kit.index(a)] for a in (2,9,20))


def earliest(row,kit):
    ready = [i for i in range(3) if row[1] & (2<<i) and row[9+i]]
    return (len(ready)>1 and kit.index(2) in ready and
            row[12:15].sum()==1 and row[12+ready[0]]==1)


def divergence(left,right):
    a,b = left['kit'],right['kit']
    assert a[0]==b[2]==2 and a[1:]==b[:2]
    for x,y in zip(left['tape'],right['tape']):
        if tuple(x[6:9])!=tuple(a) or tuple(y[6:9])!=tuple(b):
            return 'unknown',False
        if aligned(x,a,9)!=aligned(y,b,9):
            return 'timer',False
        abilities = pressed(x,a)!=pressed(y,b)
        movement = (x[0],x[1]&1,x[2])!=(y[0],y[1]&1,y[2])
        rival = tuple(x[3:6])!=tuple(y[3:6])
        if abilities or movement:
            label = 'both' if rival else 'pilot'
            return label+('_other' if movement else '_abilities'),bool(abilities and x[1]==y[1])
        if rival:
            return 'rival',False
        if tuple(x[17:20])!=tuple(y[17:20]):
            return 'rival_activation',False
        if aligned(x,a,12)!=aligned(y,b,12):
            if earliest(x,a) and earliest(y,b):
                return 'earliest_ready',False
            return 'other_activation',False
        if x[12:15].any():
            return 'matching_activation',False
    if left['ticks']!=right['ticks']:
        return 'unequal_ends',False
    return 'none',False


def estimate(values):
    assert values.shape==(124,)
    return [float(values.mean()),float(1.96*values.std(ddof=1)/124**.5)]


def analyze(stream):
    pairs = defaultdict(dict)
    for g in stream:
        kit = g['kit']
        if kit[1]==2:
            continue
        key = g['pilot'],g['map'],g['side'],g['rival'],kit.index(9)<kit.index(20)
        assert kit.index(2) not in pairs[key]
        pairs[key][kit.index(2)] = g
    assert len(pairs)==1984
    results = {}
    for pilot in audit.PILOTS:
        counts,same = Counter(),Counter()
        values = defaultdict(lambda:np.zeros((2,124),np.int64))
        requests = np.zeros((2,124),np.int64)
        starts = np.zeros(124,np.int64)
        for (p,m,_,_,_),pair in pairs.items():
            if pilot!=p:
                continue
            x,y = pair[0],pair[2]
            assert x['seed']==y['seed'] and x['enemy']==y['enemy']
            label,equal_codes = divergence(x,y)
            counts[label] += 1
            same[label] += int(equal_codes)
            starts[m] += 1
            for i,row in enumerate((x,y)):
                requests[i,m] += int(2 in pressed(row['tape'][0],row['kit']))
                values[label][:,m] += (1-2*i)*np.array([50*SIGN[row['outcome']],100*audit.events(row)['dash']])
        assert (starts==8).all() and sum(counts.values())==992
        def contrasts(raw):
            return {k:estimate(v/8) for k,v in zip(('early_pp','dash'),raw,strict=True)}
        results[pilot] = dict(pairs=992,dash_requests_first_last=requests.sum(1).tolist(),
            dash_request_delta_pp=estimate(100*(requests[0]-requests[1])/8),
            overall=contrasts(sum(values.values())),
            partitions={k:dict(pairs=counts[k],same_code_different_abilities=same[k],
                               **contrasts(values[k])) for k in sorted(counts)})
    return results


def report(pin,seal):
    primary = audit.verify(pin,seal)
    close = audit.ROOT/'complete.json'
    receipt = audit.c.load(close)
    results = analyze(audit.records(receipt['batches']))
    for pilot,row in results.items():
        for key,v in row['overall'].items():
            np.testing.assert_allclose(v,primary['contrasts'][pilot][key],atol=1e-12,rtol=0)
    assert audit.c.sha(close)==seal and audit.c.sha(audit.ROOT/'report.json')==receipt['report']
    return dict(pin=pin,seal=seal,source=audit.c.sha(Path(__file__)),results=results)


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))
