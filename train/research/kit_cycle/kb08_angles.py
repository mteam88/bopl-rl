"""Exploratory decomposition of the first packet mismatch in verified KB08 pairs."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys
import numpy as np
import check_kb08 as audit


def packets(game):
    x = game['tape']
    buttons = x[:,1]
    mapped = buttons & 1
    for i,a in enumerate(game['kit']):
        mapped |= ((buttons>>(1+i)) & 1) << (1+(9,20,2).index(a))
    return np.column_stack([x[:,0],mapped,x[:,2:6]])


def report(pin,seal):
    audit.verify(pin,seal)
    source = Path(__file__).with_name('kb08_prefix.json')
    assert audit.c.sha(source)=='5332296df0a4921a75bdd07b543906c2063918f3561d8b1ef1d0cb78e66e6ab5'
    prefix = audit.c.load(source)['results']
    close = audit.ROOT/'complete.json'
    pairs = defaultdict(dict)
    for game in audit.records(audit.c.load(close)['batches']):
        kit = game['kit']
        if kit[1]!=2:
            key = game['pilot'],game['seed'],game['side'],tuple(a for a in kit if a!=2)
            assert kit.index(2) not in pairs[key]
            pairs[key][kit.index(2)] = game
    assert len(pairs)==1984
    out = {}
    for pilot in audit.PILOTS:
        times,who,angle = [],Counter(),Counter()
        changed = casts = 0
        for (p,*_),pair in pairs.items():
            if pilot!=p:
                continue
            x,y = pair[0],pair[2]
            size = min(len(x['tape']),len(y['tape']))
            a,b = packets(x)[:size],packets(y)[:size]
            mask = a!=b
            t = int(np.flatnonzero(mask.any(1))[0])
            times.append(t)
            for game in (x,y):
                assert not game['tape'][:t,12:15].any()
            casts += int(any(g['tape'][t,12:15].any() for g in (x,y)))
            role = ('both_other' if mask[t,3:].any() else 'pilot_other') if mask[t,:3].any() else 'rival'
            who[role] += 1
            if not mask[t,[1,2,4,5]].any():
                angle[role] += 1
            changed += int((a[t,1]>>1)!=(b[t,1]>>1))
        assert len(times)==992 and who=={k:v['pairs'] for k,v in prefix[pilot]['partitions'].items()}
        out[pilot] = dict(pairs=len(times),angle_only=angle,angle_only_total=sum(angle.values()),
                          pilot_ability_changed=changed,coincides_with_cast=casts,
                          median_first_difference=float(np.median(times)))
    assert audit.c.sha(close)==seal
    return dict(pin=pin,seal=seal,source=audit.c.sha(Path(__file__)),results=out)


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))
