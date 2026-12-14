"""First observed activation and paired Dash slot contrasts in KB08."""
from itertools import permutations

import numpy as np

from kb04_metrics import need, RIVALS, OUTCOMES

PILOTS = ('ordinary','mixed')
NAMES = {9:'rock',20:'meteor',2:'dash'}
ORDERS = tuple(permutations(NAMES))
FIELDS = (*OUTCOMES.values(),*NAMES.values(),'none','unknown','multiple',
          'multi_pressed','contested','earliest','dash_contested','dash_won')
CONTRASTS = ('early_pp','dash','rock','meteor','multi_pressed','contested','dash_contested','dash_won')


def events(kit,tape):
    first = np.flatnonzero(tape[:,12:15].any(1))
    if not first.size:
        return ['none']
    row = tape[first[0]]
    if tuple(row[6:9])!=kit:
        return ['unknown']
    if row[12:15].sum()!=1:
        return ['multiple']
    slot = int(row[12:15].argmax())
    result = [NAMES[kit[slot]]]
    pressed = [i for i in range(3) if row[1] & (2<<i)]
    if len(pressed)>1:
        result.append('multi_pressed')
    ready = [i for i in pressed if row[9+i]]
    if len(ready)>1:
        result.append('contested')
        if slot==ready[0]:
            result.append('earliest')
        if kit.index(2) in ready:
            result.append('dash_contested')
            if kit[slot]==2:
                result.append('dash_won')
    return result


def estimate(values):
    need(values.shape==(124,),'maps')
    return [float(values.mean()),float(1.96*values.std(ddof=1)/124**.5)]


def score(stream):
    shape = (2,124,2,6,2)
    seen = np.zeros(shape,bool)
    grid = np.zeros((*shape,len(FIELDS)),np.int64)
    worlds = {}
    for row in stream:
        pilot,m,rival,j,side = (row[k] for k in ('pilot','map','rival','order','side'))
        need(0<=m<124 and 0<=j<6 and side in (0,1),'cell')
        key = PILOTS.index(pilot),m,RIVALS.index(rival),j,side
        kit = tuple(row['kit'])
        need(kit==ORDERS[j] and not seen[key],'assignment')
        world = m,rival,tuple(row['enemy'])
        need(worlds.setdefault(row['seed'],world)==world,'world drift')
        seen[key] = True
        for field in [OUTCOMES[row['outcome']],*events(kit,row['tape'])]:
            grid[key+(FIELDS.index(field),)] = 1
    need(seen.all() and len(worlds)==248,'coverage')
    groups,slots = {},{}
    def group(label,x):
        n = int(np.prod(x.shape[2:-1]))
        counts = x.reshape(2,124,n,len(FIELDS)).sum(2)
        rates = dict(zip(FIELDS,100*counts.transpose(2,0,1)/n,strict=True))
        rates['early_pp'] = (rates['wins']-rates['losses'])/2
        groups[label] = {name:dict(starts=n*124,early_pp=estimate(rates['early_pp'][i]),
            **dict(zip(FIELDS,counts[i].sum(0).tolist(),strict=True))) for i,name in enumerate(PILOTS)}
        return rates
    group('all',grid)
    for i,name in enumerate(RIVALS):
        group(name,grid[:,:,i])
        group(f'seat{i}',grid[:,:,:,:,i])
    for j in range(6):
        group(f'order{j}',grid[:,:,:,j])
    for i in range(3):
        indices = [j for j,x in enumerate(ORDERS) if x[i]==2]
        slots[i] = group(f'dash{i}',grid.take(indices,axis=3))
    contrasts = {name:{field:estimate(slots[0][field][i]-slots[2][field][i]) for field in CONTRASTS}
                 for i,name in enumerate(PILOTS)}
    return dict(games=int(seen.sum()),groups=groups,contrasts=contrasts)
