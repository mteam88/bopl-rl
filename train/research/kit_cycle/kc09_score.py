"""KC09 paired, map-clustered scores. Input must first pass the raw fixture validator."""
from collections import defaultdict
from itertools import permutations
from math import lcm, sqrt

import numpy as np

PILOTS = ('founder','ordinary','joint','tilted','kc05','blend','student')
CANDIDATES = ('student','joint')
RIVALS = ('dc','k2')
TRACKS = ('roll','bow','other')
BLOCKS = dict(roll=4,bow=4,other=16,brawl=8)
ORDERS = {k:list(permutations(x)) for k,x in [('roll',(16,28,14)),('bow',(4,37,26))]}
COUNTER = dict(roll=(3,2,10),bow=(4,2,30))
BRAWL = ((9,20,2),(20,6,2),(9,37,2),(20,11,2))
FIELDS = ('wins','losses','draws','early_wins','early_losses','early_draws',
          'late_wins','late_losses','late_draws','timeouts')
MAPS = 124


def need(test,reason):
    if not test:
        raise ValueError(reason)


def contrast(d,per_map):
    # d counts wins minus losses, twice the game score relative to a draw.
    # Summing integers before scaling keeps a tie at exactly zero.
    total = int(d.sum())
    variance_term = MAPS*int(d@d)-total**2
    return [50*total/(MAPS*per_map),98*sqrt(variance_term/(MAPS-1))/(MAPS*per_map)]


def summarize(parts):
    # All maps have identical support within each cell. For the three-track
    # macro only, expand each track to a common denominator before pairing.
    totals = sum(parts).sum(axis=1)
    counts = []
    for x in parts:
        n = x[:,:,:3].sum(axis=2)
        need(int(n[0,0])>0 and (n==n[0,0]).all(),'map imbalance')
        counts.append(int(n[0,0]))
    common = lcm(*counts)
    per_map = len(parts)*common
    weighted = sum(x*(common//n) for x,n in zip(parts,counts,strict=True))
    raw = weighted[:,:,0]-weighted[:,:,1]
    late = raw-weighted[:,:,6]+weighted[:,:,7]
    result = {}
    for i,name in enumerate(PILOTS):
        # W/L/D always count real games, including in the equal-weight macro.
        row = result[name] = dict(zip(FIELDS,totals[i].tolist(),strict=True))
        row['games'] = sum(totals[i,:3].tolist())
        row['score'] = (MAPS*per_map+int(raw[i].sum()))/(2*MAPS*per_map)
        row['late_as_draw'] = (MAPS*per_map+int(late[i].sum()))/(2*MAPS*per_map)
        if name in CANDIDATES:
            for field,data in [('minus_pp',raw),('late_minus_pp',late)]:
                row[field] = {k:contrast(data[i]-data[j],per_map) for j,k in enumerate(PILOTS)}
    return result


def failures(groups,actor):
    need(actor in CANDIDATES,'candidate')
    rejected = []
    def diff(label,ref):
        return groups[label][actor]['minus_pp'][ref][0]
    for ref in ('blend','kc05','ordinary'):
        delta,half = groups['overall'][actor]['minus_pp'][ref]
        if delta<3:
            rejected.append(f'overall vs {ref} below +3 pp')
        if delta<=half:
            rejected.append(f'overall vs {ref} lower bound not positive')
        for rival in RIVALS:
            if diff('overall/'+rival,ref)<=0:
                rejected.append(f'{rival} vs {ref} not positive')
    for ref in (('joint','tilted') if actor=='student' else ('tilted',)):
        if diff('overall',ref)<=0:
            rejected.append(f'overall vs {ref} not positive')
    for family in ORDERS:
        if diff(family,'founder')<0:
            rejected.append(f'{family} below founder')
    for family in ('other','brawl'):
        for ref in ('ordinary','founder'):
            if diff(family,ref)<-2:
                rejected.append(f'{family} vs {ref} below -2 pp')
    return rejected


def score(batches):
    # Do not rely on matching list order. Each world has exactly two seats,
    # every intended order and all seven pilots, with identical opponent data.
    records = defaultdict(lambda:np.zeros((len(PILOTS),MAPS,len(FIELDS)),dtype=np.int64))
    worlds,played = {},set()
    for family,pilot,rival,rows in batches:
        need(family in BLOCKS and pilot in PILOTS and rival in RIVALS and len(rows)==248,'batch')
        actor = PILOTS.index(pilot)
        for row in rows:
            m,side,seed = row['map'],row['side'],row['seed']
            need(type(m) is int and 0<=m<MAPS and side in (0,1),'map or seat')
            kit = tuple(row['a_kit'])
            kits = tuple(row['kits'])
            need(len(kits)==6 and kits[3*side:3*side+3]==kit,'seat assignment')
            other = kits[:3] if side else kits[3:]
            labels = [family,f'{family}/{rival}',f'{family}/seat{side}']
            order = 0
            if family in ORDERS:
                order = ORDERS[family].index(kit)
                labels.extend([f'{family}/order{order}',f'{family}/{rival}/order{order}',
                               family+('/counter' if other==COUNTER[family] else '/random')])
            elif family=='brawl':
                labels.append(f'brawl/kit{BRAWL.index(kit)}')
            world = (family,rival,row['b'],m,row['pair'],other,None if family in ORDERS else kit)
            need(worlds.setdefault(seed,world)==world,'unpaired world')
            key = (seed,side,order,actor)
            need(key not in played,'duplicate game')
            played.add(key)
            tick = row['ticks']
            need(type(tick) is int and 1<=tick<=10800 and row['outcome'] in ('a','b','draw'),'result')
            result = ('a','b','draw').index(row['outcome'])
            for label in labels:
                cell = records[label][actor,m]
                cell[result] += 1
                if tick<=600:
                    cell[3+result] += 1
                elif tick>=6960:
                    cell[6+result] += 1
                if tick==10800:
                    cell[9] += 1
    for family,n in BLOCKS.items():
        orders = 6 if family in ORDERS else 1
        for rival in RIVALS:
            count = sum(w[:2]==(family,rival) for w in worlds.values())
            need(count==n*MAPS//2,'world coverage')
            need((records[family+'/'+rival][:,:,:3].sum(2)==n*orders).all(),'game coverage')
        if family in ORDERS:
            need((records[family+'/counter'][:,:,:3].sum(2)==12).all(),'counter coverage')
    for i in range(4):
        need((records[f'brawl/kit{i}'][:,:,:3].sum(2)==4).all(),'brawl coverage')
    groups = {key:summarize([x]) for key,x in records.items()}
    macro,late_macro = {},{}
    for rival in ('both',*RIVALS):
        suffix = '' if rival=='both' else '/'+rival
        totals = groups['overall'+suffix] = summarize([records[f+suffix] for f in TRACKS])
        macro[rival] = {k:totals[k]['minus_pp'] for k in CANDIDATES}
        late_macro[rival] = {k:totals[k]['late_minus_pp'] for k in CANDIDATES}
    reasons = {k:failures(groups,k) for k in CANDIDATES}
    return dict(groups=groups,macro=macro,late_macro=late_macro,failures=reasons,
                passed={k:not v for k,v in reasons.items()})
