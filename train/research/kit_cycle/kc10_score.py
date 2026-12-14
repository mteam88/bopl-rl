"""KC10 paired scores. Run on complete batches from the raw fixture validator."""
from collections import defaultdict
from math import lcm

import numpy as np

from kc09_score import BRAWL, COUNTER, FIELDS, MAPS, ORDERS, RIVALS, TRACKS, contrast, need

PILOTS = ('founder','ordinary','joint','mixed','kc05','blend','student','oldblend','jointblend')
CANDIDATES = ('mixed',)
BLOCKS = dict(roll=4,bow=4,other=16,brawl=8,rotated=8)
ROTATED = tuple(kit[1:]+kit[:1] for kit in BRAWL)


def summarize(parts):
    # Keep W/L/D counts raw. For the macro, give each family the same
    # denominator before summing signed outcomes, preserving exact ties.
    totals = sum(parts).sum(axis=1)
    sizes = []
    for part in parts:
        n = part[:,:,:3].sum(axis=2)
        need(n[0,0]>0 and (n==n[0,0]).all(),'map imbalance')
        sizes.append(int(n[0,0]))
    scale = lcm(*sizes)
    per_map = scale*len(parts)
    weights = sum(part*(scale//n) for part,n in zip(parts,sizes,strict=True))
    raw = weights[:,:,0]-weights[:,:,1]
    late = raw-weights[:,:,6]+weights[:,:,7]
    result = {}
    for i,name in enumerate(PILOTS):
        row = result[name] = dict(zip(FIELDS,totals[i].tolist(),strict=True))
        row['games'] = int(totals[i,:3].sum())
        for score,field,data in [('score','minus_pp',raw),('late_as_draw','late_minus_pp',late)]:
            row[score] = (MAPS*per_map+int(data[i].sum()))/(2*MAPS*per_map)
            if name in CANDIDATES:
                row[field] = {ref:contrast(data[i]-data[j],per_map) for j,ref in enumerate(PILOTS)}
    return result


def gain_failures(groups,label,ref):
    delta,half = groups[label]['mixed']['minus_pp'][ref]
    rejected = []
    if delta<3:
        rejected.append(f'{label} vs {ref} below +3 pp')
    if delta<=half:
        rejected.append(f'{label} vs {ref} lower bound not positive')
    for rival in RIVALS:
        if groups[f'{label}/{rival}']['mixed']['minus_pp'][ref][0]<=0:
            rejected.append(f'{label}/{rival} vs {ref} not positive')
    return rejected


def failures(groups,actor='mixed'):
    need(actor=='mixed','candidate')
    rejected = gain_failures(groups,'brawl','joint')
    for ref in ('ordinary','kc05','blend'):
        rejected.extend(gain_failures(groups,'overall',ref))
    for ref in ('joint','student'):
        if groups['overall'][actor]['minus_pp'][ref][0]<=0:
            rejected.append(f'overall vs {ref} not positive')
    for family in ORDERS:
        if groups[family][actor]['minus_pp']['founder'][0]<0:
            rejected.append(f'{family} below founder')
    for family in ('other','brawl'):
        for ref in ('ordinary','founder'):
            if groups[family][actor]['minus_pp'][ref][0]<-2:
                rejected.append(f'{family} vs {ref} below -2 pp')
    return rejected


def score(batches):
    records = defaultdict(lambda:np.zeros((len(PILOTS),MAPS,len(FIELDS)),dtype=np.int64))
    worlds,played,brawl_seeds = {},set(),{}
    for family,pilot,rival,rows in batches:
        need(family in BLOCKS and pilot in PILOTS and rival in RIVALS and len(rows)==248,'batch')
        actor = PILOTS.index(pilot)
        for row in rows:
            m,side,seed = row['map'],row['side'],row['seed']
            need(type(m) is int and 0<=m<MAPS and type(side) is int and side in (0,1),'map or seat')
            kit,kits = tuple(row['a_kit']),tuple(row['kits'])
            need(len(kits)==6 and kits[3*side:3*side+3]==kit,'seat assignment')
            other = kits[:3] if side else kits[3:]
            labels = [family,f'{family}/{rival}',f'{family}/seat{side}']
            track,identity,order = family,kit,0
            if family in ORDERS:
                order = ORDERS[family].index(kit)
                identity = None
                labels.extend([f'{family}/order{order}',f'{family}/{rival}/order{order}',
                               family+('/counter' if other==COUNTER[family] else '/random')])
            elif family in ('brawl','rotated'):
                # Both orders must use the very same start, even if supplied out of order.
                track = 'brawl'
                order = int(family=='rotated')
                index = (ROTATED if order else BRAWL).index(kit)
                identity = BRAWL[index]
                labels.append(f'{family}/kit{index}')
                need(brawl_seeds.setdefault((rival,m,index),seed)==seed,'unpaired brawl seed')
            world = (track,rival,row['b'],m,row['pair'],other,identity)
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

    # With no duplicate seat/order/actor per seed, saturation of each world
    # implies all actors play both seats on every order of each shared start.
    for family,n in BLOCKS.items():
        orders = len(ORDERS.get(family,[None]))
        track = 'brawl' if family=='rotated' else family
        for rival in RIVALS:
            count = sum(w[:2]==(track,rival) for w in worlds.values())
            need(count==n*MAPS//2,'world coverage')
            need((records[family+'/'+rival][:,:,:3].sum(2)==n*orders).all(),'game coverage')
        if family in ORDERS:
            need((records[family+'/counter'][:,:,:3].sum(2)==12).all(),'counter coverage')
    groups = {key:summarize([x]) for key,x in records.items()}
    macro,late_macro = {},{}
    for rival in ('both',*RIVALS):
        suffix = '' if rival=='both' else '/'+rival
        totals = groups['overall'+suffix] = summarize([records[f+suffix] for f in TRACKS])
        macro[rival] = {'mixed':totals['mixed']['minus_pp']}
        late_macro[rival] = {'mixed':totals['mixed']['late_minus_pp']}
    rejected = failures(groups)
    return dict(groups=groups,macro=macro,late_macro=late_macro,failures={'mixed':rejected},
                passed={'mixed':not rejected},primary=not gain_failures(groups,'brawl','joint'))
