"""Pre-action Drill exit rule and legal support in the closed KB04 recordings."""
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import drill_exit as old
from kb04 import need, h

PARENT = old.PIN
SEAL = old.SEAL


def opportunity(tape,active,kit):
    """Return (reason, decision). Never search past an ambiguous or inactive sample."""
    b,d = kit.index(4),kit.index(26)
    bit = 2<<b
    first = np.flatnonzero(tape[:75,12:15].any(1))
    if not first.size:
        return 'no_opening',-1
    t = int(first[0])
    opening = tape[t]
    if (opening[12+d]!=1 or opening[12:15].sum()!=1 or
            tuple(opening[6:9])!=tuple(kit)):
        return 'other_first',-1
    for j in range(t+1,min(150,len(tape))):
        row = tape[j]
        if active[j]<0 or tuple(row[6:9])!=tuple(kit):
            return 'ambiguous',-1
        if active[j]==1:
            continue
        need(active[j]==0,'flag')
        code = int(row[1])
        if not row[9+b]:
            return 'timer_low',-1
        if code&bit:
            return 'requested',-1
        if not (int(row[22])>>(code|bit))&1:
            return 'illegal',-1
        if row[2]!=0:
            return 'long_hold',-1
        return 'eligible',j
    return 'ended_or_censored',-1


def support():
    k = old.k
    need(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
         not any(n.startswith('BOPL') for n in os.environ),'CPU')
    k.guard()
    parent = k.spec()
    close = k.OUT/'complete.json'
    need(k.digest(parent)==PARENT and h.read(k.OUT/'plan.json')==parent and h.sha(close)==SEAL,'seal')
    rec = h.read(close)
    groups = {key:Counter() for key in ('dc','r2','all')}
    eligible = []
    # Each order has two seats on each map and rival. The same maps and
    # opponents recur across orders, so pair the contrast within map.
    grid = np.full((124,2,6,2),-1,dtype=int)
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for name,pilot,rival,order,kw,_ in parent['tasks']:
            if pilot!='student':
                continue
            k.guard()
            path = k.OUT/(name+'.npz')
            need(h.sha(path)==rec['batches'][name],'batch')
            with np.load(path,allow_pickle=False) as raw:
                expected = dict(raw)
            kit = kw['a_kits'][0]
            players = [old.Playback(expected['tape'],kit,i) for i in range(2)]
            actual = k.play(lib,kw,rival,actors=players)
            need(all(np.array_equal(actual[x],v) for x,v in expected.items()),'replay')
            counts = Counter()
            meta,_ = k.native(kw,rival)
            for i,ticks in enumerate(actual['ticks']):
                tape = actual['tape'][:(ticks+3)//4,i]
                key,j = opportunity(tape,players[0].active[:,i],kit)
                counts[key] += 1
                cell = meta[i]['map'],k.RIVALS.index(rival),order,meta[i]['side']
                need(grid[cell]==-1,'duplicate')
                grid[cell] = int(j>=0)
                if j>=0:
                    eligible.append([name,i,j,int(tape[j,1])])
            need(counts.total()==248,'starts')
            groups[rival].update(counts)
            groups['all'].update(counts)
    need(k.spec()==parent and h.sha(close)==SEAL and groups['all'].total()==2976,'drift')
    need((grid>=0).all() and grid.sum()==len(eligible),'grid')
    first = np.array([order.index(26)<order.index(4) for order in k.permutations(k.r.FILM[1])])
    def by_map(mask):
        return grid[:,:,mask,:].sum((1,2,3))
    diff = 100*(by_map(first)-by_map(~first))/12
    return dict(seal=SEAL,source=h.sha(Path(__file__)),groups=groups,
                eligible_by_rival_order=grid.sum((0,3)).tolist(),
                starts_per_order_stratum=1488,drill_earlier=int(by_map(first).sum()),
                bow_earlier=int(by_map(~first).sum()),
                drill_earlier_minus_bow_earlier_pp=[float(diff.mean()),float(1.96*diff.std(ddof=1)/124**.5)],
                eligible_sha256=k.digest(eligible),eligible_codes=Counter(x[-1] for x in eligible))


if __name__=='__main__':
    print(json.dumps(support(),indent=2,allow_nan=False))
