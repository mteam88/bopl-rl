"""Post hoc KB04. First choices, follow-through and paired order interactions.

Run on CPU from the repository root. Prints JSON. No simulator or policy reads.
Arrays have axes pilot, map, rival, order, seat. Every rate keeps all starts
in its stratum. A swap's early contribution also keeps non-swaps as zero.
"""
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]/'native/artifacts/rl/kb04'
SEAL = 'a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab'
PIN = 'de127e22b071803d4bd5a901640b4231fe7e4ff1c4bd51ab9d59e63afc1fa44a'
PILOTS = ('ordinary','joint','student')
ORDERS = list(permutations((4,37,26)))
DRILL_FIRST_SLOT = np.array([kit.index(26)<kit.index(4) for kit in ORDERS])
NAMES = {0:'none',4:'bow',37:'mjolnir',26:'drill',-1:'simultaneous'}
PAIRS = ((1,0),(2,1),(2,0))


def read():
    def sealed(file,digest):
        data = (ROOT/file).read_bytes()
        assert sha256(data).hexdigest()==digest
        return json.loads(data)

    receipt = sealed('complete.json',SEAL)
    plan = sealed('plan.json','301b3a396a285603d923aa5e4f4e2ba511fa630a8e9ef2e44b99574b97ebdacb')
    assert sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()==receipt['pin']==PIN
    raw = receipt['batches']
    assert len(raw)==len(plan['tasks'])==36 and set(raw)=={f.stem for f in ROOT.glob('*.npz')}
    shape = (3,124,2,6,2)
    seen = np.zeros(shape,bool)
    score = np.zeros(shape,int)
    first = np.zeros(shape,int)
    second = np.zeros(shape,int)
    times = np.full((3,*shape),601,int)  # First, second, first Drill
    for key,pilot,rival,o,kw,_ in plan['tasks']:
        k,r = PILOTS.index(pilot),('dc','r2').index(rival)
        kit = ORDERS[o]
        base = 628000000+1000*r
        assert key==f'{rival}_{o}_{pilot}' and kw['a_kits']==[list(kit)]*124 and kw['seed_base']==base
        levels = np.random.default_rng(base^0x5a5a5a5a).permutation(124)
        with (ROOT/(key+'.npz')).open('rb') as stream:
            assert sha256(stream.read()).hexdigest()==raw[key]
            stream.seek(0)
            with np.load(stream,allow_pickle=False) as arc:
                tape,ticks,result = arc['tape'],arc['ticks'],arc['result']
        assert tape.shape==(150,248,24) and ticks.shape==result.shape==(248,)
        assert ((ticks>0)&(ticks<=600)).all() and (ticks[result==3]==600).all()
        for i in range(248):
            z = k,levels[i//2],r,o,i%2
            assert not seen[z] and 0<=result[i]<=3
            seen[z] = True
            score[z] = (-50,50,0,0)[result[i]]
            n = (ticks[i]+3)//4
            assert (tape[n:,i]==-1).all()
            acts = tape[:n,i,12:15]
            assert np.isin(acts,[0,1]).all()
            t,s = np.nonzero(acts)
            assert (tape[t,i,6:9]==kit).all()
            # An activation sharing its window with any other activation has
            # ambiguous ordinal identity. Both still count toward Drill incidence.
            for j,field in enumerate((first,second)):
                if j>=len(t):
                    break
                times[j][z] = min(4*(t[j]+1),ticks[i])
                field[z] = kit[s[j]] if (t==t[j]).sum()==1 else -1
            drill = t[s==kit.index(26)]
            if len(drill):
                times[2][z] = min(4*(drill[0]+1),ticks[i])
    assert seen.all() and seen.size==8928 and sealed('complete.json',SEAL)==receipt
    return first,second,times,score


def width(d,n):
    assert d.shape==(124,)
    return [int(d.sum())/(124*n),float(1.96*d.std(ddof=1)/(n*np.sqrt(124)))]


def summarize(events,points=False):
    # Orders occur on the same maps. Difference the two contrasts per map
    # before estimating the uncertainty of their interaction.
    values = events if points else 100*events
    sums = {}
    out = {}
    for group,which in [('all',np.ones(6,bool)),('drill_before_bow',DRILL_FIRST_SLOT),
                        ('bow_before_drill',~DRILL_FIRST_SLOT)]:
        x = values[:,:,:,which,:]
        sums[group] = x.sum(axis=(2,3,4))
        totals = x.mean(axis=(1,2,3,4)) if points else x.sum(axis=(1,2,3,4))//100
        out[group] = {'pp' if points else 'counts':totals.tolist()}
    sums['interaction'] = sums['drill_before_bow']-sums['bow_before_drill']
    for group,v in sums.items():
        out.setdefault(group,{})['paired_pp'] = {
            PILOTS[a]+'-'+PILOTS[b]:width(v[a]-v[b],24 if group=='all' else 12) for a,b in PAIRS}
    return out


def analyze():
    first,second,times,score = read()
    out = dict(seal=SEAL,pin=PIN,pilots=PILOTS,starts_per_pilot=2976,starts_per_order_stratum=1488,
               interaction='Drill earlier in kit minus Bow earlier in kit',early_pp=summarize(score,True))
    for h in (300,600):
        a = np.where(times[0]<=h,first,0)
        b = np.where(times[1]<=h,second,0)
        assert not ((a==0)&(b!=0)).any()
        group = out[str(h)] = dict(any_drill=summarize(times[2]<=h),bow_then_drill=summarize((a==4)&(b==26)))
        for label,array in [('first',a),('second',b)]:
            group[label] = {name:summarize(array==code) for code,name in NAMES.items()}
            for stratum,n in [('all',2976),('drill_before_bow',1488),('bow_before_drill',1488)]:
                assert (np.sum([x[stratum]['counts'] for x in group[label].values()],axis=0)==n).all()
        # Changes of actor also change histories. This is a decomposition of
        # the early score through tick 600, never an estimate of a forced edit.
        swaps = group['swaps'] = {}
        for u,l in PAIRS:
            to_bow = (a[l]==26)&(a[u]==4)
            to_drill = (a[l]==4)&(a[u]==26)
            switched = to_bow|to_drill
            d = (score[u]-score[l]).sum((1,2,3))
            effect = ((score[u]-score[l])*switched).sum((1,2,3))
            swaps[PILOTS[u]+'-'+PILOTS[l]] = dict(
                drill_to_bow=int(to_bow.sum()),bow_to_drill=int(to_drill.sum()),
                early_600_pp=width(effect,24),remaining_early_600_pp=width(d-effect,24))
    return out


if __name__=='__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only, assertions required')
    print(json.dumps(analyze(),indent=2,allow_nan=False))
