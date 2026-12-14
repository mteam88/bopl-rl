"""Independent KC06 reconstruction from files. Does not import the experiment."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

D = Path(__file__).resolve().parents[3]/'native/artifacts/rl/kc06'
PIN = '25d4f44db9d07420b9abd1fda055b027996c8b7b99497b48eff977f03ae2a7a6'
P = ('base','ordinary','prior','g','broad','blend','new')
V = ('dc','r2')
T = ('exact','swap','other')
F = [(16,28,14),(4,37,26)]
B = [(9,20,2),(20,6,2),(9,37,2),(20,11,2)]
U = [i for i in range(2,39) if i not in (12,15)]


def generate(n,t):
    seed = 621000000 + 2000*n + 1000*(t=='other')
    maps = np.random.default_rng(seed^0x5a5a5a5a).permutation(124)
    rng = np.random.default_rng(seed)
    right = rng.choice(U,(124,3)).tolist()
    for j in range(124):
        ordered = F[j%2] if j<62 else B[(j-62)%4]
        if t=='other':
            while True:
                x = rng.choice(U,3).tolist()
                if all(sorted(x)!=sorted(y) for y in F+B):
                    break
        elif t=='exact':
            x = list(ordered)
        else:
            phase = j//2 if j<62 else (j-62)//4
            perm = [(1,0,2),(0,2,1),(2,1,0)][(phase+n)%3]
            x = [ordered[k] for k in perm]
        for side in [0,1]:
            yield dict(seed_base=seed,pair=j,side=side,seed=seed+j,map=int(maps[j]),a_kit=x,
                       kits=right[j]+x if side else x+right[j])


def expected(tasks):
    for rival,track,model,rows in tasks:
        for row in rows:
            keys = ['pooled',track,rival,f'{rival}_{track}']
            if track!='other':
                keys += [track+('_film' if row['pair']<62 else '_brawl')]
            for k in keys:
                yield k,model,row


def interval(delta):
    return [delta.mean(),delta.std(ddof=1)*1.96/np.sqrt(124)]


def compare(tasks,score):
    # One value per map and participant. Separate draw and late receipts.
    cells = defaultdict(list)
    for key,model,row in expected(tasks):
        cells[key,model].append(row)
    assert set(cells)=={(key,p) for key in score['groups'] for p in P}
    by_map = {}
    for (key,model),rows in cells.items():
        report = score['groups'][key][model]
        counts = Counter(x['outcome'] for x in rows)
        assert [len(rows),counts['a'],counts['b'],counts['draw']]==[
            report[k] for k in ['games','wins','losses','draws']]
        z = np.array([dict(a=1,b=-1,draw=0)[x['outcome']] for x in rows])
        ticks = np.array([x['ticks'] for x in rows])
        assert (ticks>=6960).sum()==report['late'] and (ticks==10800).sum()==report['timeouts']
        np.testing.assert_allclose([.5+.5*z.mean(),.5+.5*(z*(ticks<6960)).mean()],
                                   [report['score'],report['late_as_draw']])
        if key.endswith(('_film','_brawl')):
            assert len(rows)==248
            continue
        indices = [x['map'] for x in rows]
        assert set(np.bincount(indices,minlength=124))=={len(rows)//124}
        by_map[key,model] = 50*np.bincount(indices,weights=z)*124/len(rows)
    for (key,model),x in by_map.items():
        np.testing.assert_allclose(interval(by_map[key,'new']-x),
            score['groups'][key][model]['student_minus_this_pp'],atol=1e-11)
    change = {k:by_map['swap',k]-by_map['exact',k] for k in P}
    for k in P:
        np.testing.assert_allclose(interval(change[k]),score['swap_minus_exact_pp'][k],atol=1e-11)
        np.testing.assert_allclose(interval(change['new']-change[k]),score['relative_swap_pp'][k],atol=1e-11)


def main(seal):
    raw = (D/'receipt.json').read_bytes()
    assert __debug__ and sha256(raw).hexdigest()==seal
    rec = json.loads(raw)
    plan = json.loads((D/'plan.json').read_bytes())
    assert rec['pin']==PIN and len(rec['games'])==42 and len(rec['parity'])==9
    for k,v in plan['paths'].items():
        assert plan['models'][k]==[sha256(Path(v+s).read_bytes()).hexdigest() for s in ('','.json')]
    tasks = []
    for n,v in enumerate(V):
        for t in T:
            schedule = list(generate(n,t))
            for k in P:
                key = f'{v}_{t}_{k}'
                tape = (D/(key+'.jsonl')).read_bytes()
                assert sha256(tape).hexdigest()==rec['games'][key]['sha256']
                rows = list(map(json.loads,tape.splitlines()))
                for x,y in zip(rows,schedule,strict=True):
                    assert all(x[f]==z for f,z in y.items())
                    assert [x['a'],x['b']]==[plan['paths'][k],plan['paths'][v]]
                    assert 0<x['ticks']<=10800 and (x['ticks']==10800)==(x['draw_kind']=='timeout')
                    b = x['behavior']
                    assert (x['ticks']+3)//4==b['decisions']==b['free_a']+b['latched_a']==b['free_b']+b['latched_b']
                tasks.append((v,t,k,rows))
    compare(tasks,json.loads((D/'score.json').read_bytes()))
    print('Verified all 10,416 assignments, hashes, counts, late recodings, deltas and order interactions.')


if __name__=='__main__':
    main(sys.argv[1])
