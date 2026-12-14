"""KC04 independent schedule and paired result check. No experiment imports."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
A = ROOT/'native/artifacts/rl'
D = A/'kc04'
P = ('base','prior','oldmean','ordinary','mean','new')
F = [(16,28,14),(4,37,26)]
B = [(9,20,2),(20,6,2),(9,37,2),(20,11,2)]
U = [i for i in range(2,39) if i not in (12,15)]


def check(seal):
    raw = (D/'receipt.json').read_bytes()
    assert __debug__ and sha256(raw).hexdigest()==seal
    info = json.loads(raw)
    plan = json.loads((D/'plan.json').read_text())
    for name,file in plan['paths'].items():
        assert plan['models'][name]==[sha256(Path(file+suffix).read_bytes()).hexdigest()
                                      for suffix in ('','.json')]
    assert len(info['games'])==26
    report = json.loads((D/'score.json').read_bytes())
    all_data = {}
    names = ('film','brawl','rotate','other')
    for n,k in enumerate(names):
        rival = ('base','base','r2','k2')[n]
        seed = 617000000+1000*n
        maps = np.random.default_rng(seed^0x5a5a5a5a).permutation(124)
        rng = np.random.default_rng(seed)
        opp = rng.choice(U,size=(124,3)).tolist()
        kits = []
        if k=='film':
            opp[:62] = [[3,2,10],[4,2,30]]*31
            kits = F*62
        if k=='brawl':
            kits = B*31
        if k=='rotate':
            for i in range(124):
                row = F[i%2] if i<62 else B[(i-62)%4]
                shift = 2-(i//(2 if i<62 else 4))%2
                kits.append(tuple(np.roll(row,-shift)))
        if k=='other':
            while len(kits)<124:
                x = tuple(rng.choice(U,3))
                if not any(sorted(x)==sorted(z) for z in B+F):
                    kits.append(x)
        data = {}
        for pilot in P+((k,) if n<2 else ()):
            key = k+'_'+pilot
            tape = (D/(key+'.jsonl')).read_bytes()
            receipt = info['games'][key]
            assert sha256(tape).hexdigest()==receipt['sha256']
            assert len(tape.splitlines())==248
            z = np.zeros((124,2))
            for j,line in enumerate(tape.splitlines()):
                g = json.loads(line)
                pair,side = divmod(j,2)
                x,y = list(kits[pair]),opp[pair]
                assert g['a_kit']==x and g['kits']==(y+x if side else x+y)
                assert [g['seed'],g['map'],g['side']]==[seed+pair,maps[pair],side]
                assert [g['a'],g['b']]==[plan['paths'][pilot],plan['paths'][rival]]
                assert (g['ticks']+3)//4==g['behavior']['decisions']
                assert (g['draw_kind']=='timeout')==(g['ticks']==10800)
                z[g['map'],side] = dict(a=1,b=-1,draw=0)[g['outcome']]
            data[pilot] = z
        all_data[k] = data
    all_data['pooled'] = {a:np.hstack([all_data[k][a] for k in names]) for a in P}
    for track,group in all_data.items():
        for pilot,z in group.items():
            item = report[track][pilot]
            counts = Counter(z.flat)
            assert [item[k] for k in ('wins','losses','draws')]==[counts[i] for i in (1,-1,0)]
            np.testing.assert_allclose(.5+.5*z.mean(),item['score'])
            for baseline in P:
                by_map = (z-group[baseline]).mean(1)*50
                np.testing.assert_allclose([by_map.mean(),1.96*by_map.std(ddof=1)/np.sqrt(124)],
                                           item['deltas'][baseline],atol=1e-12)
    print('Verified 6,448 rows, 26 hashes, all point deltas and half-widths.')


if __name__=='__main__':
    check(sys.argv[1])
