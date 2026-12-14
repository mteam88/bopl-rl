"""Independent read of the sealed KC02 raw rows. No imports from the experiment."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
import sys

import numpy as np

A = Path(__file__).resolve().parents[3]/'native/artifacts/rl'
OUT = A/'kc01/fresh'


def read(seal):
    payload = (OUT/'receipt.json').read_bytes()
    assert __debug__ and sha256(payload).hexdigest()==seal
    receipt = json.loads(payload)
    scores = json.loads((OUT/'score.json').read_bytes())
    assert len(receipt['batches'])==22
    kits = dict(brawl=[[9,20,2],[20,6,2],[9,37,2],[20,11,2]], film=[[16,28,14],[4,37,26]])
    pool = [i for i in range(2,39) if i not in (12,15)]
    total = 0
    for track_id,track in enumerate(('brawl','film','other')):
        results = defaultdict(dict)
        for j in (0,1):
            base = 613000000+1000*(3*j+track_id)
            maps = np.random.default_rng(base^0x5a5a5a5a).permutation(124)
            rng = np.random.default_rng(base)
            other = rng.choice(pool,(124,3)).tolist()
            if track=='film':
                other[:62] = [[3,2,10],[4,2,30]]*31
            own = []
            while len(own)<124:
                if track in kits:
                    own.extend(kits[track])
                else:
                    triple = rng.choice(pool,3).tolist()
                    if triple not in kits['brawl']+kits['film']:
                        own.append(triple)
            names = ['parent','mean','student']+([track] if track in kits else [])
            for pilot in names:
                key = f'{track}_{j}_{pilot}'
                raw = (OUT/(key+'.jsonl')).read_bytes()
                assert sha256(raw).hexdigest()==receipt['batches'][key]['sha256']
                lines = raw.splitlines()
                assert len(lines)==248
                for i,line in enumerate(lines):
                    g = json.loads(line)
                    pair,seat = divmod(i,2)
                    x,y = own[pair],other[pair]
                    assert (g['side'],g['seed'],g['map'])==(seat,base+pair,maps[pair])
                    assert g['a_kit']==x and g['kits']==(y+x if seat else x+y)
                    assert 0<g['ticks']<=10800 and (g['draw_kind']=='timeout')==(g['ticks']==10800)
                    z = {'a':1,'b':-1,'draw':0}[g['outcome']]
                    results[pilot][j,int(maps[pair]),seat] = (z,z if g['ticks']<=600 else 0)
                    total += 1
        def array(name):
            m = results[name]
            return np.array([m[b,i,s] for i in range(124) for b in (0,1) for s in (0,1)])
        for name in names:
            sc = scores[track][name]
            z = array(name)
            counts = Counter(z[:,0])
            assert [sc[x] for x in ('wins','losses','draws')]==[counts[i] for i in (1,-1,0)]
            assert isclose(.5+.5*z[:,0].mean(),sc['score'])
            for key,baseline in [('vs_parent','parent'),('vs_mean','mean'),('vs_teacher',track)]:
                if key not in sc:
                    continue
                diff = 50*(z-array(baseline))
                spread = diff[:,0].reshape(124,4).mean(1).std(ddof=1)*1.96/sqrt(124)
                np.testing.assert_allclose([*diff.mean(0),spread],
                    [sc[key][field] for field in ('pp','early_pp','half95')],atol=1e-10)
    assert total==5456
    print('All',total,'games, assignments, counts, paired deltas and map intervals agree.')


if __name__=='__main__':
    read(sys.argv[1])
