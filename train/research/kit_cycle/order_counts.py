"""Independent reconstruction of training deals. Run on closed studies only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

A = Path(__file__).resolve().parents[3]/'native/artifacts/rl'
PINS = {'ks02':'d9729c54aee3f7c9d8bb8946adb536f641775a6bdf7fd5954a3d752a20194719',
        'ks04':'4b0da1f4e5e1bc5babaf5e578fb270a43507938a022d26719b6fe014b94ecbc9',
        'ks03':'0f5f4b03622b43392df60587a741d00db89d046f01f51cf321a3a327d3745187'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def stream(worker,seed,n):
    def step(z):
        z ^= (z<<13)&0xffffffff
        z ^= z>>17
        return (z^(z<<5))&0xffffffff
    x = ((seed^worker)*747796405+2891336453)%2**32
    y = ((worker*2654435761)^seed^0x9e3779b9)%2**32 or 1
    for _ in range(n):
        m = step(step(x))
        x,y = step(m),step(y)
        yield m%111,x%256,y%2


def reconstruct(root,job,table):
    n = job['updates']
    data = np.memmap(root/'deals.bin',dtype='<i4',mode='r').reshape(n+1,192,32)
    maps = sorted(read(root/'train/config.json')['training_maps'])
    assert len(set(maps))==111
    assert np.array_equal(table,np.loadtxt(root/'lineups.txt',dtype=int,delimiter=','))
    table = np.asarray(table)
    tally = np.zeros((2,256,2),dtype=int)
    bounds = Counter()
    for worker in range(192):
        log = data[:,worker]
        idx = log[:,6]-1
        assert idx[0]==1 and np.all((np.diff(idx)>=0)&(np.diff(idx)<=128))
        a,deal,seat = np.array(list(stream(worker,job['seed'],int(idx[-1])+1))).T
        assert np.array_equal(log[:,28],np.asarray(maps)[a[idx]])
        assert np.array_equal(log[:,4],seat[idx]) and not log[:,29:].any()
        assert np.array_equal(log[:,7],np.arange(n+1)*128)
        kit = table[deal[idx]]
        physical = np.where(seat[idx,None],np.roll(kit,3,axis=1),kit)
        assert np.array_equal(physical,log[:,22:28])
        # Skip setup and the final open deal. A completed deal may span many boundaries.
        completed = np.arange(1,idx[-1])
        inferred = ~np.isin(completed,idx)
        np.add.at(tally,(inferred.astype(int),deal[completed],seat[completed]),1)
        # For each 128-decision interval the possible active deals range from its
        # initial index to its final index inclusive. A final reset can be unused.
        is_roll = (np.sort(table[deal,:3],axis=1)==[14,16,28]).all(axis=1)
        cum = np.r_[0,is_roll.cumsum()]
        overlap = cum[idx[1:]+1]-cum[idx[:-1]]
        bounds['min'] += 128*int((overlap==np.diff(idx)+1).sum())
        bounds['max'] += 128*int((overlap>0).sum())
    witness = read(root/'witness.json')['exposure']
    assert np.array_equal(tally,[witness['boundary_witnessed'],witness['reconstruction_only']])
    games = Counter()
    for row,count in zip(table,tally.sum(axis=(0,2)),strict=True):
        games[','.join(map(str,row[:3]))] += int(count)
    assert sum(games.values())==read(root/'receipt.json')['matches']
    return dict(witnessed=int(tally[0].sum()),inferred=int(tally[1].sum()),
                games=sum(games.values()),min_per_row_seat=int(tally[0].min()),
                roll_decision_bounds=dict(bounds),decisions=n*24576,
                by_order=games if len(games)<=12 else None)


def main(name,seal):
    d = A/name
    assert __debug__ and sha(d/'complete.json')==seal
    close = read(d/'complete.json')
    plan = read(d/'plan.json')
    assert plan['pin']==PINS[name] and sha(d/'plan.json')==close['allocation']
    assert hashlib.sha256((json.dumps(plan['spec'],sort_keys=True,separators=(',',':'))+'\n').encode()).hexdigest()==PINS[name]
    out = {}
    for job in plan['spec']['trials']:
        key = job['name']
        root = d/key
        assert sha(root/'receipt.json')==close['records'][key]
        receipt = read(root/'receipt.json')
        assert receipt['pin']==plan['pin'] and sha(Path(receipt['path']))==receipt['endpoint']['sha256']
        assert all(sha(root/k)==v for k,v in receipt['outputs'].items())
        out[key] = reconstruct(root,job,plan['spec']['tables'][key])
    return dict(seal=seal,arms=out)


if __name__=='__main__':
    print(json.dumps(main(*sys.argv[1:]),indent=2))
