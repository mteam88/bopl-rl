"""Validate complete X01 evidence, reproduce the development fit, then unmask."""
import argparse
import json
from pathlib import Path
import re
import os

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

import xpanel as x
import analysis
import fit
import seat


def reservoir(f, side, eligible):
    rng = np.random.default_rng([f['policy'],side,81562005])
    keep = list(eligible[:128])
    for i,n in enumerate(eligible[128:],128):
        j = int(rng.integers(i+1))
        if j<128:
            keep[j] = n
    return sorted(keep)


def evidence(path):
    return {k:x.digest(path/k) for k in ('inputs.json','development.json','train.npz','valid.npz',
                                        'model.json','diagnostics.json','key.json')}


def check_game(r,f,side):
    assert r['kits']==[f['mine'],f['theirs']][::1-2*side]
    assert (r['side'],r['seed'],r['level'],r['opponent'])==(side,f['seed'],f['level'],f['opponent'])
    assert r['delay']==0 and 0<r['ticks']<=10800 and r['flags']&1 and not r['flags']&8
    assert r['prefix_ok'] and re.fullmatch('[0-9a-f]{64}',r['history'])
    n = (r['ticks']+3)//4
    assert r['decisions']==r['forward_rows']==n and r['rival_forwards']==2*n and r['rollouts']==0
    assert 0<=r['overrides']<=r['triggers']<=r['eligible']<=n and r['overflow']>=0
    assert len(r['choices'])==r['triggers'] and sum(j!=0 for _,j in r['choices'])==r['overrides']
    assert [i for i,_ in r['choices']]==sorted({i for i,_ in r['choices']})
    assert all(type(i)==type(j)==int and 0<=i<n and 0<=j<4 for i,j in r['choices'])
    for k in ('requested','activated'):
        assert len(r[k])==3 and all(type(v)==int and 0<=v<=r['ticks'] for v in r[k])
    assert min(r['deaths'],r['kills'])>=0 and len(r['player_flags'])==2
    win = [bool(v&2) for v in r['player_flags']]
    assert r['score']==(.5 if r['flags']&2 or win[0]==win[1] else float(win[side]))


def validate_dev(path,dev):
    receipts = json.loads((path/'development.json').read_bytes())
    assert len(receipts)==128
    splits = []
    for name, offset, end in [('train',0,96),('valid',96,128)]:
        expected = []
        for i in range(offset,end):
            f,r,side = dev[i//2],receipts[i],i%2
            assert (f['seed'],f['level'],side)==(r['seed'],r['level'],r['side'])
            assert 0<r['decisions']<=2700 and re.fullmatch('[0-9a-f]{64}',r['history'])
            assert r['eligible']==sorted(set(r['eligible'])) and all(0<=j<r['decisions'] for j in r['eligible'])
            assert r['selected']==reservoir(f,side,r['eligible'])
            expected.extend((f['seed'],f['level'],side,j) for j in r['selected'])
        with np.load(path/f'{name}.npz',allow_pickle=False) as z:
            arrays = dict(z)
        assert np.array_equal(np.column_stack([arrays[k] for k in ('seed','level','side','n')]),expected)
        assert arrays['logp'].shape==(len(expected),4,3) and np.isfinite(arrays['logp']).all()
        assert arrays['ready'].shape==(len(expected),3,2) and np.isin(arrays['ready'],[0,1]).all()
        splits.append(arrays)
    model,report = fit.fit(*splits)
    assert model==json.loads((path/'model.json').read_bytes()) and report==json.loads((path/'diagnostics.json').read_bytes())
    return model,report


def validate(path,pin):
    done = json.loads((path/'done.json').read_bytes())
    assert done['records']==x.digest(path/'games.jsonl') and done['freeze']==x.digest(path/'freeze.json')
    assert 0<done['cpu_seconds']<x.CAP
    manifest = json.loads((path/'freeze.json').read_bytes())
    assert evidence(path)==manifest['files']
    data = x.lock(path/'x01.so')
    assert x.pin(data)==pin and data==json.loads((path/'inputs.json').read_bytes())
    model,report = validate_dev(path,data['dev'])
    rows = [json.loads(line) for line in (path/'games.jsonl').read_bytes().splitlines()]
    assert len(rows)==len(set(manifest['order']))==1488 and [r['id'] for r in rows]==manifest['order']
    for i,r in enumerate(rows):
        check_game(r,data['test'][i//6],i//3%2)
    key = json.loads((path/'key.json').read_bytes())
    assert set(key)==set(manifest['order'])
    ordered = []
    for i in range(0,len(rows),3):
        group = {key[r['id']]:r for r in rows[i:i+3]}
        assert set(group)==set(x.ARMS) and not group['R']['triggers']
        for arm in 'PS':
            r = group[arm]
            assert r['triggers']==r['eligible']
            if not r['overrides']:
                assert all(r[k]==group['R'][k] for k in ('history','eligible','ticks','score','flags','player_flags'))
        base = (data['test'][i//6]['policy']<<32) | (i//3%2<<6)
        assert all(seat.placebo(model,base | (n<<8))==j for n,j in group['P']['choices'])
        ordered.append([group[a] for a in x.ARMS])
    return dict(done=done,development=report,**analysis.analyze(ordered))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path',type=Path)
    ap.add_argument('--pin',required=True)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError('requires assertions')
    print(json.dumps(validate(args.path,args.pin),indent=2,allow_nan=False))
