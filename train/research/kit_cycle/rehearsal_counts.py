"""CPU-only KS05 check after closure. Both arguments are external SHA-256 pins."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import os
import sys

import numpy as np

import order_counts as deals

ROOT = deals.A/'ks05'
SEED = 134927
UPDATES = 10000
KITS = dict(roll=[(16,28,14)], bow=[(4,37,26)],
            brawl=[(9,20,2),(20,6,2),(9,37,2),(20,11,2)], other=[])
LABEL = {tuple(sorted(kit)):key for key,kits in KITS.items() for kit in kits}
QUOTA = dict(joint=dict(roll=128,bow=128),mixed=dict(roll=96,bow=96,brawl=32,other=32),
             ordinary=dict(other=256))


def families(table):
    return [LABEL.get(tuple(sorted(row[:3])),'other') for row in table]


def assignments(tables):
    assert set(tables)==set(QUOTA)
    for name,table in tables.items():
        assert len(table)==256 and all(len(row)==6 for row in table)
        assert Counter(families(table))==QUOTA[name]
        orders = Counter(tuple(row[:3]) for row in table)
        for key in QUOTA[name]:
            for kit in KITS[key]:
                counts = [orders[x] for x in permutations(kit)]
                assert min(counts)>0
                if key=='brawl':
                    assert sum(counts)==8
                elif name=='mixed':
                    assert counts==[16]*6
    assert len({tuple(tuple(row[3:]) for row in table) for table in tables.values()})==1


def bounds(labels,indices):
    """An interval spans [initial, final] deals, including a possibly unused reset.

    For each family, find the next matching and next nonmatching deal at
    each interval start. All 128 decisions count towards the lower bound
    only when even the last possible deal has that label.
    """
    lo,hi = indices[:-1],indices[1:]
    positions = np.arange(len(labels))
    def next_at_start(mask):
        hits = np.where(mask,positions,len(labels))
        return np.minimum.accumulate(hits[::-1])[::-1][lo]
    return np.array([[128*np.count_nonzero(next_at_start(labels!=key)>hi),
                      128*np.count_nonzero(next_at_start(labels==key)<=hi)] for key in KITS])


def summarize(root,job,table):
    # This verifies every boundary map, seat, deal and clock against the
    # independent reset stream, plus the full 2 x 256 x 2 witness matrix.
    report = deals.reconstruct(root,job,table)
    groups = np.asarray(families(table))
    snapshots = np.memmap(root/'deals.bin',dtype='<i4',mode='r').reshape(job['updates']+1,192,32)
    totals = np.zeros((len(KITS),2),np.int64)
    for worker,log in enumerate(snapshots.transpose(1,0,2)):
        index = log[:,6]-1
        stream = deals.stream(worker,job['seed'],int(index[-1])+1)
        codes = np.fromiter((row for _,row,_ in stream),dtype=int)
        totals += bounds(groups[codes],index)
    witness = deals.read(root/'witness.json')['exposure']
    seen,extra = (np.asarray(witness[k]) for k in ('boundary_witnessed','reconstruction_only'))
    by_family = report['families'] = {}
    for key,(lo,hi) in zip(KITS,totals.tolist(),strict=True):
        mask = groups==key
        witnessed,inferred = int(seen[mask].sum()),int(extra[mask].sum())
        by_family[key] = dict(rows=int(mask.sum()),games=witnessed+inferred,
                              witnessed=witnessed,inferred=inferred,
                              min_per_row_seat=int(seen[mask].min()) if mask.any() else None,
                              decision_bounds=dict(min=lo,max=hi))
        assert 0<=lo<=hi<=report['decisions']
    for field in ('games','witnessed','inferred'):
        assert sum(row[field] for row in by_family.values())==report[field]
    assert totals[:,0].sum()<=report['decisions']<=totals[:,1].sum()
    assert report['roll_decision_bounds']==by_family['roll']['decision_bounds']
    return report


def main(pin,seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only, assertions required')
    close = ROOT/'complete.json'
    assert deals.sha(close)==seal
    done = deals.read(close)
    assert deals.sha(ROOT/'plan.json')==done['allocation']
    plan = deals.read(ROOT/'plan.json')
    spec = plan['spec']
    raw = json.dumps(spec,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'
    assert sha256(raw.encode()).hexdigest()==plan['pin']==pin and spec['protocol']=='KS05'
    jobs = spec['trials']
    assert len(jobs)==3 and {job['name'] for job in jobs}==set(QUOTA)==set(done['records'])
    assignments(spec['tables'])
    arms,endpoints = {},set()
    for job in jobs:
        name = job['name']
        assert job['seed']==SEED and job['updates']==UPDATES
        root = ROOT/name
        assert deals.sha(root/'receipt.json')==done['records'][name]
        rec = deals.read(root/'receipt.json')
        assert rec['pin']==pin and rec['seed']==SEED and rec['updates']==UPDATES
        assert rec['learner_steps']==UPDATES*24576
        assert {'deals.bin','witness.json','lineups.txt','train/config.json'}<=rec['outputs'].keys()
        assert all(deals.sha(root/k)==v for k,v in rec['outputs'].items())
        folder = root/'train/checkpoints'
        for key,n in [('initial',0),('endpoint',2*rec['learner_steps'])]:
            path = folder/f'policy-{n:09d}.bin'
            assert deals.sha(path)==rec[key]['sha256']
            assert deals.sha(path.with_suffix('.bin.json'))==rec[key]['metadata_sha256']
        assert rec['initial']['sha256']==spec['proposal']['parent']['sha256']
        assert rec['path']==str(path) and rec['endpoint']['sha256']!=rec['initial']['sha256']
        endpoints.add(rec['endpoint']['sha256'])
        arms[name] = summarize(root,job,spec['tables'][name])
    assert len(endpoints)==3 and deals.sha(close)==seal
    return dict(pin=pin,seal=seal,arms=arms)


if __name__=='__main__':
    print(json.dumps(main(*sys.argv[1:]),indent=2))
