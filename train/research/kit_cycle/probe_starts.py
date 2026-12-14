"""Post hoc KC08 diagnostic. Voluntary starts after a previous forced change."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]/'native/artifacts/rl/kc08'
C = 'f315515dd4ac22898039460f55f4a0c2eb33333c199df3b22b563b1ad9811407'
NAMES = ('teacher','blend','student','sampled')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def masks(lengths,previous,legal,hold_left):
    index = np.arange(len(previous))
    time = index-np.repeat(lengths.cumsum()-lengths,lengths)
    forced = (hold_left==0) & ~legal[index,previous]
    idle = (time!=0) & (hold_left==0) & ~forced & ((previous&14)==0)
    after = (time!=0) & np.roll(forced,1)
    return idle,after,time


def by_request(probs,sampled,kits):
    # Classify a chord once. Singleton requests retain the original slot label.
    bins = {}
    groups = dict(slot0=[2],slot1=[4],slot2=[8],double=[6,10,12],triple=[14])
    for name,keys in groups.items():
        hit = np.isin(np.arange(16)&14,keys)
        bins[name] = np.column_stack([probs[:,:,hit].sum(2),hit[sampled]])
    result = {key:bins[key] for key in ('double','triple')}
    for slot in range(3):
        for key in np.unique(kits[:,slot]):
            if key<0:
                continue
            result.setdefault(str(key),np.zeros_like(bins['double']))
            take = kits[:,slot]==key
            result[str(key)][take] += bins['slot'+str(slot)][take]
    return result


def analyze(data,summary,rows):
    lengths = data['lengths']
    idle,after,time = masks(lengths,data['previous'],data['legal'],data['hold_left'])
    logits = np.where(data['legal'][:,None,:],data['logits'].astype(float),-np.inf)
    probs = np.exp(logits-logits.max(axis=2,keepdims=True))
    probs /= probs.sum(2,keepdims=True)
    p = np.column_stack([probs[:,:,2:].sum(2),data['sampled']>=2])
    game = np.repeat(np.arange(len(lengths)),lengths)
    kits = np.array([x['a_kit'] if j<128 else [-1]*3 for j,x in enumerate(rows)])[game]
    starts = by_request(probs,data['sampled'],kits)
    np.testing.assert_allclose(sum(starts.values())[game<128],p[game<128])

    def cell(take,offset,values=p):
        totals = values[take].sum(0)
        games = np.unique(game[take])
        # Total excess expected starts per dealt pair, including pairs with zero support.
        excess = np.bincount(game[take]//2,weights=values[take,2]-values[take,0],minlength=124)
        lo = offset//2
        x = excess[lo:lo+32]
        return dict(games=int(len(games)),rows=int(take.sum()),starts=dict(zip(NAMES,totals.tolist())),
                    excess_per_pair=[float(x.mean()),float(1.96*x.std(ddof=1)/np.sqrt(32))])
    results = {}
    for offset,name in [(0,'roll'),(64,'bow')]:
        active = idle & (game>=offset) & (game<offset+64)
        row = results[name] = dict(all=cell(active,offset))
        def requests(take):
            keys = ['double','triple',*map(str,sorted(rows[offset]['a_kit']))]
            return {key:cell(take,offset,starts[key]) for key in keys}
        row['requests'] = requests(active)
        s = summary[name]
        assert row['all']['rows']==s['from_idle']
        for actor in NAMES[:-1]:
            np.testing.assert_allclose(row['all']['starts'][actor],s['distributions'][actor]['start'])
        assert row['all']['starts']['sampled']==s['student_counts']['start']
        for period,take in [('early',time<150),('later',time>=150)]:
            row[period] = dict(all=cell(active & take,offset),after_forced=cell(active & take & after,offset),
                               rest=cell(active & take & ~after,offset),requests=requests(active & take))
    return results


def main():
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions')
    path = ROOT/'complete.json'
    assert digest(path)==C
    probe = json.loads(path.read_bytes())['probe']
    tape = ROOT/'buttons.npz'
    assert digest(tape)==probe['trace']
    with np.load(tape,allow_pickle=False) as archive:
        raw = ROOT/'probe.jsonl'
        assert digest(raw)==probe['raw']
        report = analyze(dict(archive),probe['stats'],list(map(json.loads,raw.read_bytes().splitlines())))
    assert digest(tape)==probe['trace'] and digest(path)==C
    print(json.dumps(dict(seal=C,results=report),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
