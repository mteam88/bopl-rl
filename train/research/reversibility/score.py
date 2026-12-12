"""Prespecified RV00 inclusive ITT and lane bootstrap. Pure CPU, no model imports."""
import json
from pathlib import Path
import numpy as np

LANES, WARMUP, ROUNDS = 112, 12, 20
POOL, SLOTS = 56, 8
NAMES = ('flip','pre_sd_flip','vary_a','vary_b','any_flip','unresolved','draw','timeout','decisive')


def metrics(fresh):
    assert len(fresh)==4
    # rows are A0B0, A0B1, A1B0, A1B1
    edges=[(0,2),(1,3),(0,1),(2,3)]
    flips=[fresh[i][1]*fresh[j][1]==-1 for i,j in edges]
    early=sum(f and max(fresh[i][4],fresh[j][4])<6960 for f,(i,j) in zip(flips,edges))
    ended=sum(r[2] for r in fresh)
    timeout=sum(r[3] for r in fresh)
    decisive=sum(abs(r[1]) for r in fresh)
    return np.array([sum(flips)/4,early/4,sum(flips[:2])/2,sum(flips[2:])/2,float(any(flips)),
                     1-ended/4,(ended-timeout-decisive)/4,timeout/4,decisive/4])


def positive(src):
    return bool(src[1] and 16<=src[0]<=96)


def validate(row):
    src=row['source']
    assert bool(row['fresh'])==(positive(src) or row['sampled'])
    assert row['audit']==((row['lane']+row['block'])%16==0)
    for i,(n,w,done,to,tick,overflow) in enumerate([src]+row['fresh']):
        cap=127 if i else 128
        assert 0<n<=cap and w in (-1,0,1) and done in (0,1) and to in (0,1) and overflow>=0
        assert done or (not w and not to and n==cap)
        assert not to or (not w and tick==10800)
        d=tick-4*row['age']
        assert 4*(n-1)<d<=4*n and (done or d==4*n) and tick<=10800


def weights(pos, strata, counts):
    """pos/strata: [lane,time], bootstrap counts: [draw,lane]."""
    c=counts[:,:,None]
    k=(pos*c).sum(axis=1,keepdims=True)
    q=np.where(pos,np.minimum(1,SLOTS/np.maximum(k,1)),np.maximum(SLOTS-k,0)/np.maximum(1,POOL-k))
    w=q*c
    ctrl=np.zeros_like(w)
    for g in range(6):
        eligible=(strata==g)*c
        mass=(q*eligible).sum(axis=1,keepdims=True)
        ctrl+=eligible*(mass/np.maximum(1,eligible.sum(axis=1,keepdims=True)))
    assert np.allclose(w.sum(1),SLOTS) and np.allclose(ctrl.sum(1),SLOTS)
    return w,ctrl


def estimate(pos,strata,y):
    counts=np.ones((1,POOL),int)
    w,c=weights(pos,strata,counts)
    def avg(a):
        return np.einsum('lt,ltm->m',a[0],y)/(SLOTS*ROUNDS)
    return np.array([avg(w),avg(c),y.mean(axis=(0,1))])


def bootstrap(pos,strata,y,rng):
    out=[]
    for _ in range(64):
        counts=rng.multinomial(POOL,np.full(POOL,1/POOL),size=64)
        w,c=weights(pos,strata,counts)
        out.extend(np.einsum('blt,lt->b',w-c,y)/(SLOTS*ROUNDS))
    return np.array(out)


def named(v):
    return dict(zip(NAMES,map(float,v)))


def summarize(rows):
    assert len(rows)==LANES*ROUNDS
    mask=np.zeros((LANES,ROUNDS),bool); strata=np.zeros_like(mask,dtype=int)
    y=np.zeros((LANES,ROUNDS,len(NAMES)))
    hist={}; src_games=set(); pos_games=set(); n=audited=overflow=steps=0
    for i,row in enumerate(rows):
        l,t=divmod(i,ROUNDS)
        assert (l,t)==(row['lane'],row['block'])
        validate(row)
        p=mask[l,t]=positive(row['source'])
        src_games.add(row['seed'])
        if p: pos_games.add(row['seed'])
        strata[l,t]=3*int(row['mixed'])+int(row['age']>=512)+int(row['age']>=1613)
        audited+=row['audit']
        overflow+=row['source'][5]
        if row['fresh']:
            n+=1
            steps+=sum(f[0] for f in row['fresh'])
            overflow+=sum(f[5] for f in row['fresh'])
            m=metrics(row['fresh']); y[l,t]=m*(1 if p else 4)
            z=hist.setdefault(row['level'],[0,0,0,0])
            z[int(p)]+=1; z[int(p)+2]+=int(m[4])
    rng=np.random.default_rng(82631302)
    vals=[]; diffs=[]
    for l in range(0,LANES,POOL):
        s=slice(l,l+POOL)
        vals.append(estimate(mask[s],strata[s],y[s]))
        diffs.append(bootstrap(mask[s],strata[s],y[s,:,0],rng))
    pr,ctrl,plain=np.mean(vals,axis=0)
    pool_deltas=[float(v[0,0]-v[1,0]) for v in vals]
    lo,hi=np.quantile(np.mean(diffs,axis=0),[.025,.975]).tolist()
    supply=mask.reshape(-1,POOL,ROUNDS).sum(axis=1).ravel()
    dose=float(np.minimum(supply,SLOTS).mean())
    delta=pr-ctrl
    gate=bool(delta[0]>=.01 and lo>0 and min(pool_deltas)>0 and dose>=2 and delta[1]>0)
    return dict(roots=len(rows),games_with_roots=len(src_games),positives=int(mask.sum()),positive_games=len(pos_games),
                sampled_roots=n,branches=4*n,branch_steps=steps,source_steps=LANES*(WARMUP+ROUNDS)*128,
                audited_roots=audited,overflow_measured_suffixes=overflow,priority=named(pr),matched=named(ctrl),
                uniform=named(plain),delta=named(delta),flip_ci95=[lo,hi],pool_flip_deltas=pool_deltas,
                positives_by_barrier=supply.tolist(),capped_mean_supply=dose,advance_to_replication=gate,
                map_counts_negative_positive_anyflipneg_anyflippos=hist)


if __name__=='__main__':
    print(json.dumps(summarize([json.loads(line) for line in Path(__file__).with_name('roots.jsonl').read_text().splitlines()]),indent=2))
