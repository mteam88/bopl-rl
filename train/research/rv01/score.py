"""RV01: all continuations observed. Root outcomes include non-endings."""
import numpy as np

POOL, SLOTS, ROUNDS = 56, 8, 16
NAMES = ('flip','pre_sd_flip','vary_a','vary_b','any_flip','unresolved','draw','timeout','decisive','joint_decisive')


def stagger(lane):
    return 1024 + int(np.random.default_rng([93170011,lane]).integers(2700))


def metrics(fresh):
    assert len(fresh)==4
    edges=[(0,2),(1,3),(0,1),(2,3)]
    products=[fresh[i][1]*fresh[j][1] for i,j in edges]
    flips=[x==-1 for x in products]
    early=sum(f and max(fresh[i][4],fresh[j][4])<6960 for f,(i,j) in zip(flips,edges))
    ended=sum(r[2] for r in fresh)
    timeout=sum(r[3] for r in fresh)
    decisive=sum(abs(r[1]) for r in fresh)
    return np.array([sum(flips)/4,early/4,sum(flips[:2])/2,sum(flips[2:])/2,float(any(flips)),
                     1-ended/4,(ended-timeout-decisive)/4,timeout/4,decisive/4,sum(map(abs,products))/4])


def positive(src):
    return bool(src[1] and 16<=src[0]<=96)


def validate(row):
    assert row['total']==stagger(row['lane'])+128*row['block']
    assert len(row['fresh'])==4 and row['audit']==((row['lane']+row['block'])%16==0)
    for i,(n,w,done,to,tick,overflow) in enumerate([row['source']]+row['fresh']):
        cap=127 if i else 128
        assert 0<n<=cap and w in (-1,0,1) and done in (0,1) and to in (0,1) and overflow>=0
        assert done or (not w and not to and n==cap)
        assert not to or (not w and tick==10800)
        d=tick-4*row['age']
        assert 4*(n-1)<d<=4*n and (done or d==4*n) and tick<=10800


def cells(age, mixed):
    # Two distinct SD transitions, even where they split a 128-decision bin.
    phase=(age>=1613).astype(int)+(age>=1740).astype(int)
    return ((age//128)*3+phase)*2+mixed


def weights(pos, strata, counts):
    """Exact barrier inclusion probabilities × lane multiplicity per bootstrap."""
    c=counts[:,:,None]
    k=(pos*c).sum(axis=1,keepdims=True)
    q=np.where(pos,np.minimum(1,SLOTS/np.maximum(k,1)),np.maximum(SLOTS-k,0)/np.maximum(1,POOL-k))
    w=q*c
    # Aggregate over all copies from each cell, then broadcast back to copies.
    index=np.unique(strata+256*np.arange(strata.shape[1]),return_inverse=True)[1].reshape(strata.shape)
    count=index.max()+1
    offsets=index[None]+count*np.arange(len(c))[:,None,None]
    def total(x):
        return np.bincount(offsets.ravel(),np.broadcast_to(x,w.shape).ravel(),minlength=count*len(c))[offsets]
    ctrl=c*total(w)/np.maximum(1,total(c))
    assert np.allclose(w.sum(1),SLOTS) and np.allclose(ctrl.sum(1),SLOTS)
    return w,ctrl


def clock(age):
    rank=np.where(age<=2684,age,-1)
    threshold=np.sort(rank,axis=0)[-SLOTS]
    chosen=rank>threshold
    tie=rank==threshold
    return chosen+tie*((SLOTS-chosen.sum(0))/tie.sum(0))


def estimate(pos,strata,y,age,rng):
    w,c=weights(pos,strata,np.ones((1,POOL),int))
    denom=SLOTS*ROUNDS
    def avg(a): return np.einsum('lt,ltm->m',a,y)/denom
    vals=np.array([avg(w[0]),avg(c[0]),avg(clock(age)),y.mean(axis=(0,1))])
    tv=float(abs(w-c).sum()/(2*denom))
    fixed=((w[0]-c[0])*y[:,:,0]).sum(axis=1)/denom
    out=[]
    for _ in range(64):
        counts=rng.multinomial(POOL,np.full(POOL,1/POOL),size=64)
        m,n=weights(pos,strata,counts)
        out.append(np.column_stack([np.einsum('blt,lt->b',m-n,y[:,:,0])/denom,counts@fixed]))
    return vals,tv,np.concatenate(out)


def named(v):
    result=dict(zip(NAMES,map(float,v)))
    result['flip_given_joint_decisive']=float(v[0]/v[-1]) if v[-1] else None
    return result


def decompose(p,c):
    if not p[-1] or not c[-1]: return None
    u,v=p[0]/p[-1],c[0]/c[-1]
    j=(p[-1]-c[-1])*(u+v)/2
    conditional=(u-v)*(p[-1]+c[-1])/2
    assert np.isclose(j+conditional,p[0]-c[0])
    return dict(joint_decisive=float(j),conditional_flip=float(conditional))


def summarize(rows,first,stop):
    lanes=stop-first
    assert len(rows)==lanes*ROUNDS and lanes%POOL==0
    mask=np.zeros((lanes,ROUNDS),bool); age=np.zeros_like(mask,dtype=int); mixed=np.zeros_like(mask)
    y=np.zeros((lanes,ROUNDS,len(NAMES)))
    src_games=set(); pos_games=set(); audited=overflow=steps=0
    support={}
    for i,row in enumerate(rows):
        l,t=divmod(i,ROUNDS)
        assert (l+first,t)==(row['lane'],row['block'])
        validate(row)
        p=mask[l,t]=positive(row['source'])
        src_games.add(row['seed'])
        if p: pos_games.add(row['seed'])
        age[l,t]=row['age']; mixed[l,t]=row['mixed']
        audited+=row['audit']
        overflow+=row['source'][5]+sum(f[5] for f in row['fresh'])
        steps+=sum(f[0] for f in row['fresh'])
        y[l,t]=metrics(row['fresh'])
    for label,p in [('positive',mask),('negative',~mask)]:
        subset=[rows[i] for i in np.flatnonzero(p & (y[:,:,0]>0))]
        support[label]=dict(roots=int(p.sum()),flip_edges=int(y[p,0].sum()*4),
                            joint_decisive_edges=int(y[p,-1].sum()*4),flip_roots=len(subset),
                            flip_lanes=len({r['lane'] for r in subset}),flip_games=len({r['seed'] for r in subset}),
                            flip_maps=len({r['level'] for r in subset}))
    rng=np.random.default_rng([93170012,first]); strata=cells(age,mixed)
    values=[]; tvs=[]; boots=[]
    for l in range(0,lanes,POOL):
        s=slice(l,l+POOL)
        vals,tv,boot=estimate(mask[s],strata[s],y[s],age[s],rng)
        values.append(vals); tvs.append(tv); boots.append(boot)
    pr,ctrl,cheap,plain=np.mean(values,axis=0)
    pool_deltas=[float(v[0,0]-v[1,0]) for v in values]
    primary_ci,fixed_ci=np.quantile(np.mean(boots,axis=0),[.025,.975],axis=0).T.tolist()
    supply=mask.reshape(-1,POOL,ROUNDS).sum(axis=1).ravel()
    dose=float(np.minimum(supply,SLOTS).mean())
    delta=pr-ctrl
    return dict(roots=len(rows),games_with_roots=len(src_games),positives=int(mask.sum()),positive_games=len(pos_games),
                branches=4*len(rows),branch_steps=steps,source_steps=sum(stagger(i)+ROUNDS*128 for i in range(first,stop)),
                audited_roots=audited,overflow_measured_suffixes=overflow,priority=named(pr),matched=named(ctrl),
                uniform=named(plain),clock=named(cheap),matched_tv=float(np.mean(tvs)),
                delta_flip=float(delta[0]),delta_pre_sd_flip=float(delta[1]),delta_vs_clock=float(pr[0]-cheap[0]),
                decomposition=decompose(pr,ctrl),flip_ci95=primary_ci,fixed_ci95=fixed_ci,pool_flip_deltas=pool_deltas,
                positives_by_barrier=supply.tolist(),capped_mean_supply=dose,support=support,
                primary_gate_without_robustness=bool(delta[0]>=.01 and primary_ci[0]>0 and min(pool_deltas)>0
                                                    and dose>=2 and delta[1]>0 and pr[0]>cheap[0]) if not first else None)
