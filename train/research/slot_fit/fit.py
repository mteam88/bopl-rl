"""Fit only the six single-request button rows. No output checkpoint."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import softmax
import scipy

from replay import A, HERE, N, PARENT, ROOT, TAPS, guard, pins, sha

RECEIPT = 'a1de412a9721b1e03f25726f226c899bf6fe1960c0edef1db9ffb0bf32d9e274'
BITS = np.array([2,4,8])
CODES = np.array([0,1,2,3,4,5,8,9])


def actor():
    sys.path.insert(0,str(ROOT/'eval'))
    import layout
    meta = json.loads(Path(str(PARENT)+'.json').read_bytes())
    w = np.fromfile(PARENT,dtype='<f4')
    off = 0
    for k,(h,d) in layout.policy_v4_tensors(512,1,4,1,**meta['v4_shape']):
        if k=='actor':
            assert (h,d)==(165,512)
            a = w[off:off+h*d].reshape(h,d).astype(float)
        off += layout.aligned(h*d)
    assert off==len(w) and np.isfinite(a).all()
    return a


def read(folder,receipt,seed,a):
    guard()
    tape = A/f'gradient_probe/{seed}.npz'
    ann = folder/f'{seed}.npz'
    assert sha(tape)==TAPS[seed] and sha(ann)==receipt['labels'][str(seed)]
    with np.load(tape,allow_pickle=False) as z, np.load(ann,allow_pickle=False) as r:
        assert str(r['tap'])==TAPS[seed] and str(z['checkpoint'])==sha(PARENT)
        mask = z['mask'].reshape(-1,277)
        assert np.isin(mask,(0,1)).all() and mask[:,:256].all() and mask[:,272].all()
        mask = mask[:,256:272].astype(bool)
        buttons = z['actions'].reshape(-1,3)[:,1].astype(int)
        assert mask[np.arange(2*N),buttons].all()
        ok = mask.sum(1)>1
        m = mask[ok]
        legal = m[:,BITS].astype(int)@BITS
        assert np.array_equal(m, (np.arange(16)[None,:] & (14 ^ legal[:,None]))==0)
        y = z['y'].reshape(-1,512)[ok].astype(float)
        raw = z['raw'].reshape(-1,166)[ok,:165].astype(float)
        err = np.abs(y@a.T-raw).max()
        assert err < .002
        return dict(y=y,raw=raw,m=m,ready=r['ready'].reshape(-1,3)[ok],
                    casts=r['casts'].reshape(-1,3)[ok],button=buttons[ok],
                    ticks=z['ticks'].ravel()[ok],no_own=int((~r['own'].reshape(-1,3)[ok].any(1)).sum()),
                    locked=int((~ok).sum()),reconstruction_max=float(err))


def targets(raw,m,ready):
    # Map each original button to a column of CODES. For a dud keep a pressed, unready bit.
    pressed = np.arange(16)&14
    covered = pressed[None,:] & (ready.astype(int)@BITS)[:,None]
    bit = np.where(covered,covered,pressed)
    dst = 2*np.searchsorted([0,2,4,8],bit & -bit)+(np.arange(16)&1)
    p = softmax(np.where(m,raw[:,144:160],-np.inf),axis=1)
    rows = np.arange(len(raw))[:,None]
    t = np.zeros((len(p),8))
    np.add.at(t,(rows,dst),p)
    u = t.copy()
    legal = m[:,CODES]
    for j in (0,1):
        col = slice(2+j,None,2)
        u[:,col] = legal[:,col]*t[:,col].sum(1,keepdims=True)/legal[:,col].sum(1,keepdims=True).clip(min=1)
    for q in (u,t):
        assert not q[~legal].any() and np.allclose(timing(q),timing(p),atol=1e-14,rtol=0)
    return p,dst,u,t


def timing(q):
    return np.column_stack((q[:,:2],q[:,2::2].sum(1),q[:,3::2].sum(1)))


def effects(q,ready):
    # q already projected onto idle/jump/singles.
    slots = q[:,2:].reshape(-1,3,2).sum(2)
    return np.column_stack((q[:,:2].sum(1),(slots*~ready).sum(1),slots*ready))


def loss(x,base,target,transform,tied):
    # x = y @ transform. For tied logits use one parameter pair three times.
    n = 2 if tied else 6
    mult = 6//n
    def fg(flat):
        w = flat.reshape(-1,n)
        v = transform@w
        logits = base.copy()
        logits[:,2:] += np.tile(x@w,(1,mult))
        logits -= logits.max(1,keepdims=True)
        z = np.exp(logits)
        s = z.sum(1,keepdims=True)
        logits[~np.isfinite(base)] = 0.
        ce = np.log(s).sum()-(logits*target).sum()
        diff = (z/s-target)[:,2:].reshape(-1,mult,n).sum(1)
        grad = x.T@diff + mult*transform.T@v
        return ce + .5*mult*(v*v).sum(), grad.ravel()
    return fg


def fit(d,a):
    y,raw,m = d['y'],d['raw'],d['m']
    _,_,u,t = targets(raw,m,d['ready'])
    # Whiten the step, not the model. Full-rank transform; L2 remains in original coordinates.
    eye = np.eye(y.shape[1])
    transform = solve_triangular(np.linalg.cholesky(y.T@y+eye).T,eye)
    x = y@transform
    prior = a[158:160].T
    base = np.column_stack((raw[:,144:146],np.tile(y@prior,(1,3))))
    base[~m[:,CODES]] = -np.inf
    fits,diagnostics = {},{}
    for name,q,tied in [('uniform',u,True),('priority',t,False)]:
        guard()
        func = loss(x,base,q,transform,tied)
        n = 2 if tied else 6
        opt = minimize(func,np.zeros(n*y.shape[1]),jac=True,method='L-BFGS-B',
                       options={'maxiter':150,'ftol':1e-11,'gtol':1e-7})
        assert opt.success or (opt.nit==150 and opt.status==1),opt.message
        delta = transform@opt.x.reshape(-1,n)
        w = (np.tile(prior,(1,3))+np.tile(delta,(1,6//n))).astype('<f4')
        assert np.isfinite(w).all()
        fits[name] = w.astype(float)
        diagnostics[name] = dict(nit=opt.nit,stop=opt.message,objective=float(opt.fun),
            gradient_inf=float(np.abs(opt.jac).max()),delta_norm=float(np.linalg.norm(w-np.tile(prior,(1,3)))),
            six_rows_sha256=sha256(w.T.copy().tobytes()).hexdigest())
    return fits,diagnostics


def tv(x,y):
    return .5*np.abs(x-y).sum(axis=1)


def joint(raw,p,dst,qs,basis):
    # Idle and jump-only keep their own conditional aim. All requests use 14/15 for student.
    result = {k:tv(p[:,:2],q[:,:2]) for k,q in qs.items()}
    for i in range(0,len(p),256):
        if not i%8192:
            guard()
        b = slice(i,i+256)
        aim = softmax(raw[b,:144].reshape(-1,16,9)@basis,axis=2)
        rows = np.arange(len(aim))
        t = np.zeros((len(aim),6,256))
        for code in range(2,16):
            t[rows,dst[b,code]-2] += p[b,code,None]*aim[:,code]
        assert np.allclose(t.sum((1,2)),p[b,2:].sum(1))
        for name,q in qs.items():
            pred = q[b,2:,None]*aim[:,[14,15]*3]
            result[name][b] += .5*np.abs(t-pred).sum((1,2))
    return result


def summarize(d,fits):
    sys.path.insert(0,str(ROOT))
    from train.research.actor_drift.probe import BASIS
    raw,m,ready,casts = (d[k] for k in ('raw','m','ready','casts'))
    p,dst,u,t = targets(raw,m,ready)
    legal = m[:,CODES]
    logits = raw[:,144+np.array([0,1,14,15,14,15,14,15])]
    logits[~legal] = -np.inf
    q = dict(s0=softmax(logits,axis=1),uniform_oracle=u,priority_oracle=t)
    logits[:,2:] -= np.log(legal[:,2::2].sum(1,keepdims=True).clip(min=1))
    q['divide'] = softmax(logits,axis=1)
    for name,w in fits.items():
        z = np.column_stack((raw[:,144:146],d['y']@w))
        q[name] = softmax(np.where(legal,z,-np.inf),axis=1)
    jt = joint(raw,p,dst,q,BASIS)
    single = casts.sum(1)==1
    recorded = dst[np.arange(len(t)),d['button']]//2
    projected = (np.arange(4)[None,:]==recorded[:,None])[:,1:] & ready
    match = (projected==casts).all(1)
    many = (ready&m[:,BITS]).sum(1)>=2
    groups = {}
    def avg(x,idx):
        return float(x[idx].mean()) if idx.any() else None
    measures = {}
    for k,v in q.items():
        timing_tv = tv(timing(t),timing(v))
        proxy_tv = tv(effects(t,ready),effects(v,ready))
        button_tv = tv(t,v)
        assert np.all(jt[k]+1e-12>=button_tv) and np.all(button_tv+1e-12>=np.maximum(proxy_tv,timing_tv))
        slot = v[:,2:].reshape(-1,3,2).sum(2)
        covered = slot*ready
        measures[k] = dict(timing_tv=timing_tv,proxy_tv=proxy_tv,button_tv=button_tv,joint_tv=jt[k],
                           request=slot.sum(1),ready_request=covered.sum(1),alternative=covered.sum(1)-covered.max(1),
                           activation_slot=(slot*casts).sum(1))
    for label,idx in dict(all=np.ones(len(t),bool),early=d['ticks']<600,multi=many,bow=~m.all(1)).items():
        act = idx&single
        groups[label] = dict(n=int(idx.sum()),one_activation=int(act.sum()),multiple_activations=int((idx&(casts.sum(1)>1)).sum()),
            sampled_priority_matches=int((match&act).sum()),
            arms={k:{col:avg(x,act if col=='activation_slot' else idx) for col,x in cols.items()} for k,cols in measures.items()})
    return groups


def main(folder):
    guard()
    assert not any(k.startswith('BOPL') for k in os.environ)
    receipt = folder/'receipt.json'
    assert sha(receipt)==RECEIPT
    r = json.loads(receipt.read_bytes())
    assert r['inputs']==pins() and all(sha(ROOT/k)==v for k,v in r['sources'].items())
    paths = [HERE/'fit.py',HERE/'test_fit.py',HERE.parent/'actor_drift/probe.py']
    src = {str(p.relative_to(ROOT)):sha(p) for p in paths}
    a = actor()
    train = read(folder,r,48801,a)
    fits,opt = fit(train,a)
    del train
    d = read(folder,r,48802,a)
    groups = summarize(d,fits)
    def passes(arms):
        return all(arms['priority'][k]<=arms['s0'][k]/2 for k in ('timing_tv','proxy_tv')) and arms['priority']['joint_tv']<arms['s0']['joint_tv']
    assert src=={str(p.relative_to(ROOT)):sha(p) for p in paths}
    print(json.dumps(dict(receipt=r,src=src,optimizer=opt,check={k:d[k] for k in ('locked','no_own','reconstruction_max')},
            groups=groups,screen=all(passes(groups[k]['arms']) for k in ('all','early')),
            numpy=np.__version__,scipy=scipy.__version__),indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main(Path(sys.argv[1]))
