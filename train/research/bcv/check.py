"""BCV01: frozen CPU screen. No runs or side effects on import; see PROTOCOL.md."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENV = dict(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
           OMP_NUM_THREADS='1', RAYON_NUM_THREADS='1', PYTHONNOUSERSITE='1')
if (not __debug__ or not sys.dont_write_bytecode or os.sched_getaffinity(0) != {8} or os.nice(0) < 19
        or any(os.getenv(k) != v for k,v in ENV.items()) or any(k.startswith('BOPL') for k in os.environ)):
    raise RuntimeError('require CPU8 nice19, -B, no -O, no BOPL overrides, CPU-only env per PROTOCOL')

import numpy as np
import torch
old_path = sys.path[:]
try:
    sys.path.insert(0, str(ROOT))
    from train.research.gradient_probe import probe as gp
finally:
    os.environ.pop('BOPL4_ABLATE',None)  # actor_drift import sets this
    sys.path[:] = old_path

rm = gp.rm
ART = gp.A
T = rm.T
ARMS = ('raw','state','button')
SEEDS = (48801,48802)
DRAWS = 64
BOOT = 10000


def guard():
    for folder in (ROOT, HERE, HERE.parent, ART, *ART.glob('*/')):
        if (folder/'PAUSE').exists():
            raise RuntimeError(f'PAUSE: {folder}')
    with open('/proc/meminfo') as f:
        available, = [int(line.split()[1]) for line in f if line.startswith('MemAvailable:')]
    if available < 16*1024**2 or torch.get_num_threads() != 1:
        raise RuntimeError('require 16 GiB available and one CPU thread')


def manifest():
    # Metadata-only pin mode: hash source, not any data files.
    paths = [HERE/k for k in ('check.py','test_check.py','PROTOCOL.md')]
    paths += [Path(m.__file__) for m in (gp, gp.layout, rm, rm.rg)]
    paths.append(HERE.parent/'actor_drift/probe.py')
    pin = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return hashlib.sha256(json.dumps(pin,sort_keys=True).encode()).hexdigest(),pin


def read(seed):
    assert seed in SEEDS
    report = json.loads(rm.read_pinned(HERE.parent/'reward_geometry/result.json',rm.PIN))
    rec, = [r for r in report['streams'] if r['cache']['path'] == f'learn_audit/mature{seed}.npz']
    a,_ = rm.load(rec)
    assert a.shape == (768,T) and np.all(a[:,-1] == 0)
    raw = rm.read_pinned(ART/f'gradient_probe/{seed}.npz',gp.TAPS[seed])
    with np.load(io.BytesIO(raw),allow_pickle=False) as z, np.load(io.BytesIO(rm.read_pinned(
            ART/rec['cache']['path'],rec['cache']['sha256'])),allow_pickle=False) as original:
        for k in original.files:
            np.testing.assert_array_equal(z[k],original[k])
        assert str(z['checkpoint']) == rec['weights_sha256'] and int(z['seed'])==seed
        d = {k:z[k] for k in ('h','y','mask','actions','raw','done','ticks')}
        np.testing.assert_array_equal(d['raw'][:,:,-1],z['values'])
    for k,w in dict(h=512,y=512,mask=277,actions=3,raw=166).items():
        assert d[k].shape == (49152,2,w) and np.isfinite(d[k]).all()
    assert np.isin(d['done'],(0,1)).all() and (d['done'][:,0]==d['done'][:,1]).all()
    assert (d['ticks'][0]==0).all()
    np.testing.assert_array_equal(d['ticks'][1:],np.where(d['done'][:-1],0,d['ticks'][:-1]+4))
    d['adv'] = a.reshape(2,-1).T.copy()
    return d,dict(seed=seed,tap=gp.TAPS[seed],cache=rec['cache']['sha256'],parent=rec['weights_sha256'])


def features(y):
    y = np.asarray(y,dtype=np.float64)
    scale = np.linalg.norm(y,axis=1,keepdims=True)
    assert (scale>0).all()
    return np.column_stack((y/scale,np.ones(len(y))))


def ridge(x,a,b):
    """Columns [state, chord 0..15]; intercept also penalized, empty columns zero."""
    assert x.ndim==2 and a.shape==b.shape==(len(x),) and np.isin(b,range(16)).all()
    def solve(z,r):
        return np.linalg.solve(z.T@z+np.eye(x.shape[1]),z.T@r)
    return np.column_stack([solve(x,a)] + [solve(x[b==j],a[b==j]) for j in range(16)])


def valid(n):
    return np.arange(n)%T != T-1


def legal(mask,acts):
    assert mask.shape==(*acts.shape[:-1],277) and acts.shape[-1]==3
    assert np.isin(mask,[0,1]).all() and np.array_equal(acts,acts.astype(int))
    for j,(offset,size) in enumerate(((0,256),(256,16),(272,5))):
        a = acts[...,j:j+1].astype(int)
        assert ((a>=0)&(a<size)).all()
        assert np.take_along_axis(mask,offset+a,axis=-1).all()


def fit(d):
    legal(d['mask'],d['actions'])  # including the unused bootstrap positions
    keep = valid(len(d['adv']))
    b = d['actions'][keep,:,1].ravel()
    x = features(d['y'][keep].reshape(len(b),-1))
    w = ridge(x,d['adv'][keep].ravel(),b)
    # Fixed scale for the independent replay correction, from fit data only.
    a = d['adv'].T.reshape(-1,T)
    p = rm.distribution(a)
    mu = p@a.mean(1)
    sd = np.sqrt(p@((a-mu)**2).mean(1))
    assert np.isfinite(w).all() and sd>0
    return w,sd,np.bincount(b.astype(int),minlength=16).tolist()


def score(raw,mask,acts):
    """Analytic joint score wrt the 165 raw decoder logits, conditional Fourier aim."""
    n = len(raw)
    assert raw.shape==(n,165) and mask.shape==(n,277) and acts.shape==(n,3)
    legal(mask,acts)
    ar = np.arange(n)
    aim,b,hold = acts.astype(int).T
    def head(logits,legal,chosen):
        z = np.where(legal,logits,-np.inf)
        exp = np.exp(z-z.max(1,keepdims=True))
        p = exp/exp.sum(1,keepdims=True)
        s = -p
        s[ar,chosen] += 1
        return s,p
    g = np.zeros((n,165),dtype=np.float64)
    g[:,144:160],p = head(raw[:,144:160],mask[:,256:272],b)
    g[:,160:],_ = head(raw[:,160:],mask[:,272:],hold)
    block = raw[:,:144].reshape(n,16,9)[ar,b]
    da,_ = head(block@gp.BASIS,mask[:,:256],aim)
    g[:,:144].reshape(n,16,9)[ar,b] = da@gp.BASIS.T
    return g,p


def corrections(s,p,q,b):
    state = -q[:,:1]*s
    qb = q[:,1:]
    chord = -qb[np.arange(len(b)),b,None]*s
    chord[:,144:160] += p*(qb-(p*qb).sum(1,keepdims=True))
    return state,chord


def row_terms(d,w):
    """Native numerator, score, state CV, button CV; order time x seat x logit."""
    n = len(d['adv'])
    terms = np.empty((4,n,2,165),np.float64)
    for i in range(0,n,1024):
        guard()
        part = slice(i,min(i+1024,n))
        def flat(k):
            return d[k][part].reshape(-1,d[k].shape[-1]).astype(float)
        acts = flat('actions')
        s,p = score(flat('raw')[:,:165],flat('mask'),acts)
        cv = corrections(s,p,features(flat('y'))@w,acts[:,1].astype(int))
        terms[:,part] = np.stack([s*d['adv'][part].reshape(-1,1),s,*cv]).reshape(4,-1,2,165)
    terms[2:,~valid(n)] = 0
    assert np.isfinite(terms).all()
    return terms


def games(done):
    assert np.isin(done,[0,1]).all() and np.array_equal(done[:,0],done[:,1])
    ends = np.flatnonzero(done[:,0])+1
    return [slice(i,j) for i,j in zip(np.r_[0,ends[:-1]],ends)]


def matrices(terms,y,f,actor):
    """No minibatch normalization: sum both seats and all valid steps per game."""
    g = np.stack((terms[0],terms[0]+terms[2],terms[0]+terms[3])).reshape(3,-1,165)
    gt = g.transpose(0,2,1)
    return gt@y,actor.T@(gt@f)


def game_grams(d,terms,weights):
    blocks = games(d['done'])
    assert len(blocks)>=2
    actor = weights['actor'].numpy().astype(float)
    width = weights['ffn_out'].shape[1]
    vecs = [np.empty((3,len(blocks),size)) for size in (actor.size,width*actor.shape[1])]
    err = np.zeros(2)
    for j,part in enumerate(blocks):
        guard()
        y = torch.from_numpy(d['y'][part].reshape(-1,512))
        h = torch.from_numpy(d['h'][part].reshape(-1,512))
        f = torch.relu(gp.ln(h)@weights['ffn_in'].T)
        rec = torch.from_numpy(d['raw'][part].reshape(-1,166)[:,:165])
        err = np.maximum(err,[float((h+f@weights['ffn_out'].T-y).abs().max()),
                              float((y@weights['actor'].T-rec).abs().max())])
        assert err.max()<1e-3,err
        # A already vanishes at bootstrap; both correction columns masked too.
        for dst,values in zip(vecs,matrices(terms[:,part],y.numpy(),f.numpy(),actor)):
            dst[:,j] = values.reshape(3,-1)
    grams = [x@x.transpose(0,2,1) for x in vecs]
    return grams,dict(games=len(blocks),trailing_joint=int(len(d['done'])-blocks[-1].stop),
                      valid_seat_positions=int(valid(blocks[-1].stop).sum()*2),
                      max_abs_error_y_actor=err.tolist())


def traces(grams,counts):
    """Game covariance trace from multiplicities, including repeated bootstrap units."""
    n = grams.shape[-1]
    assert (counts.sum(1)==n).all() and n>1
    diag = np.diagonal(grams,axis1=1,axis2=2)
    return np.stack([(counts@d-((counts@g)*counts).sum(1)/n)/(n-1)
                     for g,d in zip(grams,diag)],axis=1)


def summarize(grams,counts):
    t = traces(grams,np.ones((1,grams.shape[1])))[0]
    bt = traces(grams,counts)
    if not (np.isfinite(t).all() and np.isfinite(bt).all() and (t[:2]>0).all()
            and (bt[:,:2]>0).all() and t[2]>=0 and (bt[:,2]>=0).all()):
        raise ValueError('inconclusive: degenerate trace')
    return dict(trace=dict(zip(ARMS,t.tolist())), **{f'vs_{name}':dict(
        ratio=float(t[2]/t[k]),ci95=np.quantile(bt[:,2]/bt[:,k],[.025,.975]).tolist())
        for k,name in enumerate(ARMS[:2])})


def coefficients(a,idx,sd,beta=.2):
    """Exactly aggregate each sampled row's multiplicities; common draws for all arms."""
    n,t = a.shape
    draws,m = idx.shape
    counts = np.stack([np.bincount(ids,minlength=n) for ids in idx])
    prob = rm.distribution(a)
    mean = a[idx].mean((1,2))[:,None]
    std = a[idx].std((1,2),ddof=1)[:,None]+1e-8
    scale = (n*prob)**-beta*counts/(m*t*std)
    cv = counts/(n*prob*m*t*sd)
    return scale,-mean*scale,cv


def replay_pool(a,idx,sd,terms,y):
    # terms [4, rows, T, logits]; y [rows,T,H]. Store one pool of row gradients.
    c,offset,cv = coefficients(a,idx,sd)
    def project(g,m):
        rows = g.transpose(0,2,1)@y
        return m@rows.reshape(len(rows),-1)
    base = project(terms[0],c)+project(terms[1],offset)
    return np.stack((base,base+project(terms[2],cv),base+project(terms[3],cv)))


def replay(d,terms,sd):
    rng = np.random.default_rng(rm.SEED+1)
    a = d['adv'].T.reshape(-1,T)
    y = d['y'].swapaxes(0,1).reshape(len(a),T,-1)
    terms = terms.swapaxes(1,2).reshape(4,len(a),T,-1)
    vals = []
    for rows in rm.pools(np.random.default_rng(rm.SEED),False):
        guard()
        z = a[rows]
        prob = rm.distribution(z)
        idx = rng.choice(len(z),(DRAWS,rm.M),replace=True,p=prob)
        gradients = replay_pool(z,idx,sd,terms[:,rows],y[rows])
        tr = gradients.var(1,ddof=1).sum(1)
        assert np.isfinite(tr).all() and (tr>0).all()
        vals.append(dict(trace=tr.tolist(),max_inverse=float((1/(len(z)*prob)).max()),
                         min_expected_count=float(idx.size*prob.min()),unseen_rows=len(z)-len(np.unique(idx))))
    avg = np.mean([v['trace'] for v in vals],axis=0)
    return dict(draws_per_pool=DRAWS,pools=vals,mean_trace=dict(zip(ARMS,avg.tolist())),
                vs_raw=float(avg[2]/avg[0]),vs_state=float(avg[2]/avg[1]))


def gates(actor,ffn,replayed):
    return dict(actor_raw=actor['vs_raw']['ratio']<=.85,actor_state=actor['vs_state']['ratio']<1,
                upper_raw=actor['vs_raw']['ci95'][1]<1,upper_state=actor['vs_state']['ci95'][1]<1,
                ffn=ffn['vs_raw']['ratio']<=1,replay=replayed['vs_raw']<1)


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pin',action='store_true')
    mode.add_argument('--run',metavar='REVIEWED_SHA256')
    args = ap.parse_args()
    digest,paths = manifest()
    if args.pin:
        print(digest)
        return
    if digest != args.run:
        raise RuntimeError('source pin mismatch')
    resource.setrlimit(resource.RLIMIT_CPU,(1190,1200))
    start = time.monotonic()
    guard()
    data,fit_pin = read(SEEDS[0])
    w,sd,count = fit(data)
    del data
    guard()
    data,val_pin = read(SEEDS[1])
    assert fit_pin['parent']==val_pin['parent']==hashlib.sha256(gp.PARENT.read_bytes()).hexdigest()
    weights = gp.weights(gp.PARENT)
    terms = row_terms(data,w)
    (actor,ffn),meta = game_grams(data,terms,weights)
    n = meta['games']
    draws = np.random.default_rng(624111).multinomial(n,np.full(n,1/n),size=BOOT)
    actor,ffn = (summarize(g,draws) for g in (actor,ffn))
    replayed = replay(data,terms,sd)
    gate = gates(actor,ffn,replayed)
    guard()
    assert (digest,paths)==manifest()
    out = dict(study='BCV01',pin=digest,sources=paths,fit=fit_pin,validation=val_pin,
               fit_chord_counts=count,fit_sd=float(sd),meta=meta,actor=actor,ffn=ffn,
               replay=replayed,gates=gate,advance=all(gate.values()),
               python=sys.version,numpy=np.__version__,torch=torch.__version__,
               elapsed=time.monotonic()-start,usage=list(resource.getrusage(resource.RUSAGE_SELF))[:3])
    print(json.dumps(out,indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
