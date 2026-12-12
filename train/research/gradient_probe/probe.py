"""Where do decoder gradients point on frozen, sampled D0 histories? CPU only."""
from collections import defaultdict
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'eval')]
import layout
from train.research.actor_drift.probe import BASIS
from train.research.replay_mass import audit as rm

A = rm.rg.ART
PARENT = A/'v5_h512_142b/v5-142b-ema.bin'
TAPS = {48801:'1ec87dd688fa6d6efd251415b7c7edd43332d700bcedbd10d01a715ab3541f4f',
        48802:'e9722d86c4b88ad5c8f0a3c30ffb3f4c0d20dfb88f0632ebba3abd8413c05ae0'}
WEIGHTS = '1cb681fbee14e52e0d5b891044c7edc7af573e924f675ef96c714dd63876017a'
SHUFFLES = 3
TERMS = ('policy','entropy','critic','belief')
NS = [(4.0848,-6.8946,2.9270),(3.9505,-6.3029,2.6377),(3.7418,-5.5913,2.3037),
      (2.8769,-3.1427,1.2046),(2.8366,-3.0525,1.2012)]


def weights(path):
    pins = json.loads(rm.read_pinned(HERE.parent/'belief_probe/report.json', WEIGHTS))['files']
    def read(p):
        return rm.read_pinned(p, pins[str(p.relative_to(ROOT))])
    m = json.loads(read(Path(str(path)+'.json')))
    x = np.frombuffer(read(path), dtype='<f4')
    assert m['weights_sha256'] == sha256(x).hexdigest() and np.isfinite(x).all()
    assert (m['hidden'],m['aim_ar'],m['aim_fourier'],m['v4_shape']['critic_detach']) == (512,1,4,0)
    out, offset = {}, 0
    for name,(h,w) in layout.policy_v4_tensors(m['hidden'],m['num_layers'],m['aim_fourier'],m['aim_ar'],**m['v4_shape']):
        out[name] = torch.tensor(x[offset:offset+h*w].reshape(h,w))
        offset += layout.aligned(h*w)
    assert offset == x.size
    return out


def ln(x):
    return F.layer_norm(x, (x.shape[-1],), eps=1e-5)


def actor(raw, mask, acts):
    assert raw.shape == (len(acts),165) and mask.shape == (len(acts),277)
    combo = acts[:,1]
    assert (combo >= 0).all() and (combo < 16).all()
    aim = raw[:,:144].reshape(-1,16,9)[torch.arange(len(raw)),combo] @ raw.new_tensor(BASIS)
    logp, reg = 0, 0
    for x,legal,a,scale in zip((aim,raw[:,144:160],raw[:,160:]), mask.split([256,16,5],1),
                               acts.T,(.015,1.2,.2)):
        assert legal.gather(1,a[:,None]).all()
        lp = x.masked_fill(~legal,-1e4).log_softmax(1)
        logp = logp + lp.gather(1,a[:,None])[:,0]
        reg = reg + .0005*scale*(lp.exp()*lp).sum(1)
    return logp, reg


def target(ret):
    edges = torch.linspace(-2.5,2.5,22,dtype=ret.dtype)
    cdf = .5*(1+torch.erf((edges-ret[:,None].clamp(-2.5,2.5))/(2**.5*.75*5/21)))
    q = cdf.diff().clamp_min(1e-7)
    return q/q.sum(1,keepdim=True)


def aux(w,y,priv,ret):
    pred = F.relu(y @ w['belief_b1'].T) @ w['belief_b2'].T
    belief = .25*(pred-priv).square().mean(1)
    z = ln(torch.cat((y,priv),1)) @ w['critic_in'].T
    z2 = z + F.relu(ln(z) @ w['critic_b1'].T) @ w['critic_b2'].T
    lp = (ln(z2) @ w['critic_out'].T).log_softmax(1)
    v = lp.exp() @ ((torch.arange(21,dtype=y.dtype)+.5)*(5/21)-2.5)
    return belief,-.5*(target(ret)*lp).sum(1),v


def muon(g):
    # Direction-only proxy: zero incoming momentum, no decay, square FFN out.
    x = g / g.norm().clamp_min(1e-7)
    for a,b,c in NS:
        gram = x@x.T
        x = a*x + (b*gram + c*(gram@gram))@x
    return x


def cos(x,y):
    return float(F.cosine_similarity(x.reshape(-1).double(),y.reshape(-1).double(),0,eps=1e-30))


def decomposition(g):
    full = sum(g.values())
    return dict(g, full=full, **{'omit_'+k: full-v for k,v in g.items()})


def comparison(x,y):
    return [cos(x,y),float(y.norm()/x.norm()),float((x-y).norm()/x.norm())]


def muon_controls(base,old,new):
    # Keep the auxiliaries fixed. Separate rotation from the relative gain
    # between the policy and other objectives, in Frobenius norm of dW.
    assert min(old.norm(),new.norm()) > 0
    gain = new.norm()/old.norm()
    initial = muon(base+old)
    gain_only = muon(base+old*gain)
    actual = muon(base+new)
    return dict(total=comparison(initial,actual),
                direction_only=comparison(initial,muon(base+new/gain)),
                gain_only=comparison(initial,gain_only),
                residual_after_gain=comparison(gain_only,actual))


def draw(a,group,draws):
    x = a[group]
    p = rm.distribution(x)
    idx = draws.choice(rm.N,rm.M,replace=True,p=p)
    draws.choice(rm.N,rm.M,replace=True)  # consume uniform control as in replay_mass
    z = {'native':rm.normalized(x[idx],False),'masked':rm.normalized(x[idx],True),
         'pool':rm.normalized(x,True)[idx]}
    coefs = {(b,k):torch.tensor(rm.coefficients(v,p,idx,b,k!='native').reshape(-1,1),dtype=torch.float32)
             for b in (.2,1.) for k,v in z.items()}
    return group[idx],coefs


def batch(w,d,a,rows,coefs):
    def get(k):
        return d[k][rows].flatten(0,1)
    h = get('h')
    y = get('y').requires_grad_()
    f = F.relu(ln(h) @ w['ffn_in'].T)
    raw = y @ w['actor'].T
    logp,entropy = actor(raw,get('mask').bool(),get('actions').long())
    ret = get('raw')[:,-1]+torch.tensor(a[rows].reshape(-1),dtype=torch.float32)
    belief,critic,v = aux(w,y,get('priv'),ret)
    err = [float((x.detach()-ref).abs().max()) for x,ref in
           [(h+f@w['ffn_out'].T,y.detach()),(raw,get('raw')[:,:165]),(v,get('raw')[:,-1])]]
    assert max(err)<1e-3,err
    score, = torch.autograd.grad(-logp.sum(),raw,retain_graph=True)
    other = {k:torch.autograd.grad(x.mean(),y)[0] for k,x in zip(TERMS[1:],(entropy,critic,belief))}
    gy = {k:(score*c)@w['actor'] for k,c in coefs.items()}
    ff = {k:g.T@f for k,g in gy.items()}
    shared = {k:g.T@f for k,g in other.items()}
    head = {k:(score*c).T@y.detach() for k,c in coefs.items()}
    return err,gy,ff,other,shared,head


def stream(seed,w):
    from io import BytesIO
    rec, = [r for r in json.loads(rm.read_pinned(HERE.parent/'reward_geometry/result.json',rm.PIN))['streams']
            if r['cache']['path']==f'learn_audit/mature{seed}.npz']
    a,_ = rm.load(rec)
    with np.load(BytesIO(rm.read_pinned(A/f'gradient_probe/{seed}.npz',TAPS[seed])),allow_pickle=False) as data:
        assert int(data['seed'])==seed and str(data['checkpoint'])==rec['weights_sha256']
        with np.load(A/rec['cache']['path'],allow_pickle=False) as orig:
            for k in orig.files:
                np.testing.assert_array_equal(data[k],orig[k])
        d = {k:torch.from_numpy(data[k].swapaxes(0,1).reshape(768,128,-1))
             for k in ('h','y','priv','actions','mask','raw')}
    assert torch.equal(d['actions'],d['actions'].trunc()) and ((d['mask']==0)|(d['mask']==1)).all()
    result = {}
    errors,unique = [],[]
    panels = defaultdict(list)
    splits,draws = np.random.default_rng(rm.SEED),np.random.default_rng(rm.SEED+1)
    for group in chain.from_iterable(rm.pools(splits,False) for _ in range(SHUFFLES)):
        rm.guard()
        assert not (HERE/'PAUSE').exists()
        rows,c = draw(a,group,draws)
        unique.append(len(set(rows)))
        err,gy,ff,other,shared,head = batch(w,d,a,rows,c)
        errors.append(err)
        for b in (.2,1.):
            vals = panels[b]
            g = dict(policy=ff[b,'native'],**shared)
            unit = dict(policy=gy[b,'native'],**other)
            norms = {k:float(v.norm()) for k,v in decomposition(unit).items()}
            sensitivity = {}
            head_norm = {k:float(head[b,'native'][part].norm()) for k,part in
                         dict(aim=slice(144),buttons=slice(144,160),hold=slice(160,None)).items()}
            for i,j in [('native','masked'),('masked','pool')]:
                for key,space in [('ffn',ff),('actor',head),('aim',head),('buttons',head),('hold',head)]:
                    part = dict(aim=slice(144),buttons=slice(144,160),hold=slice(160,None)).get(key,slice(None))
                    x,y = space[b,i][part],space[b,j][part]
                    if min(float(x.norm()),float(y.norm()))>1e-15:
                        sensitivity[f'{key}_{i}_to_{j}'] = comparison(x,y)
                base = sum(shared.values())
                for name,contrast in muon_controls(base,ff[b,i],ff[b,j]).items():
                    sensitivity[f'muon_{name}_{i}_to_{j}'] = contrast
            vals.append((g,norms,sensitivity,head_norm))
    result.update(unique_rows=unique,max_abs_err_y_actor_value=np.max(errors,0).tolist())
    vectors = {}
    for b,vals in panels.items():
        gradients = [decomposition(x[0]) for x in vals]
        raw = {k:torch.stack([g[k] for g in gradients]) for k in gradients[0]}
        ns = {k:torch.stack([muon(g) for g in matrices]) for k,matrices in raw.items()}
        vectors[b] = {'ffn':{k:v.mean(0) for k,v in raw.items()}, 'muon':{k:v.mean(0) for k,v in ns.items()}}
        keys = set().union(*(x[2] for x in vals))
        keys.update(['hold_native_to_masked','hold_masked_to_pool'])
        counts = {k:sum(k in x[2] for x in vals) for k in sorted(keys)}
        result[str(b)] = dict(mean_y_norm={k:np.mean([x[1][k] for x in vals]) for k in vals[0][1]},
                mean_ffn_norm={k:float(v.flatten(1).norm(dim=1).mean()) for k,v in raw.items()},
                muon_full_cos={k:np.mean([cos(x,y) for x,y in zip(ns['full'],v)]) for k,v in ns.items()},
                mean_actor_policy_norm={k:np.mean([x[3][k] for x in vals]) for k in vals[0][3]},
                usable_batches=counts,
                sensitivity={k:np.mean([x[2][k] for x in vals if k in x[2]],0).tolist() if n else None
                             for k,n in counts.items()})
    return result,vectors


def main():
    rm.guard()
    assert not (HERE/'PAUSE').exists() and (rm.rg.GAMMA,rm.rg.LAM)==(.995,.9)
    assert torch.get_num_threads()==1
    w = weights(PARENT)
    deltas = [weights(A/f'zero_ab/base0_{s}/checkpoints/policy-016384000.bin')['ffn_out']-w['ffn_out']
              for s in (12201,12202)]
    inputs = [HERE/f for f in ('probe.py','collect.py','tap.c','collect.sh')] + [Path(m.__file__) for m in (rm,rm.rg,layout)] + [
        HERE.parent/'actor_drift/probe.py',A/'puffer-overlay/muon.cu',A/'gradient_probe/tap.so',A/'libbopl_sim.so']
    report = dict(inputs={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in inputs},
                  protocol=dict(shuffles=SHUFFLES,pool=rm.N,draws=rm.M,steps=rm.T,split_seed=rm.SEED,
                                draw_seed=rm.SEED+1,alpha=rm.ALPHA,gamma=rm.rg.GAMMA,lam=rm.rg.LAM,
                                comparisons=['cos','new_norm_over_old','update_distance_over_old']),
                  torch=torch.__version__,numpy=np.__version__,weights_report=WEIGHTS,taps=TAPS,
                  endpoint_cos=cos(*deltas),streams={},direction={})
    out = []
    for seed in TAPS:
        rm.guard()
        report['streams'][seed],vec = stream(seed,w)
        out.append(vec)
    for b in out[0]:
        for space in out[0][b]:
            table = report['direction'][f'{b}_{space}'] = {}
            for k in out[0][b][space]:
                x,y = [-r[b][space][k] for r in out]
                table[k] = dict(cross=cos(x,y),to_endpoints=[[cos(t,delta) for delta in deltas] for t in (x,y)])
    rm.guard()
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
