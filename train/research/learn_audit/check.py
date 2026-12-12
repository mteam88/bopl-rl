"""Offline, first-pass GAE proxy; no training or GPU calls. See README.md."""
from pathlib import Path
import json
import numpy as np

DATA = Path(__file__).resolve().parents[3] / 'native/artifacts/rl/learn_audit'

def inspect(path, nrows, t=128, gamma=.995, lam=.9, alpha=.8):
    cache=np.load(path)
    v, r, d, ticks, bonus = [cache[k] for k in ('values','rewards','done','ticks','bonus')]
    assert (d[:,0]==d[:,1]).all() and (ticks[:,0]==ticks[:,1]).all()
    ends=np.where(d[:,0])[0]
    starts=np.r_[0,ends[:-1]+1]
    assert (ticks[starts]==0).all()
    n=len(ends)
    # One-step returns for transitions i -> i+1, in CPU post-action indexing;
    # row[-1] is bootstrap-only; PPO's adv[-1] is always zero.
    def reshape(x): return x.T.reshape(-1,t)
    R,V,D = map(reshape,(r,v,d))
    A=np.zeros_like(V)
    for j in range(t-2,-1,-1):
        A[:,j]=R[:,j]-V[:,j]+gamma*(1-D[:,j])*(V[:,j+1]+lam*A[:,j+1])
    # Randomly pool self-play sequences, both seats; estimate exactly the
    # first-priority distribution within each synthetic learner batch.
    rng=np.random.default_rng(2112)
    idx=rng.permutation(len(A)).reshape(-1,nrows)
    pr=np.abs(A).sum(1)[idx]**alpha+1e-6
    prob=pr/pr.sum(1,keepdims=True)
    ratio=nrows*prob
    any_end=D[:,:-1].any(1)[idx]
    any_pay=reshape(bonus)[:,:-1].any(1)[idx]
    rows=(1-(1-prob)**nrows)
    def exposure(mask):
        return {'count':int(mask.sum()), 'frac':float(mask.mean()),'sampling_frac':float((prob*mask).sum(1).mean()),
                'expected_hits_per_row':float(ratio[mask].mean()) if mask.any() else None,
                'included':float(rows[mask].mean()) if mask.any() else None}
    # Per-episode Monte Carlo labels at spawn using all payouts (including
    # any occurring before termination); no GAE or rollout truncation.
    v0=v[starts]; default=[]; gm=[]
    for i,j in zip(starts,ends,strict=True):
        default.append(np.sum(r[i:j+1]*np.power(gamma,np.arange(j+1-i))[:,None], axis=0))
        gm.append(np.sum(r[i:j+1]*np.power(.9995,np.arange(j+1-i))[:,None], axis=0))
    default,gm=map(np.asarray,(default,gm))
    widths=ends-starts+1
    def concentration(x):
        m=np.abs(x).sum(1)
        return {'median':float(np.median(np.abs(x).mean(1))), 'mean_abs':float(np.abs(x).mean()),
                'under_1pct':float((np.abs(x).mean(1)<.01).mean()),
                'shortest_quarter_mass':float(m[np.argsort(widths)[:int(n/4)]].sum()/m.sum()),
                'longest_half_mass':float(m[np.argsort(widths)[n//2:]].sum()/m.sum()),
                'sum_mean':float(x.sum(1).mean())}
    return {'file':path.name, 'checkpoint':str(cache['checkpoint']), 'sequences':len(A),'decisions':v.size,'matches':n,'median_seconds':float(np.median(widths)/15),
        'sd_matches':int((ticks[ends,0]>=6960).sum()),'spawn_value_mean':float(v0.mean()),'spawn_value_sd':float(v0.std()),
        'spawn_mc_default':concentration(default), 'spawn_mc_gamma_9995':concentration(gm),
        'replay':{'batch_learner_sequences':nrows,'batches':len(idx),'raw_adv_std':float(A.std()),'unique_1pass':float(rows.mean()),
                  'unique_uniform_1pass':1-(1-1/nrows)**nrows,'unique_minibatch':float((1-(1-prob)**(nrows//(2 if nrows==384 else 4))).sum(1).mean()/(nrows//(2 if nrows==384 else 4))),
                  'terminal':exposure(any_end),'nonterminal':exposure(~any_end),'paid_early':exposure(any_pay),
                  'mean_IS_beta_half':float(np.sqrt(ratio).mean()),'lost_terminal_at_boundary':int(D[:,-1].sum()),
                  'sampled_adv_sd_proxy':float(np.sqrt((ratio * (A**2).mean(1)[idx]).mean()))}}

if __name__ == '__main__':
    report = [inspect(DATA / f'{kind}{seed}.npz', rows)
              for kind, rows in [('mature', 384), ('fresh', 192)]
              for seed in [48801, 48802]]
    print(json.dumps(report, indent=2, allow_nan=False))
