"""M00: validate the entire paired collection before computing gradient diagnostics."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import selector as s

HERE = Path(__file__).resolve().parent
PIN = 'e3ab1aaac2b956e256ca32f4895e2c63d0fbe829701a63c31e3494f2e71c7a1b'


def validate(path):
    if not __debug__:
        raise RuntimeError('requires assertions')
    done = json.loads((path/'done.json').read_bytes())
    sys.path.insert(0, str(HERE.parent/'rank_transfer'))
    import xpanel as x
    data = json.loads((path/'inputs.json').read_bytes())
    assert x.pin(data) == done['pin'] == PIN and x.digest(path/'inputs.json') == done['manifest']
    assert done['games'] == x.digest(path/'games.json') and 0 < done['cpu'] < data['cap']
    lib = path/'x01.so'
    assert x.pin(x.lock(lib)) == data['x01']
    os.environ['BOPL_RESEARCH_LIBRARY'] = str(lib.resolve())
    import collect as c
    assert data == c.lock(lib)
    games = json.loads((path/'games.json').read_bytes())
    assert len(games) == 496
    series = []
    for i, g in enumerate(games):
        f = data['fixtures'][i//2]
        assert g['seed'] == f['seed'] and g['side'] == f['side'] and g['twin'] == i%2
        assert 0 < g['ticks'] <= 10800 and g['flags'] & 1 and not g['flags'] & 8
        assert g['decisions'] == (g['ticks']+3)//4 and g['overflow'] >= 0
        a,b = [int(bool(p & 2)) for p in g['players']]
        assert g['reward'] == (0 if g['flags'] & 2 else (a-b)*(1-2*f['side']))
        file = path/f'{i:03d}.npy'
        assert g['sha'] == x.digest(file)
        t = np.load(file, allow_pickle=False)
        assert t.dtype == c.DT and t.shape == (g['eligible'],)
        n = t['n']
        assert np.all(np.diff(n)>0) and np.all((n>=0)&(n<g['decisions']))
        assert np.array_equal(c.tape(f, i%2)[n], t['draws'])
        m = t['menu']
        assert ((m>=0)&(m<[256,16,5])).all() and (t['mask']<=1).all()
        assert t['mask'][np.arange(len(m))[:,None,None], m+[0,256,272]].all()
        assert np.diff(np.sort(m @ [80,5,1], axis=1), axis=1).all()
        assert np.isfinite(t['logp']).all() and (t['gate'][:,1] <= c.x.THRESHOLD).all()
        p,q,joint = s.distribution(np.zeros(s.D), t['gate'], t['rank'])
        np.testing.assert_allclose(joint, t['joint'], rtol=0, atol=1e-14)
        idx = np.where(t['draws'][:,0] < p, 1+(t['draws'][:,1,None]>=q.cumsum(1)[:,:2]).sum(1), 0)
        assert np.array_equal(idx, t['idx'])
        if i%2:
            u = series[-1]
            count = min(len(t), len(u))
            change = np.flatnonzero(t['idx'][:count] != u['idx'][:count])
            if not len(change):
                assert len(t) == len(u) and g['history'] == games[i-1]['history']
                assert g['reward'] == games[i-1]['reward']
            else:
                count = change[0]+1
            for field in ('n','mask','menu','logp','gate','rank','joint'):
                assert np.array_equal(t[field][:count], u[field][:count]), (i,field)
        series.append(t)
    return done, games, series


def estimate(series, rewards):
    measures = []
    for t, r in zip(series, rewards, strict=True):
        z, _, _ = s.scores(np.zeros(s.D), t['gate'], t['rank'], t['idx'])
        total = z.sum(0)
        measures.append([total, r*total, (r-t['gate'][:,1]) @ z])
    sz, plain, proxy = np.asarray(measures).reshape(-1,2,3,s.D).transpose(2,0,1,3)
    pair = np.diff(rewards.reshape(-1,2), axis=1) * (sz[:,1]-sz[:,0])/2
    estimates = dict(plain=plain.mean(1), proxy=proxy.mean(1), twin=pair)
    return {k:v.reshape(-1,2,s.D).mean(1) for k,v in estimates.items()}


def noise(g):
    energy = (g*g).sum(1)
    variance = g.var(axis=0, ddof=1).sum()
    bias = variance/len(g)
    return dict(trace=variance, top_13_share=np.sort(energy)[-13:].sum()/energy.sum() if energy.sum() else None,
                noise_mean=bias, signal_sq=g.mean(0) @ g.mean(0)-bias)


def analyze(games, series):
    r = np.asarray([g['reward'] for g in games])
    counts = np.array(list(map(len, series)))
    gs = estimate(series, r)
    train = np.concatenate(series[:248])
    # Each map gradient is the mean over four games. Fisher is a sum over roots.
    w, kl = s.update(np.zeros(s.D), 4*gs['proxy'][:62].sum(0), train['gate'], train['rank'], train['idx'])
    sample = np.random.default_rng(81671999).integers(62, size=(10000,62))
    projections = {}
    for label, sl in [('all',slice(None)), ('gate',slice(s.K)), ('rank',slice(s.K,None))]:
        y = gs['proxy'][:,sl] @ w[sl]
        projections[label] = dict(train=y[:62].mean(), held=y[62:].mean(),
                                  ci95=np.quantile(y[62:][sample].mean(1), [.025,.975]).tolist())
    return dict(games=len(games), maps=len(gs['proxy']), pairs=len(r)//2,
                outcomes_differ=int((r[::2]!=r[1::2]).sum()), wld=[int((r==v).sum()) for v in (1,-1,0)],
                timeout=sum(bool(g['flags']&2) for g in games), overflow=sum(g['overflow']>0 for g in games),
                decisions=sum(g['decisions'] for g in games), roots=int(counts.sum()), no_roots=int((counts==0).sum()),
                median= float(np.median(counts)), maximum=int(counts.max()), top_50_share=np.sort(counts)[-50:].sum()/counts.sum(),
                noise={k:noise(g) for k,g in gs.items()}, kl=kl, signed_derivative=projections,
                step_sha256=hashlib.sha256(w).hexdigest())


if __name__ == '__main__':
    done, games, series = validate(Path(sys.argv[1]))
    print(json.dumps(dict(receipt=done, **analyze(games, series)), indent=2, allow_nan=False))
