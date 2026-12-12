"""Exploratory trajectory-level control variates on closed M00 only."""
import json
from pathlib import Path
import sys

import numpy as np
import selector as s
import signal_check as sc


def controls(t, stress):
    """C[k,j] is sum over time of baseline feature k times score coordinate j.

    The observation, clock, proposal, track and count of previous triggers are
    known before the selector draw. Don't use eventual duration or total roots.
    """
    a = t['gate']
    z, _, _ = s.scores(np.zeros(s.D), a, t['rank'], t['idx'])
    clock = t['n']/2700.
    v = a[:,1]
    one = np.ones(len(v))
    phi = np.column_stack((one, v, v*v, one*stress, v*stress, clock, clock*v,
                           t['n']*4 >= 6960, np.log1p(np.arange(len(v))), a[:,2:]))
    return phi.T @ z


def fit(x, y, ridge=.05):
    """Minimize trace variance across games; shrink toward the proxy baseline.

    x[n,k,d] controls; y[n,d] gradient minus proxy correction. Intercepts
    eliminated by centering for fit only. Scale parameters in control RMS.
    """
    features = (x-x.mean(0)).transpose(0,2,1).reshape(-1,x.shape[1])
    target = (y-y.mean(0)).ravel()
    gram = features.T @ features
    scale = np.sqrt(np.maximum(1e-18, gram.diagonal()))
    return np.linalg.solve(gram/np.outer(scale,scale)+ridge*np.eye(len(scale)),
                           features.T @ target/scale)/scale


def bymap(g):
    return g.reshape(-1,4,s.D).mean(1)


def analyze(games, series):
    r = np.array([g['reward'] for g in games])
    x = np.array([controls(t,(i//2)%2) for i,t in enumerate(series)])
    proxy = x[:,0]*r[:,None]-x[:,1]
    ref = sc.estimate(series,r)['proxy']
    np.testing.assert_allclose(bymap(proxy),ref,atol=1e-10)
    split=248
    beta = fit(x[:split],proxy[:split])
    new = bymap(proxy - np.einsum('nkd,k->nd',x,beta))
    t = np.concatenate(series[:split])
    step, _ = s.update(np.zeros(s.D), 4*ref[:62].sum(0), t['gate'],t['rank'],t['idx'])
    draws = np.random.default_rng(81672222).integers(62,size=(10000,62))

    def trace(g):
        # Chunk to keep memory down; pair numerator and denominator by map.
        return np.concatenate([g[d].var(1,ddof=1).sum(1) for d in np.array_split(draws,50)])

    def describe(g):
        y = g @ step
        return dict(**sc.noise(g), projected_var=y.var(ddof=1), direction=y.mean(),
                    ci95=np.quantile(y[draws].mean(1),[.025,.975]).tolist())
    a, b = ref[62:], new[62:]
    return dict(train_maps=62, evaluation_maps=62, coefficients=beta.tolist(),
                proxy=describe(a), adjusted=describe(b), ratio=sc.noise(b)['trace']/sc.noise(a)['trace'],
                ratio_ci95=np.quantile(trace(b)/trace(a),[.025,.975]).tolist())


if __name__ == '__main__':
    done, games, series = sc.validate(Path(sys.argv[1]))
    print(json.dumps(dict(receipt=done, **analyze(games, series)),indent=2,allow_nan=False))
