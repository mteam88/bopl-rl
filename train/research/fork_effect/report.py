"""E00 post-closure verifier. Re-admit M00, replay and all labels before scoring."""
import argparse
import json
import os
import numpy as np

import forks as f
from forks import rc, score

OUT = rc.ROOT/'fork_effect00'
PIN = '303e514eab18f866004ef17051f8a9dfff5e8ff784548b48cd9ad1baabcc84cb'


def check_lags(t, obs, index, lag):
    assert lag.dtype == np.float32 and lag.shape == (len(index), 3, 1+len(f.COLS))
    assert np.isfinite(lag).all()
    # Check every independently available past observation, including unselected roots.
    at = t['n'][index, None] - np.asarray(f.LAGS)
    assert np.array_equal(lag[..., 0], at >= 0) and not lag[at < 0].any()
    valid = np.intersect1d(at, t['n'])
    if len(valid):
        # Several distinct lags can point at the same decision.
        repeated = np.isin(at, valid)
        src = np.searchsorted(t['n'], at[repeated])
        assert np.array_equal(lag[repeated][:, 1:], obs[src][:, f.COLS])
        return int(repeated.sum())
    return 0


def check(pin):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('require assertions and CUDA_VISIBLE_DEVICES empty')
    receipt = json.loads((OUT/'done.json').read_bytes())
    assert receipt['pin'] == pin == PIN and 0 < receipt['cpu'] < f.CAP
    games, series, replay = rc.check()
    import collect as c
    inputs = f.lock(OUT)
    assert inputs == json.loads((OUT/'inputs.json').read_bytes()) and c.x.x.pin(inputs) == pin
    fixtures = list(c.fixtures())
    assert len(fixtures) == score.MAPS*2 and {a['level'] for a in fixtures} == set(range(score.MAPS))
    for a,b in zip(fixtures[::2], fixtures[1::2], strict=True):
        assert a['level'] == b['level'] and (a['track'], b['track']) == ('generalist', 'stress')
    assert len(games) == score.MAPS*4 and sum(map(len,series)) == 33964
    expected = {f'{i:03d}.npz' for i in range(len(games))}
    assert set(receipt['files']) == {p.name for p in OUT.glob('*.npz')} == expected
    labels, checked, present = [], 0, 0
    for i,(g,t) in enumerate(zip(games,series,strict=True)):
        fix = fixtures[i//2]
        assert g['seed']==fix['seed'] and g['side']==fix['side'] and g['twin']==i%2
        path = OUT/f'{i:03d}.npz'
        assert rc.digest(path) == receipt['files'][path.name]
        with np.load(path,allow_pickle=False) as z:
            assert sorted(z.files)==['effects','index','lag']
            idx, lag, a = z['index'], z['lag'], z['effects']
        assert idx.dtype == np.int64 and np.array_equal(idx,f.sample(i,len(t)))
        assert a.shape==(len(idx),2,3,4,24)
        f.check_effects(a)
        assert (a[...,6] == np.floor(a[...,6])).all() and not a[...,5][a[...,4]==1].any()
        obs,_,_ = rc.read(i,g,t,replay['files'])
        checked += check_lags(t,obs,idx,lag)
        present += int(lag[...,0].sum())
        labels.append((idx,lag,a))
    assert sum(len(idx) for idx,_,_ in labels)==16181 and sum(not len(t) for t in series)==74
    return (dict(pin=pin,sha256=rc.digest(OUT/'done.json'),cpu=receipt['cpu'],
                 lag_present=present,lag_crosschecked=checked,decisions=sum(g['decisions'] for g in games)),
            games,series,replay,labels)


def analyze(pin):
    summary, games, series, _, labels = check(pin)
    targets = [a[:,:,2,:,0] for _,_,a in labels]
    for j,name in enumerate(('critic','proxy','reward')):
        records = [(len(t), a[...,j]) for t,(_,_,a) in zip(series,labels,strict=True)]
        summary[name] = score.analyze(records,targets)
    # Fork counts and terminal indicators, not independent draws or completed game scores.
    a = np.concatenate([a for _,_,a in labels])
    summary['branches_at_each_depth'] = len(a)*2*4
    summary['counts'] = {}
    for j,d in enumerate(f.LAGS):
        b = a[:,:,j]
        summary['counts'][d] = dict(terminal=int(b[...,3].sum()), timeout=int(b[...,4].sum()),
            signed_sum=int(b[...,5].sum()),overflow=int(b[...,7].sum()),
            flat_menus=[int((np.ptp(b[...,k],axis=-1)==0).sum()) for k in range(3)],
            activation_varies=int((np.ptp(b[...,13:16],axis=2)!=0).any(-1).sum()))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pin',required=True)
    print(json.dumps(analyze(p.parse_args().pin),allow_nan=False,indent=2))
