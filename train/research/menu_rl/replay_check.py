"""Admission check for private M00 pre-choice inputs. No world or fork queries."""
import hashlib
import json
from pathlib import Path

import numpy as np
import selector as s
import signal_check as sc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]/'native/artifacts/rl'
SRC, DEST = ROOT/'menu00', ROOT/'menu00_replay'
PIN = 'a897b967c4e6ee98ce4fa2dafb1401d636d0ef17646f2097565becbc75da2e3f'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(i, g, t, files):
    path = DEST/f'{i:03d}.npz'
    assert digest(path) == files[path.name]
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == {'obs','y','v'}
        obs, y, v = z['obs'], z['y'], z['v']
    validate_rows(g, t, obs, y, v)
    return obs, y, v


def validate_rows(g, t, obs, y, v):
    assert obs.shape == (len(t),4836) and y.shape == (len(t),512)
    assert obs.dtype == y.dtype == np.float32 and v.dtype == np.float64
    assert v.shape == (g['decisions']+1,) and v[-1] == g['reward']
    assert np.isfinite(obs).all() and np.isfinite(y).all() and np.isfinite(v).all()
    assert not obs[:,4764:4812].any() and np.array_equal(v[t['n']],t['gate'][:,1])
    for o, r in zip(obs,t,strict=True):
        gate, rank = s.features(o,v[r['n']],r['menu'],r['logp'])
        assert np.array_equal(gate,r['gate']) and np.array_equal(rank,r['rank'])


def check():
    done, games, series = sc.validate(SRC)
    import collect as c
    assert digest(DEST/'done.json') == PIN
    receipt = json.loads((DEST/'done.json').read_bytes())
    assert receipt['source'] == done and receipt['code'] == digest(HERE/'enrich.py')
    assert 0 < receipt['cpu'] < 900
    files = receipt['files']
    assert set(files) == {f'{i:03d}.npz' for i in range(496)}
    for i,(g,t) in enumerate(zip(games,series,strict=True)):
        _, _, v = read(i,g,t,files)
        assert np.array_equal(np.flatnonzero(v[:-1] <= c.x.THRESHOLD),t['n'])
    return games, series, receipt


if __name__ == '__main__':
    games, series, r = check()
    print(json.dumps(dict(pin=PIN, source=r['source'], code=r['code'], cpu=r['cpu'],
                          games=len(games), decisions=sum(g['decisions'] for g in games),
                          roots=sum(map(len,series))), indent=2))
