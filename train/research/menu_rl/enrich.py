"""Reproduce closed M00 trajectories and keep strictly pre-choice inputs and later V."""
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import signal_check as sc
import selector as s


class Recorder:
    def __init__(self, proxy, threshold):
        self.proxy, self.threshold = proxy, threshold
        self.values, self.inputs, self.ys = [], [], []
        self.initial = proxy.initial

    @property
    def calls(self):
        return self.proxy.calls

    def step(self, obs, state):
        assert not obs[4764:4812].any()
        row, state, y, belief = self.proxy.step(obs,state)
        self.values.append(float(row[-1]))
        if self.values[-1] <= self.threshold:
            self.inputs.append(obs.copy())
            self.ys.append(y.copy())
        return row, state, y, belief


def main():
    start = time.process_time()
    root = Path(__file__).resolve().parents[3]/'native/artifacts/rl'
    src, dest = root/'menu00', root/'menu00_replay'
    done, games, series = sc.validate(src)
    import collect as c
    x = c.x
    assert os.nice(0)>=15 and not os.environ['CUDA_VISIBLE_DEVICES']
    assert os.environ['BOPL_RL_FORM_BODY']=='1' and not os.getenv('BOPL_RL_ABILITY_SPAWNS')
    assert x.x.digest(src/'games.json')=='ba838fb54f915f51cd4704f8ffe6eded895ca0011eb71d191b205b31a1838ada'
    digest = x.x.digest(Path(__file__))
    fixtures = list(c.fixtures())
    manifest = {}
    dest.mkdir()
    with tempfile.TemporaryDirectory(prefix='m00-replay-') as tmp:
        x.r01.games.configure(tmp)
        models = {k:x.r01.load(p, library=str(src/'x01.so'))[0] for k,p in x.x.s.MODELS.items()}
        proxy, menu = x.Proxy(models['candidate']), x.Menu(x.LIB)
        for i, (g,t) in enumerate(zip(games,series,strict=True)):
            rec = Recorder(proxy, x.THRESHOLD)
            r, a = c.play((models,rec,menu),fixtures[i//2],i%2,np.zeros(s.D))
            assert dict(r,sha=g['sha'])==g and np.array_equal(a,t),i
            v = np.array(rec.values+[g['reward']])
            assert len(v)==g['decisions']+1 and np.array_equal(v[t['n']],t['gate'][:,1])
            obs = np.asarray(rec.inputs,np.float32).reshape(len(t),4836)
            y = np.asarray(rec.ys,np.float32).reshape(len(t),512)
            assert np.isfinite(obs).all() and np.isfinite(y).all() and np.isfinite(v).all()
            path = dest/f'{i:03d}.npz'
            with path.open('xb') as out:
                np.savez(out, obs=obs, y=y, v=v)
            manifest[path.name]=x.x.digest(path)
            if (i+1)%16==0:
                print(i+1,'/ 496 identical histories, CPU s',round(time.process_time()-start,2))
    assert x.x.digest(Path(__file__))==digest and c.lock(src/'x01.so')==json.loads((src/'inputs.json').read_bytes())
    x.r01.save(dest/'done.json',dict(source=done,code=digest,files=manifest,cpu=time.process_time()-start))


if __name__=='__main__':
    main()
