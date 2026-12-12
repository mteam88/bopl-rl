"""E00: attach offline conditional labels to exact M00 prefixes, never play them."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'menu_rl'))
import replay_check as rc
import cross_score as score

LAGS = (1,3,6)
COLS = np.r_[66:204,684:792,4812:4836]
CAP = 2400


def sample(i, count):
    rng = np.random.default_rng([81673000,i])
    return np.sort(rng.choice(count,min(count,score.CAP),replace=False))


def lock(out):
    files = [HERE/p for p in ('PLAN.md','effects.c','run.sh','forks.py','cross_score.py')]
    files += [rc.HERE/p for p in ('signal_check.py','enrich.py','replay_check.py')]
    return dict(files={str(p.relative_to(HERE.parent)):rc.digest(p) for p in files},
                replay=rc.PIN, binary=rc.digest(out/'effects.so'), cap=CAP)


def binding(path):
    lib = C.CDLL(str(path.resolve()))
    ptr = np.ctypeslib.ndpointer
    lib.e00.argtypes = [C.c_void_p,C.c_int,C.c_uint64,ptr(np.int32,shape=(4,3),flags='C'),
                        ptr(np.float64,shape=(3,4,24),flags='C')]
    lib.e00.restype = C.c_int
    lib.trace_root.argtypes, lib.trace_root.restype = [C.c_void_p], C.c_uint64
    lib.swap_packet.argtypes = [C.c_void_p,C.c_int,ptr(np.float32,shape=(3,),flags='C')]
    lib.swap_packet.restype = None
    return lib


def check_effects(a):
    assert a.dtype == np.float64 and a.shape[-3:] == (3,4,24) and np.isfinite(a).all()
    done = a[...,3].astype(bool)
    assert np.isin(a[...,3:5],[0,1]).all() and np.isin(a[...,5],[-1,0,1]).all()
    assert not a[...,4:6][~done].any()
    assert (a[...,0][done] == a[...,2][done]).all() and (a[...,1][done] == a[...,2][done]).all()
    ticks = a[...,6]
    assert (ticks>0).all() and (ticks<=np.array(LAGS)[:,None]*4).all()
    assert np.all(done | (ticks==np.array(LAGS)[:,None]*4))
    counters = a[...,[7,12,13,14,15,20,21,22,23]]
    assert (counters>=0).all() and (counters==np.floor(counters)).all()
    assert (np.diff(counters,axis=-3)>=0).all()
    for j in (0,1):
        absorbed = done[...,j,:]
        assert np.array_equal(a[...,j,:,:][absorbed],a[...,j+1,:,:][absorbed])
        assert (ticks[...,j+1,:][~absorbed]>4*LAGS[j]).all()


def fork(lib, gate, side, key, opts, verify=False, poison=False):
    h, e = gate.handle, gate.handle.env
    def live():
        return (lib.trace_root(h.ptr), e.rows.tobytes(), e.mask.tobytes(), bytes(e.state.header),
                bytes(e.state.players),e.telemetry.tobytes(),e.observation_overflow)
    before = live()
    def run(menu, stream):
        out = np.full((3,4,24),np.nan)
        err = lib.e00(h.ptr,side,key+stream+2,np.ascontiguousarray(menu),out)
        if err:
            raise RuntimeError(f'e00 {err} at key {key}')
        return out
    labels = np.stack([run(opts,j) for j in range(2)])
    check_effects(labels)
    for j,a in enumerate(labels):
        if verify:
            t, o = gate.terminals, gate.overflows
            idx, ref = gate._rank(side,opts,key+j)
            assert np.array_equal(a[2,:,0],ref) and idx == a[2,:,0].argmax()
            assert gate.terminals-t == a[2,:,3].sum() and gate.overflows-o == a[2,:,7].sum()
        if poison:
            packet = np.array([255,15,4],np.float32)
            lib.swap_packet(h.ptr,1-side,packet)
            try:
                assert np.array_equal(a,run(opts,j)) and np.array_equal(a[:,::-1],run(opts[::-1],j))
            finally:
                lib.swap_packet(h.ptr,1-side,packet)
    assert before == live()
    return labels


def replay(bundle, i, g, t, files, smoke):
    c, models, proxy, menu, lib, fixtures = bundle
    x, f = c.x, fixtures[i//2]
    obs, ys, vs = rc.read(i,g,t,files)
    side = f['side']
    selected = sample(i,len(t))
    if smoke:
        selected = selected[:3]
    labels = np.empty((len(selected),2,3,4,24),np.float64)
    lag = np.zeros((len(selected),3,1+len(COLS)),np.float32)
    past = np.empty((7,len(COLS)),np.float32)
    history = hashlib.sha256()
    actions = np.empty((2,3),np.float32)
    row, state, y, belief = proxy.outputs()
    n = k = j = 0
    with x.game(models,f,side,True) as (env,rival,mine):
        gate = x.Gate(mine,'D')
        while not env.ended:
            assert env.state.header.episode_ticks == 4*n < 10800
            raw = mine.act(side).tolist()
            assert not x.LIB.x01_snapshot(mine.ptr,side,row,state,y,belief)
            assert row[-1] == vs[n]
            current = env.rows[side]
            past[n%7] = current[COLS]
            actions[side] = raw
            if float(row[-1]) <= x.THRESHOLD:
                r = t[k]
                assert n == r['n'] and np.array_equal(env.mask[side],r['mask'])
                visible = current.copy()
                visible[x.seat.TRUTH] = 0
                assert np.array_equal(visible,obs[k]) and np.array_equal(y,ys[k])
                key = x.decision_key(f['policy'],n,side)
                options, lp = menu.build(row,env.mask[side],raw,key)
                assert np.array_equal(options,r['menu']) and np.array_equal(lp,r['logp'])
                if j<len(selected) and k == selected[j]:
                    for l,d in enumerate(LAGS):
                        if n>=d:
                            lag[j,l,0] = 1
                            lag[j,l,1:] = past[(n-d)%7]
                    labels[j] = fork(lib,gate,side,key,options,smoke or j%8==0,smoke)
                    j += 1
                actions[side] = options[r['idx']]
                k += 1
            actions[1-side] = rival.act(1-side)
            x.step(env,actions,history)
            n += 1
        st = env.state
        assert n == g['decisions'] == mine.counters()['decisions'] == rival.counters()['decisions']
        assert j == len(selected) and k == len(t) and history.hexdigest() == g['history']
        assert st.header.flags == g['flags'] and st.header.episode_ticks == g['ticks']
        assert [st.players[p].flags for p in range(2)] == g['players'] and env.observation_overflow == g['overflow']
        assert np.isfinite(lag).all() and gate.handle.counters()['rollouts']==8*(j if smoke else (j+7)//8)
    return dict(index=selected, lag=lag, effects=labels)


def main():
    start = time.process_time()
    ap = argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--pin')
    args = ap.parse_args()
    assert __debug__ and os.nice(0)>=15 and not os.environ['CUDA_VISIBLE_DEVICES']
    assert os.environ['BOPL_RL_FORM_BODY']=='1' and not os.getenv('BOPL_RL_ABILITY_SPAWNS')
    out = args.out
    games, series, receipt = rc.check()
    import collect as c
    x = c.x
    data = lock(out)
    pin = x.x.pin(data)
    print('E00 pin',pin)
    assert args.smoke or args.pin==pin
    fixtures = list(c.fixtures())
    assert len({f['level'] for f in fixtures})==124
    with tempfile.TemporaryDirectory(prefix='e00-') as tmp:
        x.r01.games.configure(tmp)
        models = {k:x.r01.load(p,library=str(rc.SRC/'x01.so'))[0] for k,p in x.x.s.MODELS.items()}
        bundle = c, models, x.Proxy(models['candidate']), x.Menu(x.LIB), binding(out/'effects.so'), fixtures
        def do(i, smoke):
            return replay(bundle,i,games[i],series[i],receipt['files'],smoke)
        for side in (0,1):
            i = next(i for i,g in enumerate(games) if g['side']==side and g['eligible']>=3)
            assert len(do(i,True)['index'])==3
        print('Both seats: repeat, permutation, packet poison, Gate parity, replay OK')
        if args.smoke:
            return
        x.r01.save(out/'inputs.json',data)
        files = {}
        for i in range(len(games)):
            arrays = do(i,False)
            path = out/f'{i:03d}.npz'
            with path.open('xb') as dest:
                np.savez(dest,**arrays)
            files[path.name] = rc.digest(path)
            if (i+1)%16==0:
                print(i+1,'/ 496 games, CPU s',round(time.process_time()-start,2))
        assert data==lock(out)==json.loads((out/'inputs.json').read_bytes())
        assert rc.check()[2] == receipt
        elapsed = time.process_time()-start
        assert elapsed < CAP
        x.r01.save(out/'done.json',dict(pin=pin,files=files,cpu=elapsed))


if __name__=='__main__':
    main()
