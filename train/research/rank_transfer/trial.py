"""X01: replay-label development only; never open a candidate search handle on test."""
import argparse
from contextlib import contextmanager, ExitStack
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import secrets
import tempfile
import time

import numpy as np

import xpanel as x
import fit
import seat
from menu import Menu
from proxy import Proxy, THRESHOLD
import play as r01
from environment import LIB, Environment
from gate import Gate, decision_key
from search_policy import Handle
from verify import check_game, reservoir, evidence, validate_dev

LIB.x01_snapshot.argtypes = [C.c_void_p, C.c_int] + [np.ctypeslib.ndpointer(np.float32, flags='C')]*4
LIB.x01_snapshot.restype = C.c_int


def stream(f, side, role):
    return (f['policy'] << 32) | (side << 6) | (32 + role)


@contextmanager
def game(models, f, side, teacher=False):
    kits = [f['mine'], f['theirs']][::1-2*side]
    lineup = dict(fixed=[2,4,14], pool=[], lineups=[sum(kits, [])], no_dup=False, mirror_share=0.)
    with ExitStack() as stack:
        env = stack.enter_context(Environment(seed=f['seed'],map_id=f['level'],delay=0,limit=10800,loadouts=lineup))
        assert env.loadouts == kits and [env.state.players[i].id for i in range(2)] == [1,2]
        for p in range(2):
            env.set_actflags(p,0)
            env.set_layout(p,4,ablate=112)

        def handle(role, name):
            h = Handle(env, models[name], rollouts=1 if role else 4)
            stack.callback(h.close)
            h.configure(k=1,n=1,depth=6)
            h.reset(stream(f, side, role))
            return h
        yield env, handle(1,f['opponent']), handle(0,'candidate') if teacher else None
        assert env.ended
        env.check()


def step(env, actions, history):
    for p,(a,b,h) in enumerate(actions.astype(int)):
        assert 0 <= a < 256 and 0 <= b < 16 and 0 <= h < 5
        assert env.mask[p,a] and env.mask[p,256+b] and env.mask[p,272+h]
    env.step(actions)
    history.update(actions)
    history.update(env.telemetry)


def develop(bundle, f, side, selected=()):
    models, proxy, menu = bundle
    actions = np.empty((2,3), np.float32)
    history = hashlib.sha256()
    n, eligible, labels = 0, [], []
    with game(models,f,side,True) as (env,rival,mine):
        gate = Gate(mine,'D')
        while not env.ended:
            assert env.state.header.episode_ticks == 4*n < 10800
            raw = mine.act(side).tolist()
            row, state, y, belief = proxy.outputs()
            assert not LIB.x01_snapshot(mine.ptr, side, row, state, y, belief)
            assert np.isfinite(row).all()
            if float(row[-1]) <= THRESHOLD:
                eligible.append(n)
                if n in selected:
                    key = decision_key(f['policy'],n,side)
                    kit, ready = seat.own_slots(env.rows[side])
                    options, logp = menu.build(row,env.mask[side],raw,key)
                    _, _, first, expected = gate.choose(side,raw,key)
                    assert options.tolist() == expected
                    _, second = gate._rank(side,expected,key+1)
                    scores = np.asarray([first, second])
                    labels.append(dict(level=f['level'], seed=f['seed'], side=side, n=n, kit=kit,
                                       ready=ready, y=y, menu=options, logp=logp, adv=scores-scores[:,:1]))
            actions[side] = raw
            actions[1-side] = rival.act(1-side)
            step(env, actions, history)
            n += 1
        c = mine.counters()
        assert c['decisions'] == rival.counters()['decisions'] == n and rival.counters()['rollouts']==0
        assert c['rollouts'] == 8*len(labels) and c['searched']==2*len(labels)
        assert c['forward_rows'] == 2*(n+c['steps']-gate.terminals)
        assert [r['n'] for r in labels] == list(selected)
        return dict(seed=f['seed'],side=side,level=f['level'],decisions=n,eligible=eligible,history=history.hexdigest()), labels


def learn(path, bundle, dev, start):
    receipts, splits = [], []
    for split, fixtures in [('train',dev[:48]),('valid',dev[48:])]:
        rows = []
        for f in fixtures:
            for side in (0,1):
                original, _ = develop(bundle,f,side)
                selected = reservoir(f,side,original['eligible'])
                replay, labels = develop(bundle,f,side,selected)
                assert original == replay
                receipts.append(dict(original,selected=selected))
                rows.extend(labels)
            if len(receipts)%8==0:
                print('development',len(receipts),'/ 128 CPU s',round(time.process_time()-start,2))
        assert rows
        arrays = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
        with (path/f'{split}.npz').open('xb') as out:
            np.savez(out, **arrays)
        splits.append(arrays)
    r01.save(path/'development.json',receipts)
    model, report = fit.fit(*splits)
    r01.save(path/'model.json',model)
    r01.save(path/'diagnostics.json',report)
    return model


def play(bundle, f, side, arm, model, audit=False):
    models, proxy, menu = bundle
    rng, state = stream(f,side,0), proxy.initial()
    start_rows = proxy.calls
    n = eligible = kills = 0
    trace, choices = [], []
    history = hashlib.sha256()
    requested = [0]*3
    activated = np.zeros(3, np.float64)
    actions = np.empty((2,3), np.float32)
    with game(models,f,side,audit) as (env,rival,ref):
        while not env.ended:
            assert env.state.header.episode_ticks == 4*n < 10800
            key = decision_key(f['policy'],n,side)
            obs, mask = env.rows[side].copy(), env.mask[side].copy()
            obs[seat.TRUTH] = 0
            if audit:
                raw_ref = ref.act(side).tolist()
                out = proxy.outputs()
                assert not LIB.x01_snapshot(ref.ptr,side,*out)
                poison = env.rows[side].copy()
                poison[seat.TRUTH] = np.arange(48)-24
                before = env.rows[1-side].copy()
                env.rows[1-side].fill(np.nan)
                check = proxy.step(poison, state)
                assert all(a.tobytes()==b.tobytes() for a,b in zip(out,check))
            state, rng, raw, v, options, idx = seat.decide(proxy,menu,model,arm,obs,mask,state,rng,key)
            if audit:
                env.rows[1-side][:] = before
                assert raw_ref==raw and state.tobytes()==out[1].tobytes() and v==float(out[0][-1])
                if options is not None:
                    assert options == Gate(ref,'D').choose(side,raw,key)[3]
            eligible += int(v <= THRESHOLD)
            chosen = raw
            if options is not None:
                for a,b,h in options:
                    assert mask[a] and mask[256+b] and mask[272+h]
                choices.append([n,idx])
                chosen = options[idx]
            actions[side] = chosen
            actions[1-side] = rival.act(1-side)
            for j in range(3):
                requested[j] += int(bool(chosen[1] & (2 << j)))
            step(env,actions,history)
            activated += env.telemetry[side,:3]
            kills += r01.kill_credit.credited_kills(env.events(),[1,2])[side]
            trace.append((raw,v,actions[1-side].tolist(),chosen,history.digest(),options,hashlib.sha256(state).digest()))
            n += 1
        st = env.state
        flags = st.header.flags
        players = [st.players[p].flags for p in range(2)]
        win = [bool(v & 2) for v in players]
        score = .5 if flags & 2 or win[0]==win[1] else float(win[side])
        c = rival.counters()
        assert c['decisions'] == n and not c['rollouts']
        return dict(seed=f['seed'],side=side,kits=env.loadouts,opponent=f['opponent'],level=f['level'],delay=0,
                    decisions=n,ticks=st.header.episode_ticks,flags=flags,player_flags=players,score=score,
                    history=history.hexdigest(),eligible=eligible,overrides=sum(i!=0 for _,i in choices),
                    triggers=len(choices),choices=choices,activated=activated.astype(int).tolist(),requested=requested,
                    kills=kills,deaths=st.players[side].deaths,overflow=env.observation_overflow,
                    rival_forwards=int(c['forward_rows']),rollouts=0,forward_rows=proxy.calls-start_rows-n*int(audit)), trace


def trio(bundle,f,side,arms,model):
    rows, traces = {}, {}
    for arm in arms:
        rows[arm], traces[arm] = play(bundle,f,side,arm,model)
    for i,a in enumerate(x.ARMS):
        for b in x.ARMS[:i]:
            for t,u in zip(traces[a],traces[b]):
                assert t[:3] == u[:3] and t[6]==u[6]
                if b!='R':
                    assert t[5]==u[5]
                if t[3]!=u[3]:
                    break
                assert t[4]==u[4]
            else:
                assert len(traces[a])==len(traces[b])
        rows[a]['prefix_ok'] = True
        check_game(rows[a],f,side)
    return rows


def smoke(bundle, model):
    f = dict(seed=81562960,policy=574813,level=6,mine=[4,2,14],
             theirs=x.s.KITS['close-brawl'][0],opponent='close-brawl')
    for side in (0,1):
        orig, _ = develop(bundle,f,side)
        selected = orig['eligible'][:4]
        replay, labels = develop(bundle,f,side,selected)
        assert orig==replay and len(labels)==4
        assert all(np.isfinite(r['adv']).all() and not r['adv'][:,0].any() for r in labels)
        rows = trio(bundle,f,side,x.ARMS,model)
        assert rows['R']['history']==orig['history']
        assert all(rows[a]['overrides']>0 for a in 'PS')
        for a in x.ARMS:
            checked, _ = play(bundle,f,side,a,model,audit=True)
            assert dict(checked,prefix_ok=True)==rows[a]
    print('Smoke: two seats, replay, R/P/S prefixes, reference raw, poisoned truth/rival and state OK')


def run(path, bundle, data, start):
    r01.save(path/'inputs.json',data)
    initial = x.digest(path/'inputs.json')
    print('Frozen inputs',initial)
    model = learn(path,bundle,data['dev'],start)
    assert validate_dev(path,data['dev'])[0] == model
    assert data == x.lock(path/'x01.so')
    key = {}
    for _ in range(2*len(data['test'])):
        arms = list(x.ARMS)
        secrets.SystemRandom().shuffle(arms)
        for a in arms:
            key[secrets.token_hex(16)] = a
    order = list(key)
    assert len(key)==1488
    r01.save(path/'key.json',key)
    files = evidence(path)
    assert files['inputs.json']==initial
    r01.save(path/'freeze.json',dict(files=files,order=order))
    frozen = x.digest(path/'freeze.json')
    print('Frozen model and allocation', frozen)
    model = dict(model,w=np.asarray(model['w']))
    with (path/'games.jsonl').open('x',buffering=1) as out:
        for i,f in enumerate(data['test']):
            for side in (0,1):
                offset = 6*i+3*side
                tokens = order[offset:offset+3]
                rows = trio(bundle,f,side,[key[t] for t in tokens],model)
                for t in tokens:
                    print(json.dumps(dict(rows[key[t]],id=t),allow_nan=False),file=out)
            if (i+1)%8==0:
                print('test',i+1,'/ 248 fixtures CPU s',round(time.process_time()-start,2))
    assert files==evidence(path) and data==x.lock(path/'x01.so') and x.digest(path/'freeze.json')==frozen
    elapsed = time.process_time()-start
    assert elapsed < x.CAP
    r01.save(path/'done.json',dict(freeze=frozen,records=x.digest(path/'games.jsonl'),cpu_seconds=elapsed))


if __name__=='__main__':
    start = time.process_time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--pin',required=True)
    args = ap.parse_args()
    lib = Path(os.environ['BOPL_RESEARCH_LIBRARY'])
    data = x.lock(lib)
    assert args.pin == x.pin(data) and os.nice(0)>=15 and not os.environ['CUDA_VISIBLE_DEVICES']
    assert os.environ['BOPL_RL_FORM_BODY']=='1' and not os.getenv('BOPL_RL_ABILITY_SPAWNS')
    with tempfile.TemporaryDirectory(prefix='x01-') as tmp:
        r01.games.configure(tmp)
        models = {k:r01.load(p,library=str(lib))[0] for k,p in x.s.MODELS.items()}
        for m in models.values():
            assert r01.writer_ablation(m)==112 and m.aim_ar and m.aim_fourier==4 and not m.actflags
        bundle = models, Proxy(models['candidate']), Menu(LIB)
        smoke(bundle,dict(version=fit.VERSION,w=np.zeros(fit.WIDTH),bias=1.,p=.5))
        if args.out:
            assert lib==args.out/'x01.so'
            run(args.out,bundle,data,start)
