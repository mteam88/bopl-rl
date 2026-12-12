"""M00: development only. Two independent index tapes on each common world."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import selector as s

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'rank_transfer'))
import trial as x

BASE = 81671000
CAP = 1600
DT = np.dtype([('n', 'i4'), ('mask', 'u1', 277), ('menu', 'i4', (4, 3)), ('logp', 'f4', (4, 3)),
               ('gate', 'f8', s.K), ('rank', 'f8', (3, s.D-s.K)), ('joint', 'f8', 4),
               ('draws', 'f8', 2), ('idx', 'i4')])


def fixtures():
    # xpanel.fixtures reuses its dev policy tape for new bases; replace it.
    rng = np.random.default_rng([BASE, 100])
    for i, f in enumerate(x.x.fixtures(BASE, 124)):
        yield dict(f, side=(i//2+i%2)%2, policy=int(rng.integers(1, 2**32)))


def lock(lib):
    original = x.x.lock(lib)
    fs = list(fixtures())
    for key in ('policy', 'seed'):
        assert len({f[key] for f in original['dev']+original['test']+fs}) == 312+248
        assert not {f[key] for f in fs}.intersection([*range(81383000,81383248),*range(81452000,81452496)])
    files = {p.name: x.x.digest(p) for p in [HERE/name for name in ('collect.py','selector.py','run.sh','PLAN.md')]}
    return dict(x01=x.x.pin(original), files=files, cap=CAP, fixtures=fs)


def tape(f, twin):
    return np.random.default_rng([f['policy'], f['side'], twin, BASE]).random((2700, 2))


def play(bundle, f, twin, w, arm='learn', poison=False):
    models, proxy, menu = bundle
    side = f['side']
    draws = tape(f, twin)
    rng, state = x.stream(f, side, 0), proxy.initial()
    n = k = 0
    start = proxy.calls
    history = hashlib.sha256()
    data = np.empty(2700, DT)
    actions = np.empty((2, 3), np.float32)
    assert arm in ('raw', 'learn', 'sham')
    with x.game(models, f, side) as (env, rival, _):
        while not env.ended:
            assert env.state.header.episode_ticks == 4*n < 10800
            obs, mask = env.rows[side].copy(), env.mask[side].copy()
            if poison:
                other = env.rows[1-side].copy()
                env.rows[1-side].fill(np.nan)
                obs[x.seat.TRUTH] = np.arange(48)+1
            obs[x.seat.TRUTH] = 0
            row, state, _, _ = proxy.step(obs, state)
            raw, rng = menu.raw(row, mask, rng)
            chosen = raw
            v = float(row[-1])
            if arm != 'raw' and v <= x.THRESHOLD:
                opts, lp = menu.build(row, mask, raw, x.decision_key(f['policy'], n, side))
                assert np.array_equal(opts[0], raw) and len(set(map(tuple, opts))) == 4
                assert mask[opts + [0, 256, 272]].all()
                gate, rank = s.features(obs, v, opts, lp)
                p, q, joint = s.distribution(w, gate, rank, sham=arm=='sham')
                idx = s.choose(p, q, draws[n])
                chosen = opts[idx]
                data[k] = n, mask, opts, lp, gate, rank, joint, draws[n], idx
                k += 1
            actions[side] = chosen
            if poison:
                env.rows[1-side][:] = other
            actions[1-side] = rival.act(1-side)
            x.step(env, actions, history)
            n += 1
        st = env.state
        flags = st.header.flags
        players = [st.players[p].flags for p in range(2)]
        win = [bool(v & 2) for v in players]
        r = 0 if flags & 2 else int(win[side])-int(win[1-side])
        c = rival.counters()
        assert proxy.calls-start == n == c['decisions'] and not c['rollouts']
        return dict(seed=f['seed'], side=side, twin=twin, decisions=n, eligible=k, reward=r,
                    ticks=st.header.episode_ticks, flags=flags, players=players, overflow=env.observation_overflow,
                    history=history.hexdigest()), data[:k].copy()


def smoke(bundle):
    f = dict(seed=BASE-70, level=6, policy=576227, mine=[4, 2, 14],
             theirs=x.x.s.KITS['close-brawl'][0], opponent='close-brawl')
    for seat in range(2):
        f['side'] = seat
        ref, _ = x.play(bundle, f, seat, 'R', None)
        raw, _ = play(bundle, f, 0, np.zeros(s.D), 'raw')
        assert raw['history'] == ref['history'] and raw['reward'] == 2*ref['score']-1
        original, a = play(bundle, f, 0, np.zeros(s.D))
        replay, b = play(bundle, f, 0, np.zeros(s.D), 'sham', poison=True)
        assert original == replay and np.array_equal(a, b)
        print('smoke seat', seat, 'raw history, poison and initial sham parity;', len(a), 'roots')
        if len(a):
            assert not np.array_equal(a['draws'], tape(f, 1)[a['n']])
    assert len(a) or original['history'] == raw['history']


def run(bundle, out, data, pin, start):
    x.r01.save(out/'inputs.json', data)
    manifest = x.x.digest(out/'inputs.json')
    records = []
    for i, f in enumerate(data['fixtures']):
        for twin in range(2):
            record, a = play(bundle, f, twin, np.zeros(s.D))
            path = out/f'{len(records):03d}.npy'
            with path.open('xb') as file:
                np.save(file, a, allow_pickle=False)
            records.append(dict(record, sha=x.x.digest(path)))
        if (i+1)%8 == 0:
            print(len(records), '/ 496 games, CPU s', round(time.process_time()-start, 2))
    assert lock(out/'x01.so') == data and manifest == x.x.digest(out/'inputs.json')
    x.r01.save(out/'games.json', records)
    elapsed = time.process_time()-start
    assert elapsed < CAP
    x.r01.save(out/'done.json', dict(pin=pin, manifest=manifest, cpu=elapsed, games=x.x.digest(out/'games.json')))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    start = time.process_time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pin')
    args = ap.parse_args()
    lib = Path(os.environ['BOPL_RESEARCH_LIBRARY'])
    data = lock(lib)
    pin = x.x.pin(data)
    print('M00 input pin', pin)
    assert not args.pin or pin == args.pin
    assert os.nice(0) >= 15 and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['BOPL_RL_FORM_BODY'] == '1' and not os.getenv('BOPL_RL_ABILITY_SPAWNS')
    with tempfile.TemporaryDirectory(prefix='m00-') as tmp:
        x.r01.games.configure(tmp)
        models = {k:x.r01.load(p, library=str(lib))[0] for k,p in x.x.s.MODELS.items()}
        for m in models.values():
            assert x.r01.writer_ablation(m) == 112 and m.aim_ar and m.aim_fourier == 4 and not m.actflags
        bundle = models, x.Proxy(models['candidate']), x.Menu(x.LIB)
        smoke(bundle)
        if args.pin:
            run(bundle, lib.parent, data, pin, start)
