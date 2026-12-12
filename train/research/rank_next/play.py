"""R01 whole-game runner. No argument = off-schedule smoke. No result summaries."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time

import numpy as np

import schedule as s
from score import check_game
sys.path[:0] = [str(s.ROOT / d) for d in ('eval', 'league', 'native/tools')]
import games
import kill_credit
from environment import Environment
from gate import Gate, THRESHOLD, decision_key
from native_policy import load, writer_ablation
from search_policy import Handle


def play(models, f, side, arm, discard=False):
    kits = [f['mine'], f['theirs']][::1-2*side]
    fixture = dict(fixed=[2,4,14], pool=[], lineups=[sum(kits, [])], no_dup=False, mirror_share=0.)
    seed = f['seed']
    with ExitStack() as stack:
        env = stack.enter_context(Environment(seed=seed, map_id=f['level'], delay=0, limit=10800, loadouts=fixture))
        assert env.loadouts == kits and [env.state.players[i].id for i in range(2)] == [1,2]
        for p in range(2):
            env.set_actflags(p, 0)
            env.set_layout(p, 4, ablate=112)
        def handle(name, role):
            h = Handle(env, models[name], rollouts=1 if role else 4)
            stack.callback(h.close)
            h.configure(k=1, n=1, depth=6)
            h.reset((seed << 32) | (side << 6) | (32 + role))
            return h
        mine, rival = handle('candidate', 0), handle(f['opponent'], 1)
        gate = Gate(mine, arm) if arm != 'R' else None
        n = eligible = overrides = triggers = kills = 0
        requested = [0,0,0]
        telemetry = np.zeros(9, np.float64)
        actions = np.zeros((2,3), np.float32)
        history = hashlib.sha256()
        trace = []
        while not env.ended:
            assert env.state.header.episode_ticks == 4*n < 10800
            raw = mine.act(side).tolist()
            v = mine.counters()[f'root_value_{side}']
            assert math.isfinite(v)
            chosen = raw
            if v <= THRESHOLD or (discard and n < 4):  # force gate coverage in smoke only
                eligible += 1
                if gate:
                    triggers += 1
                    pick, index, scores, menu = gate.choose(side, raw, decision_key(seed, n, side))
                    assert index == scores.index(max(scores)) and all(map(math.isfinite, scores))
                    assert raw == menu[0] and pick == menu[index] and len(set(map(tuple, menu))) == 4
                    if not discard:
                        chosen = pick
                        overrides += int(raw != chosen)
            actions[side] = chosen
            # The real rival has not been sampled at the instant of choice.
            actions[1-side] = rival.act(1-side)
            for seat in range(2):
                a,b,h = map(int, actions[seat])
                assert env.mask[seat, a] and env.mask[seat, 256+b] and env.mask[seat, 272+h]
            for slot in range(3):
                requested[slot] += int(bool(chosen[1] & (2 << slot)))
            env.step(actions)
            telemetry += env.telemetry[side,:9]
            kills += kill_credit.credited_kills(env.events(), [1,2])[side]
            history.update(actions)
            history.update(env.telemetry)
            # Kept in memory only until common prefixes are checked.
            trace.append((raw, v, actions[1-side].tolist(), chosen, history.digest()))
            n += 1
        env.check()
        st = env.state
        flags = st.header.flags
        players = [st.players[p].flags for p in range(2)]
        winners = [p for p in range(2) if players[p] & 2]
        score = .5 if flags & 2 or len(winners) != 1 else float(winners[0] == side)
        c, r = mine.counters(), rival.counters()
        assert c['decisions'] == r['decisions'] == n and r['rollouts'] == 0 and c['searched'] == triggers
        return dict(seed=seed, side=side, kits=kits, opponent=f['opponent'], level=f['level'], delay=0,
                    decisions=n, ticks=st.header.episode_ticks, flags=flags, player_flags=players, score=score,
                    history=history.hexdigest(), eligible=eligible, overrides=overrides, triggers=triggers,
                    activated=telemetry[:3].astype(int).tolist(), requested=requested, kills=kills,
                    deaths=st.players[side].deaths, overflow=env.observation_overflow,
                    shadow_overflow=gate.overflows if gate else 0, terminals=gate.terminals if gate else 0,
                    rival_forwards=int(r['forward_rows']), **{k:int(c[k]) for k in ('rollouts','steps','forward_rows')}), trace


def paired(traces):
    for i, x in enumerate(traces):
        for y in traces[:i]:
            for a,b in zip(x,y):
                assert a[:3] == b[:3]  # raw draw, pre-choice critic, responding rival
                if a[3] != b[3]:
                    break
                assert a[4] == b[4]
            else:
                assert len(x) == len(y)


def smoke(models):
    f = dict(seed=s.BASE-51, level=3, mine=[16,28,14], theirs=[4,2,14], opponent='bow-zoning')
    start = time.process_time()
    for side in (0,1):
        traces = []
        for arm in 'RND':
            r, trace = play(models, f, side, arm, discard=True)
            traces.append(trace)
            check_game(dict(r, prefix_ok=True), f, side)
            if arm != 'R':
                assert r['triggers'] > 0
        paired(traces)
        assert traces[0] == traces[1] == traces[2]
    print('Smoke: six paired discard histories OK, CPU s', round(time.process_time()-start,2))


def save(path, data):
    with path.open('x') as out:
        print(json.dumps(data, sort_keys=True, allow_nan=False), file=out)


def run(path, models, inputs):
    assert path/'rank.so' == Path(os.environ['BOPL_RESEARCH_LIBRARY'])
    start = time.process_time()
    fixtures = list(s.fixtures())
    key = {}
    for _ in range(2*len(fixtures)):
        arms = list('RND')
        secrets.SystemRandom().shuffle(arms)
        for arm in arms:
            key[secrets.token_hex(16)] = arm
    order = list(key)
    assert len(order) == 1488 and inputs == s.provenance()
    save(path/'key.json', key)
    manifest = dict(fixtures=fixtures, inputs=inputs, binding=s.digest(path/'rank.so'),
                    order=order, key=s.digest(path/'key.json'))
    save(path/'freeze.json', manifest)
    print('Frozen', s.digest(path/'freeze.json'))
    with (path/'games.jsonl').open('x', buffering=1) as out:
        for i, f in enumerate(fixtures):
            for side in (0,1):
                group, traces = [], []
                offset = 6*i+3*side
                for token in order[offset:offset+3]:
                    r, trace = play(models, f, side, key[token])
                    assert time.process_time()-start < 10800
                    group.append(dict(r, id=token))
                    traces.append(trace)
                paired(traces)
                for row in group:
                    row['prefix_ok'] = True
                    check_game(row, f, side)
                    print(json.dumps(row, allow_nan=False), file=out)
            if (i+1)%8 == 0:
                print(i+1, '/ 248 fixtures, CPU s', round(time.process_time()-start,2))
    assert inputs == s.provenance() and manifest['binding'] == s.digest(path/'rank.so')
    save(path/'done.json', dict(cpu_seconds=time.process_time()-start, records=s.digest(path/'games.jsonl'),
                               freeze=s.digest(path/'freeze.json')))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Requires assertions')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    inputs = s.provenance()
    with tempfile.TemporaryDirectory(prefix='r01-') as workspace:
        games.configure(workspace)
        models = {name:load(path)[0] for name,path in s.MODELS.items()}
        for name, model in models.items():
            assert writer_ablation(model) == 112 and model.aim_ar and not model.actflags, name
        smoke(models)
        if args.out:
            run(args.out, models, inputs)
