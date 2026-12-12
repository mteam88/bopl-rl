"""Unscored binding validation: replay existing pilot and compare raw smoke trajectories."""
from collections import Counter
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
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / d) for d in ('eval', 'league', 'native/tools')]
import games
from environment import Environment
from native_policy import load, writer_ablation
from search_policy import Handle
from gate import Gate, decision_key

TRACE = C.CDLL(sys.argv[1])
TRACE.trace_root.argtypes = [C.c_void_p]
TRACE.trace_root.restype = C.c_uint64
TRACE.swap_packet.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_float)]
TRACE.swap_packet.restype = None
TRACE.trace_one.argtypes = [C.c_void_p, C.c_int, C.c_uint64, C.POINTER(C.c_int32),
                            np.ctypeslib.ndpointer(np.float64, shape=(6, 6), flags='C')]
TRACE.trace_one.restype = C.c_int
COUNTS = Counter()
TIMES = {'N': [], 'D': []}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def root(h):
    e = h.env
    return (TRACE.trace_root(h.ptr), e.rows.tobytes(), e.mask.tobytes(), e.telemetry.tobytes(),
            bytes(e.state.header), bytes(e.state.players), e.observation_overflow)


def check_counters(h, n, gates):
    c = h.counters()
    assert c['decisions'] == n and c['rollouts'] == 4*c['searched']
    assert c['forward_rows'] == 2*(n + c['steps'] - sum(g.terminals for g in gates)), c
    COUNTS['shadow_overflows'] += sum(g.overflows for g in gates)
    COUNTS['live_overflows'] += h.env.observation_overflow


def serial_trace(h, side, key, action, score, endpoint):
    out = np.empty((6, 6), np.float64)
    n = TRACE.trace_one(h.ptr, side, key + 2, (C.c_int32 * 3)(*action), out)
    assert 1 <= n <= 6
    status, kills, ticks, deaths = endpoint
    assert n == (ticks+3)//4 and out[:n, 0].sum() == kills and out[:n, 1].sum() == deaths
    total = 0.
    for t, (k, d, flags, mine, theirs, value) in enumerate(out[:n]):
        done, timeout = int(flags) & 1, int(flags) & 2
        assert bool(done) == (status != 0 and t == n-1)
        payout = 0
        if done:
            assert status == (3 if timeout else 2 if mine == theirs else mine-theirs)
            payout = 1 if mine and not theirs and not timeout else -1
        total += .995**t * (payout + .2883693237829292*(k-d))
    if not done:
        assert n == 6
        total += .995**6 * value
    assert abs(score-total) < 5e-7, (total, score, out[:n])
    COUNTS['serial_terminal' if done else 'serial_bootstrap'] += 1
    COUNTS['serial_with_kill_or_death'] += bool(kills or deaths)


def configure(e, policies):
    for side, p in enumerate(policies):
        e.set_layout(side, 4, ablate=writer_ablation(p))
        e.set_actflags(side, p.actflags)
    assert e.forks() and e.ablation_of(0) == e.ablation_of(1) == 112


def handle(e, p, seed, rollouts=4):
    h = Handle(e, p, rollouts=rollouts)
    h.configure(k=1, n=1, depth=6)
    h.reset(seed)
    return h


def smoke(p, opponent, side, discard):
    # Distinct K=1 streams; gate before opponent.act. No searched action reaches env.step.
    seed = 81268998 - side
    histories = []
    with Environment(seed=seed, map_id=3, delay=0, limit=10800) as e:
        configure(e, [p, opponent] if side == 0 else [opponent, p])
        h, opp = handle(e, p, (seed << 32) | 19), handle(e, opponent, (seed << 32) | 20, 1)
        gates = [Gate(h, arm) for arm in ('N', 'D')]
        try:
            for i in range(128):
                raw = h.act(side)
                before = root(h)
                if discard and i % 13 == 0:
                    key = decision_key(seed, i, side)
                    g = gates[(i//13)%2]
                    result = g.choose(side, raw, key)
                    assert before == root(h)
                    packet = (C.c_float * 3)(255, 15, 4)
                    TRACE.swap_packet(h.ptr, 1-side, packet)
                    try:
                        assert g.choose(side, raw, key) == result
                    finally:
                        TRACE.swap_packet(h.ptr, 1-side, packet)
                    _, _, scores, menu = result
                    assert g._rank(side, menu[::-1], key)[1] == scores[::-1]
                    assert g._rank(side, [menu[0]]*4, key) == (0, [scores[0]]*4)
                    assert before == root(h)
                    COUNTS['packet_reorder_duplicate_checks'] += 1
                joint = np.empty((2, 3), np.float32)
                joint[side], joint[1-side] = raw, opp.act(1-side)
                e.step(joint)
                histories.append((before, TRACE.trace_root(opp.ptr), joint.tobytes(), bytes(e.state.header),
                                  bytes(e.state.players), e.telemetry.tobytes()))
                if e.ended:
                    break
            check_counters(h, len(histories), gates)
            check_counters(opp, len(histories), [])
        finally:
            h.close(); opp.close()
    return histories


def replay(p, game):
    seed = game['seed']
    targets = {(r['decision'], r['me']): r for r in game['roots']}
    fixture = dict(fixed=[2, 4, 14], pool=[], lineups=[game['lineup']], no_dup=False, mirror_share=0.)
    history = hashlib.sha256()
    with Environment(seed=seed, map_id=game['level'], delay=0, limit=10800, loadouts=fixture) as e:
        assert e.loadouts[0] + e.loadouts[1] == game['lineup']
        configure(e, [p, p])
        h = handle(e, p, (seed << 32) | 103)
        gates = {arm: Gate(h, arm) for arm in TIMES}
        try:
            for i in range(game['decisions']):
                assert not e.ended
                joint = np.empty((2, 3), np.float32)
                for side in (0, 1):
                    raw = h.act(side)
                    joint[side] = raw
                    r = targets.pop((i, side), None)
                    if r is None:
                        continue
                    assert e.state.header.episode_ticks == r['tick']
                    before = root(h)
                    key = decision_key(seed, i, side)
                    for offset, arm in ((0, 'N'), (4, 'D')):
                        start = time.thread_time_ns()
                        chosen, idx, scores, menu = gates[arm].choose(side, raw, key)
                        TIMES[arm].append((time.thread_time_ns()-start)/1e6)
                        assert before == root(h)
                        assert menu == r['menu'][offset:offset+4] and scores == r['scores'][offset:offset+4]
                        assert idx + offset == r['chosen'][offset//4] and chosen == menu[idx]
                        assert len(set(map(tuple, menu))) == 4 and menu[0] == raw.tolist()
                        json.dumps([chosen, idx, scores, menu], allow_nan=False)
                        # Check one action per menu, including nonterminal value bootstraps.
                        j = (i + side + seed) % 4
                        serial_trace(h, side, key, menu[j], scores[j], r['ranked'][offset+j])
                        assert before == root(h)
                    COUNTS['pilot_roots'] += 1
                history.update(joint)
                e.step(joint)
                history.update(e.telemetry)
            assert not targets and e.ended and history.hexdigest() == game['history']
            assert e.state.header.flags == game['flags'] and e.state.header.episode_ticks == game['ticks']
            c = h.counters()
            assert c['decisions'] == 2*game['decisions'] and c['searched'] == 2*len(game['roots'])
            assert c['rollouts'] == 4*c['searched']
            assert c['forward_rows'] == 2*(game['decisions'] + c['steps'] - sum(g.terminals for g in gates.values()))
            COUNTS['shadow_overflows'] += sum(g.overflows for g in gates.values())
            COUNTS['live_overflows'] += e.observation_overflow
            COUNTS['pilot_games'] += 1
            COUNTS['pilot_decisions'] += game['decisions']
        finally:
            h.close()


def main():
    if not __debug__:
        raise RuntimeError('preflight requires Python assertions')
    manifest = HERE.parent / 'rank_retest/pilot.json'
    pilot = json.loads(manifest.read_text())
    for name, sha in pilot['sha256'].items():
        assert digest(ROOT / name) == sha, name
    assert len(pilot['games']) == 32 and pilot['delay'] == 0
    print('gate.so', digest(Path(os.environ['BOPL_RESEARCH_LIBRARY'])), 'pilot', digest(manifest))
    base = ROOT / 'native/artifacts/rl'
    other = base / 'v5_h512_70b_elastic/v5_h512_70b_ema.bin'
    assert digest(other) == '11b48c0ddbcb1d51cd4296fe15feb1e23dab44c86d880960a760d2e82e85e2cb'
    start = time.process_time()
    with tempfile.TemporaryDirectory(prefix='rank-next-preflight-') as tmp:
        games.configure(tmp)
        p, _ = load(base / 'v5_h512_142b/v5-142b-ema.bin')
        opponent, _ = load(other)
        for side in (0, 1):
            control = smoke(p, opponent, side, False)
            assert smoke(p, opponent, side, True) == control
            COUNTS['discard_smoke_decisions'] += len(control)
        print('raw vs discarded matched', dict(COUNTS))
        for game in sorted(pilot['games'], key=lambda x: x['decisions']):
            replay(p, game)
    assert COUNTS['pilot_roots'] == 529 and COUNTS['serial_terminal'] and COUNTS['serial_bootstrap']
    print('PASS', dict(COUNTS), 'CPU seconds', round(time.process_time()-start, 2))
    for arm, ms in TIMES.items():
        print(arm, 'calls', len(ms), 'CPU ms mean/p50/p95/p99',
              np.round([np.mean(ms), *np.quantile(ms, [.50, .95, .99])], 4).tolist())


if __name__ == '__main__':
    main()
