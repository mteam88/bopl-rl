"""F01: paired, D0 CPU screen for the effect of the Drill observation export."""
import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes as C
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import shutil
from statistics import mean
import struct
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
if not __debug__ or not sys.dont_write_bytecode:
    raise RuntimeError('Use python -B without -O')
os.environ.update(CUDA_VISIBLE_DEVICES='', BOPL_RL_ABILITY_SPAWNS='0', BOPL_RL_NO_RECORD='1')
sys.path.insert(0, str(HERE.parent / 'clock_residual'))
from probe import c, actor_diff, check_form
import layout
import numpy as np

NAMESPACE = 'F01-20261212-v1'
S2 = c.ART / 'v5_h512_s2/run/checkpoints/policy-16418930688-ema.bin'
LIMIT = 10800
DRILL = 26
ALL = [i for i in range(2, 39) if i not in (12, 15)]
OTHER = [i for i in ALL if i != DRILL]


def draw(key, n):
    # Rejection sampling; never bias a slot by a modulo remainder.
    for retry in range(100):
        blob = f'{NAMESPACE}/{key}/{retry}'.encode()
        x = int.from_bytes(sha256(blob).digest(), 'big')
        if x < 2**256 - 2**256 % n:
            return x % n
    raise RuntimeError('SHA rejection limit')


def scenario(track, level, kits):
    key = f'{track}/{level}'
    return dict(track=track, level=level, world=draw(key+'/world', 2**32),
                sampler=draw(key+'/sampler', 2**32), kits=kits)


def schedule():
    rows = []
    for track, total in [('negative', 6), ('generalist', 124), ('stress', 60)]:
        pool = ALL if track == 'generalist' else OTHER
        maps = sorted(range(124), key=lambda m: draw(f'{track}/{m}/order', 2**256))
        for i, level in enumerate(maps[:total]):
            slots = [pool[draw(f'{track}/{level}/slot/{s}', len(pool))] for s in range(6)]
            if track == 'stress':
                slots[i % 6] = DRILL
            rows.append(scenario(track, level, [slots[:3], slots[3:]]))
    return rows


SMOKE = [scenario('smoke-negative', 0, [[2, 4, 14], [5, 7, 27]]),
         scenario('smoke-self', 1, [[26]*3, [2, 4, 14]]),
         scenario('smoke-other', 2, [[2, 4, 14], [26]*3])]


def check_pins():
    pins = json.loads((HERE / 'pins.json').read_text())
    for name, expected in pins.items():
        assert c.digest(c.ROOT / name) == expected, name
    return pins


def zero(path, tmp):
    meta = json.loads(Path(str(path)+'.json').read_text())
    cfg = meta['config']
    assert (meta['architecture'], meta['obs_size'], meta['action_sizes'], meta['precision']) == (
        layout.V4_ARCHITECTURE, 4836, [256, 16, 5], 'float32')
    assert meta['v4_shape']['ablate'] == cfg['v4_shape']['ablate'] == 112
    assert cfg['weights'] == 'ema' and not layout.action_flags(cfg)
    assert cfg['learner_delay_ticks'] == cfg['observation_delay_ticks'] == 9
    cfg.update(learner_delay_ticks=0, observation_delay_ticks=0)
    copy = tmp / path.name
    shutil.copyfile(path, copy)
    assert c.digest(copy) == meta['weights_sha256'] == c.digest(path)
    Path(str(copy)+'.json').write_text(json.dumps(meta))
    return copy, meta['weights_sha256']


def agent(stack, spec, row, seat):
    path, digest = spec
    a = stack.enter_context(c.Agent(path, players=2, player=seat))
    a.lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
    a.lib.bopl_agent_set_map.restype = None
    a.lib.bopl_agent_set_map(a.handle, row['level'])
    a.reset(row['sampler'])
    assert a.is_policy and a.id == 'policy:'+digest and a.observation_delay == 0
    assert a.warmup_ticks == 240 and a.max_episode_ticks == LIMIT
    assert a.lib.bopl_agent_repeat(a.handle) == 4 and a.decisions == 0
    return a


def world(stack, row, seat, stamp):
    players = [dict(color=i, team=i, keyboard=False, abilities=row['kits'][i ^ seat]) for i in range(2)]
    meta = dict(players=players, level=row['level'], mode=0, stocks=0, seed=row['world'])
    os.environ['BOPL_RL_FORM_BODY'] = str(int(stamp))
    w = stack.enter_context(c.ReplayWorld(meta, '/dev/null', game=c.SIMS['q32'], warmup_ticks=240,
                                          limit=LIMIT, check_identity=False))
    s = w.state
    assert s.header.player_count == s.header.slime_count == 2 and not w.ended
    by_owner = {r.owner: list(r.abilities) for r in s.slimes[:2]}
    assert by_owner == {i+1: p['abilities'] for i, p in enumerate(players)}
    return w


def outcome(won, seat, timeout):
    # A simultaneous elimination can set *both* win bits (eval/gpu_eval.c).
    if timeout:
        return .5, 'timeout'
    if won[0] == won[1]:
        return .5, 'both-dead' if won[0] else 'neither-won'
    return int(won[seat]), None


class PathGame:
    """One arm, two exports from the same game history. Actors indexed by role."""
    def __init__(self, stack, row, seat, specs, stamped):
        self.seat, self.stamped = seat, stamped
        self.worlds = [world(stack, row, seat, i) for i in range(2)]
        self.actors = [agent(stack, spec, row, seat ^ i) for i, spec in enumerate(specs)]
        self.sd = None
        self.result = None

    def observe(self, e):
        plain, stamped = [w.state for w in self.worlds]
        if e % 256 == 0 and time.process_time() > 3295:
            raise TimeoutError('CPU budget exhausted; no scores reported')
        h = plain.header
        assert e == h.episode_ticks <= LIMIT and not h.flags & 8
        self.wires = p, s = c.state_bytes(plain), c.state_bytes(stamped)
        # Even two accidentally stamped exports must not pass as identical.
        if h.entity_count:
            entity = type(plain.entities[0])
            flags = np.ndarray((h.entity_count,), dtype='<u4', buffer=p,
                offset=C.sizeof(h)+2*C.sizeof(plain.players[0])+entity.flags.offset,
                strides=(C.sizeof(entity),))
            assert not int(np.bitwise_or.reduce(flags)) & (3 << 24)
        self.owners = check_form(s, p, stamped, plain)
        assert (p != s) == bool(self.owners) and set(self.owners) <= {1, 2}
        if self.sd is None and h.sudden_death:
            self.sd = e
        if h.flags & 1:
            timeout = bool(h.flags & 2)
            won = [bool(r.flags & 2) for r in plain.players[:2]]
            assert not timeout or e == LIMIT
            score, draw_kind = outcome(won, self.seat, timeout)
            self.result = dict(score=score, ticks=e, timeout=timeout, sd_tick=self.sd, draw_kind=draw_kind)
        else:
            assert e < LIMIT and not h.flags & 2

    def act(self, e):
        packets = []
        for a, wire in zip(self.actors, [self.wires[self.stamped], self.wires[1]]):
            status, packet = a.tick(wire)
            assert status == 0 and a.decisions == e // 4 + 1
            if not e % 4:
                assert np.isfinite(a.observation).all() and np.isfinite(a.logits[:277]).all()
            packets.append(packet)
        self.packets = packets

    def advance(self):
        packets = self.packets[::-1] if self.seat else self.packets
        for w in self.worlds:
            w.step(packets)


def prefix_update(digest, game):
    digest.update(game.wires[0])
    for packet in game.packets:
        digest.update(struct.pack('<BH', *packet))


def collapsed(row, seat, specs):
    digest = sha256()
    with ExitStack() as stack:
        game = PathGame(stack, row, seat, specs, True)
        for e in range(LIMIT+1):
            game.observe(e)
            if game.owners:
                return None, (e, digest.digest())
            if game.result:
                return dict(on=game.result, off=game.result, first={}, collapsed=True), None
            game.act(e)
            prefix_update(digest, game)
            game.advance()
    raise AssertionError('missing terminal')


def compare(on, off, first, e):
    # Called only while both complete packet histories still agree.
    if e % 4 == 0:
        a, b = on.actors
        x, y = off.actors
        assert np.array_equal(b.observation, y.observation) and np.array_equal(b.mask, y.mask)
        assert np.array_equal(b.logits[:277], y.logits[:277]) and b.decision == y.decision
        if 'stamp' not in first:
            assert np.array_equal(a.observation, x.observation)
        if 'decision' not in first:
            assert np.array_equal(a.mask, x.mask)
        if 'actor' not in first and len(actor_diff(a, x)):
            assert on.owners
            first['actor'] = e
        if not np.array_equal(a.logits[:277], x.logits[:277]):
            assert 'actor' in first
            first.setdefault('logits', e)
        if a.decision != x.decision:
            assert 'logits' in first
            first.setdefault('decision', e)
    assert on.packets[1] == off.packets[1]
    if on.packets[0] != off.packets[0]:
        assert 'decision' in first
        first['packet'] = e


def leg(row, seat, specs):
    restart = None
    if row['track'] in ('generalist', 'smoke-self'):
        result, restart = collapsed(row, seat, specs)
        if result:
            return result
    digest, first = sha256(), {}
    with ExitStack() as stack:
        on, off = games = [PathGame(stack, row, seat, specs, stamp) for stamp in (True, False)]
        for e in range(LIMIT+1):
            shared = 'packet' not in first
            for game in games:
                if not game.result:
                    game.observe(e)
            if shared:
                assert on.wires == off.wires
                if on.owners and 'stamp' not in first:
                    if restart:
                        assert restart == (e, digest.digest())
                    first.update(stamp=e, owners=on.owners)
            if on.result and off.result:
                assert not restart or 'stamp' in first
                assert not shared or on.result == off.result
                if row['track'] in ('negative', 'smoke-negative'):
                    assert not first and on.result == off.result
                return dict(on=on.result, off=off.result, first=first, collapsed=False)
            for game in games:
                if not game.result:
                    game.act(e)
            if shared:
                assert not on.result and not off.result
                compare(on, off, first, e)
                if restart and 'stamp' not in first:
                    prefix_update(digest, on)
            for game in games:
                if not game.result:
                    game.advance()
    raise AssertionError('missing terminal')


def summarize(rows):
    n = len(rows)
    assert n == len({r['level'] for r in rows}) and all(len(r['legs']) == 2 for r in rows)
    legs = [g for r in rows for g in r['legs']]
    delta = [g['on']['score'] - g['off']['score'] for g in legs]
    flips = [d != 0 for d in delta]
    def interval(xs, lo, hi):
        mu = mean(xs)
        eps = (hi-lo)*math.sqrt(math.log(2*4/.05)/(2*n))
        return dict(mean=mu, lower=max(lo, mu-eps), upper=min(hi, mu+eps))
    def arm(k):
        return dict(score=mean(g[k]['score'] for g in legs), ticks=mean(g[k]['ticks'] for g in legs),
                    draw_kinds=Counter(g[k]['draw_kind'] for g in legs if g[k]['draw_kind']),
                    timeouts=sum(g[k]['timeout'] for g in legs), sd=sum(g[k]['sd_tick'] is not None for g in legs))
    return dict(maps=n, legs=len(legs), collapsed=sum(g['collapsed'] for g in legs),
                on=arm('on'), off=arm('off'), delta=interval(delta, -1, 1), changed=interval(flips, 0, 1),
                zero_change_upper=None if any(flips) else 1-.05**(1/n),
                transitions_off_on=Counter(f"{g['off']['score']}->{g['on']['score']}" for g in legs),
                affected_legs=Counter(k for g in legs for k in g['first'] if k != 'owners'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--full', action='store_true')
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CPU, (3300, 3300))
    assert len(os.sched_getaffinity(0)) == 1 and os.nice(0) >= 15
    pins = check_pins()
    rows = schedule()
    assert len(rows) == 190 and len(ALL) == 35
    for key in ('world', 'sampler'):
        assert len({r[key] for r in rows+SMOKE}) == len(rows+SMOKE)
    schedule_hash = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    assert schedule_hash == '5761eb95f7ce55baeff12ad1820ed6919f6fa502d9af46a2143b32dd07d0af1b'
    trials = SMOKE if args.smoke else rows
    report = []
    with TemporaryDirectory(dir=HERE) as tmp:
        specs = [zero(path, Path(tmp)) for path in (c.MODEL, S2)]
        for i, row in enumerate(trials):
            start = time.process_time()
            legs = [leg(row, seat, specs) for seat in (0, 1)]
            report.append(dict(**row, legs=legs))
            if args.smoke:
                if row['track'] != 'smoke-negative':
                    assert any('actor' in g['first'] for g in legs)
                print(row['track'], 'two seats OK; CPU seconds', round(time.process_time()-start, 2),
                      file=sys.stderr, flush=True)
            elif (i+1) % 10 == 0:
                print('F01', i+1, '/', len(trials), 'CPU seconds', round(time.process_time(), 1),
                      file=sys.stderr, flush=True)
    assert check_pins() == pins
    if args.smoke:
        assert any('packet' in g['first'] for r in report for g in r['legs'])
        print('Integrity smoke passed; exercised responsive split. Schedule SHA256', schedule_hash,
              file=sys.stderr)
        return
    groups = {k: [r for r in report if r['track'] == k] for k in ('negative', 'generalist', 'stress')}
    assert [len(g) for g in groups.values()] == [6, 124, 60]
    summaries = {k: summarize(g) for k, g in groups.items() if k != 'negative'}
    for j, owner in enumerate(('candidate', 'opponent')):
        subset = [r for r in groups['stress'] if DRILL in r['kits'][j]]
        assert Counter(r['kits'][j].index(DRILL) for r in subset) == {0: 10, 1: 10, 2: 10}
        assert any('actor' in g['first'] for r in subset for g in r['legs'])
        summaries['stress_'+owner+'_descriptive'] = summarize(subset)
    print(json.dumps(dict(protocol='F01', sha256=pins, schedule_sha256=schedule_hash, rows=report,
                          summaries=summaries, cpu_seconds=time.process_time()), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
