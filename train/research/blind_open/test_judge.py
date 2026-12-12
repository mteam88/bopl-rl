"""Standard library only. No native code, artifacts, replay, or real game."""
from hashlib import sha256
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import judge as j


PROGRAMS = [[[1, 255, 15], [1, 80, 2], [j.N-2, 0, 0]], [[j.N, 13, 4]]]
A, B = j.parse(json.dumps(PROGRAMS).encode())


class World:
    def __init__(self, end=10, **params):
        self.params = params
        self.end = end
        h = NS(player_count=2, warmup_ticks=240, episode_ticks=0, tick=240,
               flags=4, entity_count=0, sudden_death=0)
        self.state = NS(header=h, players=[NS(id=i+1, team=i, flags=0) for i in range(2)])
        self.loadouts = [[4, 28, 14]] * 2
        self.mask = [[1]*277 for _ in range(2)]
        self.rules, self.layout, self.trace = {}, {}, []
        self.observation_overflow, self.ended = 3, False

    def __enter__(self): return self
    def __exit__(self, *args): self.closed = True
    def check(self): assert self.ended
    def set_layout(self, p, v, ablate): self.layout[p] = v, ablate
    def layout_of(self, p): return self.layout[p][0]
    def ablation_of(self, p): return self.layout[p][1]

    def set_actflags(self, p, flags):
        self.rules[p] = flags
        if flags == 4:
            self.mask[p][273:] = [0]*4

    def step(self, actions):
        assert not self.ended
        self.trace.append(actions)
        h = self.state.header
        h.episode_ticks = min(h.episode_ticks + 4, self.end)
        h.tick = 240 + h.episode_ticks
        if h.episode_ticks == self.end:
            h.flags = 7 if self.end == j.CAP else 5
            self.ended = True
            self.state.players[0].flags = 2


class Rival:
    def __init__(self, env, model=None, rollouts=1):
        assert rollouts == 1
        self.env = env

    def configure(self, **kwargs): assert kwargs == dict(k=1, n=1, depth=6)
    def reset(self, seed): self.seed, self.n = seed, 0
    def close(self): self.closed = True

    def act(self, side):
        assert self.env.rules == {side: 0, 1-side: 4}
        assert self.env.state.header.episode_ticks == 4*self.n  # always pre-action
        self.n += 1
        return (7, 1, 0)

    def counters(self):
        return dict(decisions=self.n, searched=0, rollouts=0, steps=0, forward_rows=2*self.n)


class TestJudge(unittest.TestCase):
    def test_expansion(self):
        self.assertEqual(A, bytes([255, 15, 80, 2])+bytes(2*(j.N-2)))
        self.assertEqual(B, bytes([13, 4])*j.N)
        self.assertEqual(j.parse(json.dumps([[[1, 13, 4]]*j.N, PROGRAMS[1]]).encode()), (B, B))

    def test_reject(self):
        for bad in (b'{', b'{}', b'[]', b'null', b'\xff', b'['*2000, b' '*(j.MAX_BYTES+1),
                    b'[[[2700,NaN,0]],[[2700,0,0]]]', b'{"seed":123}',
                    b'[[[2700,0,0]],[[2700,0,0]]] {}'):
            with self.assertRaises(ValueError): j.parse(bad)
        for run in ([0, 1, 1], [-1, 2, 1], [j.N+1, 2, 1], [j.N-1, 2, 1],
                    [j.N, -1, 0], [j.N, 256, 1], [j.N, 255, -1], [j.N, 0, 16],
                    [j.N, 0, True], [j.N, 0., 1], [j.N, '0', 0], [j.N, 1, 2, 3],
                    [j.N, 0], [j.N, None, 0], [10**20, 0, 0], 'callback'):
            with self.subTest(run=run), self.assertRaises(ValueError):
                j.parse(json.dumps([PROGRAMS[0], [run]]).encode())
        with self.assertRaises(ValueError):
            j.parse(json.dumps([PROGRAMS[0], PROGRAMS[1]*2]).encode())

    def test_pair(self):
        worlds, bots = [], []

        def world(**kwargs):
            worlds.append(World(**kwargs))
            return worlds[-1]

        def handle(*args, **kwargs):
            bots.append(Rival(*args, **kwargs))
            return bots[-1]

        with patch.object(j.secrets, 'randbits', side_effect=[42, 51]):
            reset, seed, legs = j.pair((A, B), 12, [4, 28, 14], None, world, handle, lambda: None)
        self.assertEqual((reset, seed), (2**31+42, 51))
        self.assertEqual([x['score'] for x in legs], [1, -1])
        self.assertEqual([x['program_seat'] for x in legs], [1, 2])
        self.assertEqual([b.seed for b in bots], [(51 << 32) + k for k in (33, 97)])
        for i, w in enumerate(worlds):
            self.assertTrue(w.closed and bots[i].closed)
            self.assertEqual((w.params['seed'], w.params['map_id'], w.params['limit'], w.params['delay']),
                             (reset, 12, 10800, 0))
            self.assertEqual(w.params['loadouts']['lineups'], [[4, 28, 14]*2])
            self.assertEqual(legs[i]['ticks'], 10)
            self.assertEqual(legs[i]['observation_overflow'], 3)
            self.assertEqual(legs[i]['packets_sha256'][1-i], sha256(bytes([7, 1])*10).hexdigest())
        self.assertEqual([r[0] for r in worlds[0].trace], [(255, 15, 0), (80, 2, 0), (0, 0, 0)])
        self.assertEqual([r[1] for r in worlds[1].trace], [(13, 4, 0)]*3)
        self.assertEqual(legs[0]['packets_sha256'][0],
                         sha256(bytes([255, 15])*4 + bytes([80, 2])*4 + bytes(4)).hexdigest())

    def test_cap_not_win(self):
        w = World(j.CAP)
        result = j.play(w, Rival(w), 0, A, 33, lambda: None)
        self.assertEqual((result['outcome'], result['score'], len(w.trace)), ('censored', None, j.N))

    def test_invariants(self):
        for case in ('forced_release', 'masked_rival', 'failed', 'bad_clock', 'search'):
            w = World()
            r = Rival(w)
            if case == 'forced_release': w.mask[0][256+2] = 0
            if case == 'masked_rival': w.mask[1][256+1] = 0
            if case == 'failed': w.state.header.flags |= 8
            if case == 'bad_clock': w.state.header.tick += 1
            if case == 'search': r.counters = lambda: dict(Rival.counters(r), rollouts=1)
            with self.subTest(case=case), self.assertRaises(RuntimeError):
                j.play(w, r, 0, A, 33, lambda: None)


if __name__ == '__main__':
    unittest.main()
