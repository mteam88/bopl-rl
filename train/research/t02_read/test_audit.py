"""Synthetic score, divergence and identification tests. No files opened."""
from copy import deepcopy
import unittest

from train.research.t02_read import audit as a


class AuditTest(unittest.TestCase):
    def test_score(self):
        for flags, players, first, second in ((5, [3, 0], 2, 0), (5, [0, 3], 0, 2),
                                              (5, [3, 3], 1, 1), (5, [0, 0], 1, 1), (7, [3, 0], 1, 1)):
            self.assertEqual([a.half(dict(flags=flags, players=players, side=s)) for s in (0, 1)], [first, second])

    def test_gate(self):
        primary = dict(score=dict(ci95=[.01, .02]), late_draw=dict(delta=.02),
                       sd_draw=dict(delta=.02), timeout=dict(delta=.01))
        report = dict(all=dict(effects={'T-R': primary, 'T-U': dict(score=dict(ci95=[.004, .03]))}))
        for t in ('generalist', 'stress'):
            report[t] = dict(effects={'T-R': dict(score=dict(delta=.02))})
        self.assertTrue(a.gate(report)['replicate'])
        primary['score']['ci95'][0] = 0
        self.assertFalse(a.gate(report)['checks']['rank'])
        primary['score']['ci95'][0] = .01
        primary['timeout']['delta'] = .01001
        self.assertFalse(a.gate(report)['replicate'])

    def test_ledger_tamper(self):
        f = dict(seed=44, policy=11, level=17, mine=[2, 3, 4], theirs=[3, 4, 2])
        r = dict(seed=44, level=17, side=0, kits=[f['mine'], f['theirs']], decisions=14,
                 players=[3, 0], ticks=56, sd=0, flags=5, overflow=0, history='a'*64,
                 branches=0, fork_ticks=0, losses=[])
        t = dict(r, branches=14, fork_ticks=312)
        g = dict(R=r, T=t, U=deepcopy(t))
        a.validate(g, f, 0, a.BASES[1])
        for arm, bad in [('R', dict(history='b'*64)), ('U', dict(fork_ticks=311)),
                         ('T', dict(losses=[[10, [-1, -1, 1, -1], 1]], branches=17)),
                         ('R', dict(side=1))]:
            broken = deepcopy(g)
            broken[arm].update(bad)
            with self.assertRaises(AssertionError):
                a.validate(broken, f, 0, a.BASES[1])

    def test_unresolved_games_and_timing(self):
        r = dict(side=0, ticks=32, flags=5, players=[0, 3], sd=0, overflow=0, losses=[])
        root = [2, [-1, 0, -1, -1], 1]
        t = dict(r, ticks=64, players=[3, 0], losses=[root, [8, root[1], 1]])
        u = dict(r, ticks=64, losses=[root, [8, root[1], 2]])
        diff = dict(r, losses=[[2, root[1], 2]])
        result = a.diagnostics([dict(R=r, T=t, U=u), dict(R=r, T=t, U=diff), dict(R=r, T=r, U=r)])
        self.assertEqual(result['unresolved_distinct_full_games'], 2)
        self.assertEqual(result['one_switch_minus_raw_bounds'], [0, 2/3])
        self.assertEqual(result['one_switch_minus_uniform_bounds'], [0, 1/3])
        self.assertEqual(result['first_root_24']['next_24'], 0)
        self.assertEqual(result['first_root_24']['imminent'], 2)
