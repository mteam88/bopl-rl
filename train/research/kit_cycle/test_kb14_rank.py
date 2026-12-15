"""Synthetic checks only. No access to evaluation artifacts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import kb14_rank as rank
from test_kb14_metrics import panel


class Rank(unittest.TestCase):
    def test_fractional_ties(self):
        p = np.array([[0, 0, .5, .5, .5, 1], [0]*6, [1, 2, 3, 4, 5, 6], [0]*6])
        eligible = np.arange(6) < np.array([6, 6, 3, 1])[:, None]
        high, low, ties = rank.halves(p, eligible)
        self.assertEqual(ties, 2)
        np.testing.assert_allclose(high, [[0, 0, 2/3, 2/3, 2/3, 1], [.5]*6,
                                          [0, .5, 1, 0, 0, 0], [0]*6])
        np.testing.assert_allclose((high+low).sum(1), [6, 6, 3, 0])

    def test_conditional_width(self):
        data = np.full((124, 2, 2, 6, 5), np.nan)
        self.assertIsNone(rank.summarize(data)['delta_pct']['difference'])
        for m, n in enumerate((2, 4, 1)):
            data[m, 0, 0, :n] = 0
            data[m, 0, 0, :n, 0] = np.arange(n)/6
            data[m, 0, 0, n//2:n, -1] = 1 if m == 0 else -.5
        row = rank.summarize(data)
        self.assertEqual((row['edits'], row['omitted_edits'], row['half_mass']), (7, 1, 3))
        width = 196*np.sqrt(2*124/123)
        np.testing.assert_allclose(row['delta_pct']['difference'], [0, width/3])
        np.testing.assert_allclose(row['per_start_pp']['over_uniform'], [0, width/5952])

    def test_replay_join(self):
        # Use the public assignment and invented tapes with one ineligible lane.
        tasks = rank.study.design()
        policy = SimpleNamespace(aim_fourier=4, aim_ar=1)
        actors = {'mixed': {'actor': SimpleNamespace(policy=policy)}}

        def invented(lib, kw, rival, actors, steps):
            self.assertEqual((steps, rank.history.TIMES), (32, (31,)))
            probe = actors[0]
            self.assertEqual(probe.actor.policy, policy)
            legal = rank.torch.ones((248, 277))
            raw = rank.torch.zeros((248, 160))
            raw[:, 144+2] = np.log(17.)
            probe.frames[31] = None, legal, None, raw
            return dict(tape=probe.tape.copy())

        with TemporaryDirectory() as tmp, patch.object(rank.study, 'OUT', Path(tmp)), \
                patch.multiple(rank.k, guard=lambda: None, actors=lambda paths: actors,
                               library=lambda folder: None, play=invented):
            hashes = {}
            for name, _, _, order, kw, _ in tasks:
                path = Path(tmp)/(name+'_base.npz')
                tape = np.zeros((32, 248, 24), dtype=np.int32)
                tape[31, :, 6:9] = kw['a_kits'][0]
                tape[31, :, 9:12] = 1
                tape[31, :, 22] = 65535
                tape[31, order, 1] = 2
                np.savez(path, tape=tape)
                hashes[path.stem] = rank.h.sha(path)
            plan = dict(tasks=tasks, paths={})
            queries, arrays = rank.replay(plan, hashes)
            self.assertEqual(len(queries), 2976)
            for name, _, rival, order, kw, _ in tasks:
                maps = np.random.default_rng(kw['seed_base'] ^ 0x5A5A5A5A).permutation(124)
                for lane in range(248):
                    root, p = queries[maps[lane//2], rival, lane%2, order]
                    self.assertEqual(root, -1 if lane == order else 31)
                    self.assertEqual(arrays[name][lane], p)
                    self.assertAlmostEqual(p, 0 if lane == order else (.75 if order < 2 else .25))
            hashes[tasks[0][0]+'_base'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'archive'):
                rank.replay(plan, hashes)

    def test_timing_and_join(self):
        records = list(panel())
        queries = {}
        for r in records:
            queries[r['map'], r['rival'], r['side'], r['order']] = (
                r['root'], r['order']/6 if r['root'] == 31 else 0.)
            if r['map'] == 0:
                t = (31, 60, 61, 32, 59, 45)[r['order']]
                r['base']['tape'][t, 12+r['kit'].index(16)] = 1
        result = rank.score(reversed(records), queries)
        for group in result.values():
            self.assertAlmostEqual(group['later_base_pct']['difference'][0], 100/3)
            self.assertAlmostEqual(group['delta_pct']['high'][0], 100/6)
            self.assertEqual(group['per_start_pp']['difference'][0], 0)
        for bad in [records[:-1], [records[0]]*2, [dict(records[0], root=31)]]:
            with self.assertRaises(ValueError):
                rank.score(bad, queries)


if __name__ == '__main__':
    unittest.main()
