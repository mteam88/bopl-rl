"""Synthetic pair membership, marginals, contributions and map support."""
from types import SimpleNamespace
import unittest

import numpy as np
import kb15_pairs as p
from kb15_pairs import torch


class Pairs(unittest.TestCase):
    def test_matching(self):
        rows = np.array([[0, 1, 0, 2, 31, 0], [0, 1, 0, 3, 35, 1], [0, 1, 1, 4, 31, 1],
                         [1, 1, 0, 2, 31, 1], [0, 2, 1, 2, 31, 0]])
        pairs = p.matching(rows)
        np.testing.assert_array_equal(pairs, [[0, 1, 0, 2, 0, 3, 31, 35], [0, 1, 0, 2, 1, 4, 31, 31]])
        with self.assertRaisesRegex(ValueError, 'starts'):
            p.matching(np.vstack((rows, rows[:1])))

    def test_hybrids(self):
        order = 4
        self.assertEqual(p.study.metrics.ORDERS[order].index(16), 1)
        frames = {}
        for i in (0, 1):
            x = torch.zeros((248, p.q.PREV+26))
            x[1, p.q.PREV+torch.tensor([0, 1, 2, 12, 13, 14, 19, 20, 21])] = .125*i
            x[1, p.q.PREV+3] = .25*i
            frames[order, i] = (x, torch.ones((248, 277)), torch.full((1, 248, 1), float(i)))

        def step(obs, carry):
            raw = torch.zeros((248, 160))
            raw[:, 148] = obs.sum(1)+obs[:, p.q.PREV+3]+carry[0, :, 0]
            return raw, carry

        policy = SimpleNamespace(aim_fourier=4, aim_ar=1, step_raw=step)
        pairs = np.array([[order, 10, 0, 0, 1, 1, 31, 34]])
        v = p.hybrids(policy, frames, pairs)
        logits = np.array([1.125*(i&1)+.5*bool(i&2)+bool(i&4) for i in range(8)])
        np.testing.assert_allclose(v[0], (np.exp(logits)+7)/(np.exp(logits)+15), atol=1e-7)
        frames[order, 1][1][1, 256] = 0
        with self.assertRaisesRegex(ValueError, 'legality'):
            p.hybrids(policy, frames, pairs)

    def test_interactions(self):
        prob = np.zeros((2, 8))
        prob[0, 7] = .75
        prob[1, [1, 3, 5, 7]] = .25
        prob[1, [6, 7]] += .5
        out = p.effects(prob)
        for key, target in [('aim', [.25, .25]), ('memory', [.25, .25]), ('other', [.25, .25]),
                            ('memory_off', [0, 0]), ('memory_on', [.75, .5])]:
            np.testing.assert_allclose(out[key], target)
        prob[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'probabilities'):
            p.effects(prob)

    def test_cluster(self):
        pairs = np.array([[0, 1, 0, 2, 0, 3, 31, 35], [0, 1, 0, 2, 1, 4, 31, 31],
                          [1, 2, 1, 2, 1, 3, 33, 34]])
        prob = np.zeros((3, 8))
        prob[2, 4:] = .9
        groups = p.summarize(pairs, prob)
        self.assertEqual([groups['all'][k] for k in ('n', 'starts', 'maps', 'same_seat', 'same_time')],
                         [3, 5, 2, 1, 1])
        self.assertEqual(groups['same']['n'], 2)
        self.assertIsNone(groups['order5']['pp']['gap'])
        np.testing.assert_allclose(groups['all']['pp']['memory'], [30, 196*.2*np.sqrt(248/123)])


if __name__ == '__main__':
    unittest.main()
