"""Synthetic closed-tape checks, including variable times and jump streaks."""
from types import SimpleNamespace
import unittest

import numpy as np
import kb15_history as q
from kb15_history import PREV, torch


def fixture(kit):
    tape = np.zeros((61, 248, 24), np.int32)
    obs = np.zeros((248, PREV+26), np.float32)
    slot = kit.index(16)
    for i, (at, jump, before) in enumerate(((31, 0, 0), (59, 1, 17), (32, 0, 2), (53, 1, 1))):
        tape[at-before:at, i, 1] = 1
        row = tape[at, i]
        row[1], row[6:9], row[9+slot], row[22] = 14+jump, kit, 1, 65535
        tape[at+1, i, 22] = 65535
        prev = obs[i, PREV:]
        prev[[0, 12, 19]] = 1
        prev[3:7] = [jump, 1, 1, 1]
        prev[8:12] = [jump*min(before+1, 16)/16, 1/16, 1/16, 1/16]
        prev[15], prev[22] = before >= 1, before >= 2
    early = tape.copy()
    early[:, :, 1] &= 1 | (2 << slot)
    return tape, early, obs, q.study.roots(tape, kit)[0]


class History(unittest.TestCase):
    def test_streaks(self):
        for kit in q.study.metrics.ORDERS:
            a, b, obs, roots = fixture(kit)
            np.testing.assert_array_equal(roots[:4], [31, 59, 32, 53])
            run = q.inspect(obs, a, roots)
            np.testing.assert_array_equal(16*run, [1, 16, 3, 2])
            for j in range(3):
                new = q.change(obs, roots >= 0, kit.index(16), run, j, 1)
                x = b.copy()
                for i, t in enumerate(roots[:4]):
                    x[t, i, 1] = (x[t, i, 1] & 14) | int(j > 0)
                    if j == 2:
                        x[t-2:t, i, 1] = 0
                q.inspect(new, x, roots)
                np.testing.assert_array_equal(new[4:], obs[4:])
            obs[1, PREV+22] = 0
            with self.assertRaises(AssertionError):
                q.inspect(obs, a, roots)

    def test_query_parity(self):
        a, b, obs, roots = fixture((28, 16, 14))
        other = obs.copy()
        other[:, [PREV+4, PREV+6, PREV+9, PREV+11]] = 0

        def step(x, state):
            y = torch.zeros((248, 160))
            y[:, 148] = x[:, PREV+4]+x[:, PREV+8]
            return y, state+y[None, :, 148:149]

        policy = SimpleNamespace(aim_fourier=4, aim_ar=1, step_raw=step)
        carry = torch.zeros((1, 248, 1))
        frames = [(x, torch.ones((248, 277)), carry.clone(), *step(torch.from_numpy(x), carry))
                  for x in (obs, other)]
        result = q.query(policy, roots, 1, (a, b), frames)
        self.assertTrue(result['same'][:4].all() and not result['same'][4:].any())
        self.assertTrue((result['prob'][:4, 0] > result['prob'][:4, 1]).all())
        frames[1][2][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'incoming'):
            q.query(policy, roots, 1, (a, b), frames)

    def test_paired(self):
        kit = (16, 28, 14)
        a, b, _, _ = fixture(kit)
        prob = np.zeros((248, 8))
        prob[:4] = [.5, .25, .5, .125, .5, .25, .5, .25]
        prob[1, 7] = .5
        row = q.batch(a, b, kit, np.arange(248)//2, prob, np.zeros((248, 5), bool))
        groups = q.summarize([('dc', 0, row)])
        self.assertEqual(groups['all']['pp']['interaction'], [-12.5, 0.])
        self.assertEqual(groups['jump1_minus_jump0']['pp']['observed'], [-12.5, 0.])
        self.assertEqual(groups['all']['prior_n'], 3)
        self.assertIsNone(groups['prior0']['pp']['fresh_minus_on'])
        np.testing.assert_allclose(groups['all']['pp']['residual'], [12.5, 196*(.125/4)*np.sqrt(248/123)])


if __name__ == '__main__':
    unittest.main()
