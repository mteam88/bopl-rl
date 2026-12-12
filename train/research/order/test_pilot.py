"""Synthetic tests only; no archived evaluations needed."""
from itertools import permutations
import unittest

import numpy as np

import pilot


class OrderTest(unittest.TestCase):
    def test_correction(self):
        # Average over the logging distribution exactly, with a deliberately
        # wrong reward model. Both corrected estimates must recover the lift.
        beta = np.arange(156, dtype=float)**2 / 27000
        for own in [(2, 3, 4), (4, 2, 2), (4, 4, 4)]:
            orders = sorted(set(permutations(own)))
            def point(order):
                return float(order[2] == 4)
            best, n = pilot.select(beta, own)
            self.assertEqual(n, len(orders))
            legs = [pilot.estimate(beta, o, (11, 14, 2), point(o)) for o in orders]
            raw, dr, ip, _, w = np.mean(legs, axis=0)
            self.assertEqual(w, 1.)
            for delta in dr, ip:
                self.assertAlmostEqual(delta, point(best)-raw)

    def test_fit_orientation(self):
        left, right = (2, 3, 4), (4, 3, 2)
        win, loss = {'outcome': 'a'}, {'outcome': 'b'}
        data = {(0, 0, left, right): (win, loss)}
        beta = pilot.fit([data])
        np.testing.assert_allclose(beta, pilot.fit([{(0, 0, right, left): (loss, win)}]))
        self.assertEqual(pilot.select(beta, right), (left, 6))
        self.assertEqual(pilot.select(beta*0, right), (left, 6))

    def test_score_as_b_and_late_boundary(self):
        data = {(i, i, (2, 2, 2), (3, 3, 3)):
                ({'outcome': 'b', 'ticks': 6960}, {'outcome': 'draw', 'ticks': 6959})
                for i in range(124)}
        for sd_draw, expected in [(False, .75), (True, .5)]:
            result = pilot.summary(np.zeros(156), data, sd_draw)
            self.assertEqual(result['leg_ess'], 248)
            self.assertEqual(result['estimates']['raw'], {'mean': expected, 'radius': 0})
            self.assertEqual(result['estimates']['delta']['mean'], 0)


if __name__ == '__main__':
    unittest.main()
