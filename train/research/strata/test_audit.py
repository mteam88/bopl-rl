"""Synthetic checks; no trajectories or CUDA libraries needed."""
import unittest

import numpy as np

from audit import GAMMA, LAMBDA, gae, hl_mean, moments, strata


class StrataTest(unittest.TestCase):
    def test_concentrated_and_excluded_rows(self):
        p = np.array([[0., .75, 0., .25]])
        q = strata(p, 2)
        np.testing.assert_allclose(q, [[[0, 1, 0, 0], [0, .5, 0, .5]]])
        # Statistic is 0 on row 1 and 2 on row 3. Stratified mean is 0 or 1 equiprobably.
        z = np.array([[[100], [0], [100], [2]]])
        unique, coverage, var = moments(q, z, 2)
        self.assertEqual(unique, 1.5)
        self.assertEqual(coverage, (1 + .75) / 4)
        self.assertEqual(var[0], .25)
        iid = moments(np.broadcast_to(p[:, None, :], q.shape), z, 2)
        self.assertEqual(iid[0], 1.375)
        self.assertEqual(iid[2][0], .375)

    def test_uniform_exact_coverage(self):
        p = np.full((1, 4), .25)
        q = strata(p, 4)
        np.testing.assert_array_equal(q[0], np.eye(4))
        unique, coverage, var = moments(q, np.arange(4).reshape(1, 4, 1), 1)
        self.assertEqual((unique, coverage, var[0]), (4, 1, 0))

    def test_post_action_terminal_and_bootstrap(self):
        v = np.array([[0., 1., 5., 2.]])
        r = np.array([[0., 3., 0., 99.]])
        d = np.array([[0., 1., 0., 1.]])
        np.testing.assert_allclose(gae(v, r, d), [[GAMMA * (1 + LAMBDA * 2), 2, GAMMA * 2 - 5, 0]])

    def test_hl_symmetry_and_clipping(self):
        z = hl_mean(np.array([-9., -2.5, -.01, 0., .01, 2.5, 9.]))
        np.testing.assert_allclose(z, -z[::-1], atol=1e-14)
        self.assertEqual(z[-2], z[-1])
        self.assertAlmostEqual(z[4], .01, places=6)


if __name__ == '__main__':
    unittest.main()
