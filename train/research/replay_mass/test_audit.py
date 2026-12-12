from itertools import product
import unittest

import numpy as np

if __package__:
    from . import audit as a
else:
    import audit as a


class AuditTests(unittest.TestCase):
    def test_bootstrap_only(self):
        x = np.ones((2, 128)); x[:, -1] = 0
        c = a.normalized(x, False)
        self.assertAlmostEqual(np.abs(c[:, -1]).sum()/np.abs(c).sum(), .5)
        np.testing.assert_equal(a.normalized(x, True), np.zeros_like(x))
        x[1, 1] = -1
        z = a.normalized(x, True)
        np.testing.assert_equal(z[:, -1], 0)
        self.assertAlmostEqual(z[:, :-1].mean(), 0)
        self.assertAlmostEqual(z[:, :-1].std(ddof=1), 1, places=6)

    def test_repeated_draws_exact(self):
        src = np.array([[1., -1., 0.], [8., 2., 0.], [0., 0., 0.]])
        p = a.distribution(src)
        self.assertGreater(p[2], 0)
        np.testing.assert_allclose(p[1]/p[0], (10**.8+1e-6)/(2**.8+1e-6))
        # Enumerate all 3^2 ordered draws, including both copies of a row.
        z = a.normalized(src, True)
        target = z/6
        mean, error, prob = np.zeros_like(src), 0., 0.
        for idx in map(np.asarray, product(range(3), repeat=2)):
            q = p[idx].prod()
            actual = np.zeros_like(src)
            np.add.at(actual, idx, a.coefficients(z[idx], p, idx, 1.))
            mean += q*actual
            error += q*((actual-target)**2).sum()
            prob += q
        self.assertAlmostEqual(prob, 1.)
        np.testing.assert_allclose(mean, target)
        self.assertAlmostEqual(error/a.variance(z, p, 2), 1.)

    def test_layout(self):
        for paired in (False, True):
            groups = a.pools(np.random.default_rng(9), paired)
            self.assertEqual(groups.shape, (4, 192))
            np.testing.assert_equal(np.sort(groups.ravel()), np.arange(768))
            if paired:
                for g in groups:
                    self.assertEqual(len(np.unique(g % 384)), 128)

    def test_policy_scaling(self):
        z = np.array([[1., 1., 0.], [1., -1., 0.]])
        p = np.array([.25, .75]); idx = np.array([0, 0])
        np.testing.assert_allclose(a.coefficients(z[idx], p, idx, 1.), z[idx]/2)
        np.testing.assert_allclose(a.coefficients(z[idx], p, idx, .2, False), z[idx]*2**.2/6)
        self.assertEqual(a.contrast(z, 2*z)[-1], 0.)
        self.assertEqual(a.contrast(z, -z)[2], 1.)


if __name__ == '__main__':
    a.guard()
    unittest.main()
