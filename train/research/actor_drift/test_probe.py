"""Synthetic checks; no local game or checkpoint dependencies."""
import unittest

from train.research.actor_drift.probe import compare, distribution, np


class DistributionTest(unittest.TestCase):
    def test_mask_and_hold_tail(self):
        mask = np.ones(277, dtype=np.uint8)
        mask[257] = mask[275] = 0
        row = np.zeros(165)
        row[161:] = -50
        before = distribution(row, mask)
        row[[9, 145, 163]] = 1000  # masked combo's aim, its button, and a masked hold
        after = distribution(row, mask)
        self.assertEqual(compare(before, after)[:4], (0., 0., 0., 0.))
        self.assertAlmostEqual(after[-1] / np.exp(-50), 3.)  # 1 - p(tap) would round to zero

    def test_aim_is_conditioned_and_kl_uses_parent_button_weights(self):
        mask = np.ones(277, dtype=np.uint8)
        mask[256:272] = 0
        mask[[256, 271]] = 1
        row = np.zeros(165)
        row[159] = np.log(3.)
        p = distribution(row, mask)
        row[159] = -np.log(3.)
        row[15 * 9] = np.log(255.)  # combo 15: neutral bin gets 1/2 of conditional mass
        q = distribution(row, mask)
        joint_tv, button_tv, kl_b, kl_a, _, flipped = compare(p, q)
        self.assertTrue(flipped)
        self.assertAlmostEqual(button_tv, .5)
        self.assertAlmostEqual(q[2][1, 0], .125)
        self.assertAlmostEqual(joint_tv, .5 + .125 - .75 / 256)
        self.assertAlmostEqual(kl_a, .75 * (np.log(510 / 256) - np.log(255.) / 256))
        self.assertAlmostEqual(kl_b + kl_a, (p[2] * np.log(p[2] / q[2])).sum())


if __name__ == '__main__':
    unittest.main()
