"""Analytic sanity checks, independent of checkpoints and the simulator."""
import unittest
from probe import contrast, joint, np


class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros(277, dtype=bool)
        self.mask[[0, 1, 256, 257, 272]] = True
        self.logits = np.zeros((16, 277))

    def test_conditional_aim_can_change_without_either_marginal_changing(self):
        self.logits[0, 1] = self.logits[1, 0] = -1000
        p = joint(self.logits, self.mask)
        q = joint(self.logits[[1, 0, *range(2,16)]], self.mask)
        self.assertEqual(contrast(p,q), dict(joint=1, aim=0, buttons=0, stick_l2=0))

    def test_masks_hold_factor_and_neutral_direction(self):
        self.mask[[0,256]] = False
        self.mask[276] = True
        self.logits[:,276] = np.log(3)
        p = joint(self.logits, self.mask)
        self.assertEqual(np.count_nonzero(p), 2)
        np.testing.assert_allclose(p[1,1], [.25, 0, 0, 0, .75])
        self.mask[1], self.mask[0] = False, True
        q = joint(self.logits, self.mask)
        self.assertAlmostEqual(contrast(p,q)['stick_l2'], 1)

    def test_circular_wrap(self):
        self.mask[0] = False
        p = joint(self.logits, self.mask)
        self.mask[1], self.mask[255] = False, True
        q = joint(self.logits, self.mask)
        diff = contrast(p,q)
        self.assertEqual(diff['joint'], 1)
        self.assertAlmostEqual(diff['stick_l2'], 2*np.sin(np.pi/255))

    def test_reject_empty_head_and_conditional_duration(self):
        self.mask[272] = False
        with self.assertRaises(AssertionError):
            joint(self.logits, self.mask)
        self.mask[272] = True
        self.logits[1,272] = .25
        with self.assertRaises(AssertionError):
            joint(self.logits, self.mask)


if __name__ == '__main__':
    unittest.main()
