"""Invented block interactions and endpoint fixtures."""
import unittest

import numpy as np

import kb15_blocks as b


def endpoints(prob):
    return prob[:, [0, 1, 0, 1, 2, 3, 2, 3], [0, 0, 63, 63, 0, 0, 63, 63]]


class Blocks(unittest.TestCase):
    def test_layout(self):
        flags = b.selectors().numpy()
        np.testing.assert_array_equal(flags[[0, 65, 66, 110, 166, 191, 192, 492, 684, 1116, 4764, 4812]],
                                      [1, 1, 2, 4, 0, 0, 8, 32, 16, 32, 0, 8])
        self.assertEqual((flags == 0).sum(), 26+48)

    def test_six_way(self):
        prob = np.zeros((2, 4, 64))
        prob[0, :, -1] = .6
        prob[1, 0, -1] = .9
        data = b.effects(prob, endpoints(prob))
        for key in b.BLOCKS:
            np.testing.assert_allclose(data[key], [.1, .05])
        np.testing.assert_allclose(data['self_last'], [.6, 0])
        np.testing.assert_array_equal(data['self_first'], 0)

    def test_weights_and_masks(self):
        prob = np.zeros((2, 4, 64))
        prob[0, 1, (np.arange(64) & 2) != 0] = .6
        prob[1, 3, (np.arange(64) & 2) != 0] = .9
        pairs = np.array([[0, 1, 0, 2, 1, 2, 31, 32], [4, 2, 1, 3, 1, 2, 50, 48]])
        groups = b.summarize(pairs, prob, endpoints(prob))
        np.testing.assert_allclose(groups['all']['pp']['self'], [20, 196*.05*np.sqrt(248/123)])
        self.assertAlmostEqual(groups['earlier']['pp']['self'][0], 30)
        self.assertAlmostEqual(groups['later']['pp']['self'][0], 10)
        self.assertIsNone(groups['equal']['pp']['self'])
        ref = endpoints(prob)
        ref[1, 5] += .1
        with self.assertRaises(AssertionError):
            b.effects(prob, ref)


if __name__ == '__main__':
    unittest.main()
