import unittest

import numpy as np

from kb16_timing import summary


class Timing(unittest.TestCase):
    def test_cross_and_components(self):
        points = np.tile([[50, 50], [50, -50], [50, 0], [-50, 50], [50, 50]], (124, 1, 1))
        ticks = np.tile([[600, 601], [600, 50], [1, 601], [700, 600], [300, 400]], (124, 1, 1))
        got = summary(ticks, points)
        self.assertEqual(got['base_early_win_to_omitted'],
                         dict(win_by_600=124, win_later=124, loss=124, draw=124))
        self.assertEqual(got['omitted_early_win_to_base'],
                         dict(win_by_600=124, win_later=0, loss=124, draw=0))
        self.assertEqual(got['early_same_result_pp'], [-10, 0])
        self.assertEqual(got['early_changed_result_pp'], [-20, 0])
        self.assertEqual(got['after_600_pp'], [20, 0])
        self.assertEqual(got['terminal_pp'], [-10, 0])

    def test_map_width(self):
        points = np.full((124, 2, 2), 50)
        ticks = np.full_like(points, 600)
        ticks[:62, :, 0] = 601
        ticks[62:, :, 1] = 601
        got = summary(ticks, points)
        self.assertAlmostEqual(got['early_same_result_pp'][1], 98/np.sqrt(123))
        self.assertEqual(got['after_600_pp'], got['early_same_result_pp'])
        self.assertEqual(got['terminal_pp'], [0, 0])


if __name__ == '__main__':
    unittest.main()
