import unittest
import numpy as np
import report


def entry(winner, ticks, flags=1):
    return dict(winner=winner, ticks=ticks, flags=flags, events=[[1]*9, [2]*9],
                overflow=0, blocked=0, history='test')


class Scoring(unittest.TestCase):
    def test_roles(self):
        f = dict(rows=[entry(1, 10), entry(0, 6960), entry(None, 10800, 3), entry(1, 100), entry(0, 10)])
        raw, off, wait = [report.summary([f], a) for a in report.ARMS]
        self.assertEqual((raw['games'], raw['roles'], raw['score'], raw['slot_activations']), (1, 2, .5, [3]*3))
        self.assertEqual((off['wld_roles'], off['cutoff_draw_score']), ([2, 0, 0], .75))
        self.assertEqual((wait['wld_roles'], wait['timeout'], wait['score']), ([0, 1, 1], 1, .25))

    def test_resample_unit(self):
        # Opposite effects in paired tracks cancel exactly, not just in expectation.
        x = np.array([[[.5, 1, .5], [.5, 0, .5]], [[.5, 0, 0], [.5, 1, 0]]])
        out = report.contrasts(x, np.array([[0, 0], [1, 1]]))
        self.assertEqual(out['off_minus_raw']['ci95'], [0, 0])
        self.assertEqual(out['wait_minus_off']['delta'], -.25)
