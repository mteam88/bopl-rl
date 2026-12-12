import unittest
import numpy as np

if __package__:
    from . import screen as s
else:
    import screen as s


class TerminalTest(unittest.TestCase):
    def test_reverse_draw_and_first_tie(self):
        a = np.zeros((1, 2, 3, 4, 24))
        # A avoids a loss, picking the first zero. B keeps raw on a four-way tie.
        a[0, 0, 0, 0, 3:6] = [1, 0, -1]
        # The scoring draw actually turns a win into a loss at h6.
        a[0, 1, 2, :, 3] = 1
        a[0, 1, 2, :, 5] = [1, -1, 1, 0]
        m, why, scored = s.choose(a, 5, 0)
        self.assertEqual(why.tolist(), [['loss->open', 'open->open']])
        self.assertEqual(scored.tolist(), [['win->loss', 'open->open']])
        np.testing.assert_equal(m[0], [[1, -2, -1, 0, 0], [0, 0, 0, 0, 0]])
        np.testing.assert_equal(s.choose(a[:, ::-1], 5, 0)[0], m[:, ::-1])

    def test_timeout_draw_and_overlap(self):
        a = np.zeros((2, 2, 3, 4, 24))
        a[:, :, 2, 0, 3:6] = [1, 1, 0]
        a[:, :, 2, 1, 3:6] = [1, 0, 0]
        a[:, :, 2, 2, 3:6] = [1, 0, 1]
        m, why, scored = s.choose(a, 5, 2)
        self.assertTrue((why == 'timeout->win').all() and (scored == why).all())
        self.assertEqual(s.outcomes(a)[0, 0, 2, 1], 'draw')
        self.assertFalse(s.choose(a, 5, 2, loss_only=True)[0].any())
        stats = s.counts(m[..., 0] != 0, np.array([0, 0]), m[..., 1])
        self.assertEqual([stats[k] for k in ('comparisons','roots','games','maps')], [4,2,1,1])
